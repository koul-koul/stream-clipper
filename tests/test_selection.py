"""Retention-first selection integration tests (src/selection.py)."""

import unittest
from unittest import mock

from src.captions import Cue
from src.detect_spikes import SpikeWindow
from src.selection import allocate_candidate_pool, evaluate_candidates


def _win(wid, peak, source="transcript", multiplier=6.0):
    return SpikeWindow(
        id=wid, peak_time=peak, clip_start=peak - 10, clip_end=peak + 10,
        peak_rate_per_sec=-1.0, baseline_rate_per_sec=-16.0,
        multiplier=multiplier, message_count=0,
        sample_messages=[], source=source)


def _cues(start, lines):
    cues, t = [], start
    for line in lines:
        cues.append(Cue(start=t, end=t + 3.0, text=line))
        t += 3.0
    return cues


MUSIC = ["[music]", "[screaming]", "[music]", "[applause]", "[music]",
         "[screaming]", "[music]"]
PRODUCTION = [
    "Yo production full screen.", "Go full cam and let me fix it up.",
    "Are we full cam? No, no.", "You're not full cam, I see it.",
    "Production, full screen please.", "Fix the camera, full cam.",
    "No, no, no, you're not full.",
]
STORY = [
    "Wait, hold on, I have to tell you what happened yesterday.",
    "I was walking home and this guy offered me ten thousand dollars.",
    "I said no way, are you serious right now?",
    "Then he opened the bag and everyone started laughing.",
    "Oh my god, it was full of fake money the whole time!",
    "That is why you never trust a stranger with a bag.",
    "I still cannot believe that actually happened to me.",
]


class TestSelection(unittest.TestCase):
    def test_music_and_production_rejected_story_selected(self):
        windows = [_win("audio-001-100s", 100.0, multiplier=9.0),
                   _win("audio-002-300s", 300.0, multiplier=8.0),
                   _win("audio-003-500s", 500.0, multiplier=3.0)]
        fused = {w.id: {"signals": [], "tier": 2,
                        "priority_label": "Transcript moment", "chat_score": 0.0,
                        "volume_score": 0.0,
                        "combined_score": 0.0,
                        "audio_peak_time": None, "source": "transcript"}
                 for w in windows}
        cues = (_cues(90, MUSIC) + _cues(290, PRODUCTION)
                + _cues(490, STORY))
        selected, retention, rejected, note = evaluate_candidates(
            windows, fused, cues, "transcript", 600.0, top=5, threshold=45.0)
        selected_ids = [w.id for w in selected]
        self.assertIn("audio-003-500s", selected_ids)
        self.assertNotIn("audio-001-100s", selected_ids)
        self.assertNotIn("audio-002-300s", selected_ids)
        rejected_ids = [r["id"] for r in rejected]
        self.assertIn("audio-001-100s", rejected_ids)
        self.assertIn("audio-002-300s", rejected_ids)
        for item in rejected:
            self.assertTrue(item["rejection_reasons"], item)
            self.assertIn("retention_breakdown", item)
        story = retention["audio-003-500s"]
        self.assertTrue(story["retention_passed"])
        self.assertTrue(story["hook_text"])
        # Hook-first editing: variable length, not fixed 20s necessarily,
        # and within the 15-45s envelope.
        win = selected[selected_ids.index("audio-003-500s")]
        self.assertGreaterEqual(win.clip_end - win.clip_start, 14.0)
        self.assertLessEqual(win.clip_end - win.clip_start, 46.0)

    def test_music_only_captions_are_unverified_not_a_verified_pass(self):
        # [music]-only caption track: retention cannot be verified, so
        # the candidate is labelled unverified with no score -- never a
        # verified pass at exactly the threshold.
        windows = [_win("audio-001-100s", 100.0, multiplier=9.0)]
        fused = {windows[0].id: {"signals": [], "tier": 2,
                                 "priority_label": "Transcript moment",
                                 "chat_score": 0.0, "volume_score": 0.0,
                                 "combined_score": 0.0,
                                 "audio_peak_time": None, "source": "transcript"}}
        selected, retention, rejected, note = evaluate_candidates(
            windows, fused, _cues(90, MUSIC), "transcript", 200.0,
            top=5, threshold=45.0)
        self.assertEqual([w.id for w in selected], ["audio-001-100s"])
        data = retention["audio-001-100s"]
        self.assertTrue(data["retention_unverified"])
        self.assertIsNone(data["retention_score"])
        self.assertIsNone(data["retention_passed"])
        self.assertEqual(
            data["retention_unverified_code"], "no_speech_in_transcript")
        self.assertIn("retention-unverified", note)

    def test_no_candidate_passes_says_so_honestly(self):
        windows = [_win("audio-001-100s", 100.0, multiplier=9.0)]
        fused = {windows[0].id: {"signals": [], "tier": 2,
                                 "priority_label": "Transcript moment",
                                 "chat_score": 0.0, "volume_score": 0.0,
                                 "combined_score": 0.0,
                                 "audio_peak_time": None, "source": "transcript"}}
        selected, _retention, rejected, note = evaluate_candidates(
            windows, fused, _cues(90, PRODUCTION), "transcript", 200.0,
            top=5, threshold=45.0)
        self.assertEqual(selected, [])
        self.assertEqual(len(rejected), 1)
        self.assertIn("No moment", note)
        self.assertIn("retention bar", note)

    def test_no_transcript_is_unverified_not_faked(self):
        windows = [_win("audio-001-100s", 100.0)]
        selected, retention, rejected, note = evaluate_candidates(
            windows, {}, [], "transcript", 200.0, top=5, threshold=45.0)
        self.assertEqual([w.id for w in selected], ["audio-001-100s"])
        self.assertTrue(retention["audio-001-100s"]["retention_unverified"])
        self.assertIsNone(retention["audio-001-100s"]["retention_score"])
        self.assertEqual(rejected, [])
        self.assertIn("not verified", note)

    def test_transcript_moment_can_rescue_quiet_story(self):
        # No spike windows at all, but the transcript has a real story.
        cues = _cues(490, STORY)
        selected, retention, _rejected, _note = evaluate_candidates(
            [], {}, cues, "transcript", 600.0, top=5, threshold=45.0)
        self.assertTrue(selected, "transcript proposal should be selected")
        self.assertEqual(selected[0].source, "transcript")
        self.assertTrue(retention[selected[0].id]["retention_passed"])


    def test_legacy_volume_fused_dict_normalised_to_transcript(self):
        # Pre-2026-12-24 fused dicts (tier 3 / volume) handed in by an
        # old caller are scored on transcript alone, labelled tier 2.
        windows = [_win("audio-001-100s", 100.0, multiplier=99.0)]
        fused = {windows[0].id: {"signals": ["volume"], "tier": 3,
                                 "priority_label": "Volume only",
                                 "chat_score": 0.0, "volume_score": 99.0,
                                 "combined_score": 99.0,
                                 "source": "audio"}}
        selected, _ret, rejected, _note = evaluate_candidates(
            windows, fused, _cues(90, PRODUCTION), "transcript", 200.0,
            top=5, threshold=45.0)
        self.assertEqual(selected, [])
        self.assertEqual(rejected[0]["tier"], 2)
        self.assertEqual(rejected[0]["priority_label"],
                         "Transcript moment")


class TestCoverageDedupeAndPassthrough(unittest.TestCase):
    def _fused(self, windows):
        return {w.id: {"signals": [], "tier": 2,
                       "priority_label": "Transcript moment", "chat_score": 0.0,
                       "volume_score": 0.0,
                       "combined_score": 0.0,
                       "audio_peak_time": None, "source": "transcript"}
                for w in windows}

    def test_untranscribed_candidate_not_vetoed_as_low_speech(self):
        # Story at 500 was transcribed and passes; candidate at 900 was
        # outside the transcribed spans. It must be flagged unverified
        # and may fill a slot -- not rejected for "low speech".
        windows = [_win("audio-001-500s", 500.0, multiplier=3.0),
                   _win("audio-002-900s", 900.0, multiplier=9.0)]
        selected, retention, rejected, note = evaluate_candidates(
            windows, self._fused(windows), _cues(490, STORY), "transcript",
            1000.0, top=5, threshold=45.0,
            transcript_coverage=[(465.0, 535.0)])
        ids = [w.id for w in selected]
        self.assertIn("audio-001-500s", ids)
        self.assertIn("audio-002-900s", ids)
        un = retention["audio-002-900s"]
        self.assertTrue(un["retention_unverified"])
        self.assertIn("outside the windows transcribed",
                      un["retention_unverified_reason"])
        self.assertIsNone(un["retention_passed"])
        self.assertNotIn("audio-002-900s", [r["id"] for r in rejected])
        self.assertIn("retention-unverified", note)

    def test_transcribed_silence_is_scored_and_vetoed(self):
        # Window at 100 WAS transcribed and contained no speech cues:
        # that is evidence, so it is scored/vetoed, not unverified.
        windows = [_win("audio-001-100s", 100.0, multiplier=9.0),
                   _win("audio-002-500s", 500.0, multiplier=3.0)]
        selected, retention, rejected, _note = evaluate_candidates(
            windows, self._fused(windows), _cues(490, STORY), "transcript",
            600.0, top=5, threshold=45.0,
            transcript_coverage=[(65.0, 135.0), (465.0, 535.0)])
        self.assertNotIn("audio-001-100s", [w.id for w in selected])
        entry = next(r for r in rejected if r["id"] == "audio-001-100s")
        self.assertFalse(entry["retention_unverified"])
        self.assertFalse(entry["retention_passed"])

    def test_no_transcript_flagged_with_reason(self):
        windows = [_win("audio-001-100s", 100.0)]
        _sel, retention, _rej, note = evaluate_candidates(
            windows, {}, [], "transcript", 200.0, top=5, threshold=45.0)
        data = retention["audio-001-100s"]
        self.assertTrue(data["retention_unverified"])
        self.assertIn("retention bar did not reject",
                      data["retention_unverified_reason"])
        self.assertIn("retention bar did not reject", note)

    def test_near_duplicate_overlapping_clips_deduped(self):
        windows = [_win("audio-001-500s", 500.0, multiplier=3.0),
                   _win("audio-002-505s", 505.0, multiplier=3.0),
                   _win("audio-003-900s", 900.0, multiplier=3.0)]
        cues = _cues(490, STORY) + _cues(890, STORY)
        selected, _ret, rejected, note = evaluate_candidates(
            windows, self._fused(windows), cues, "transcript", 1000.0,
            top=5, threshold=45.0)
        ids = [w.id for w in selected]
        # Only one of the 500/505 pair is cut; the distinct 900 story is.
        self.assertEqual(len([i for i in ids if i in
                              ("audio-001-500s", "audio-002-505s")]), 1)
        self.assertIn("audio-003-900s", ids)
        dup = [r for r in rejected
               if any("near-duplicate" in x.lower()
                      for x in r["rejection_reasons"])]
        self.assertEqual(len(dup), 1)
        self.assertIn("near-duplicate", note)

    def test_near_duplicate_deduped_without_transcript(self):
        windows = [_win("audio-001-100s", 100.0),
                   _win("audio-002-104s", 104.0),
                   _win("audio-003-500s", 500.0)]
        selected, _ret, rejected, _note = evaluate_candidates(
            windows, {}, [], "transcript", 600.0, top=5, threshold=45.0)
        self.assertEqual([w.id for w in selected],
                         ["audio-001-100s", "audio-003-500s"])
        self.assertTrue(any("near-duplicate" in " ".join(
            r["rejection_reasons"]).lower() for r in rejected))

    def test_topic_context_fields_pass_through_unchanged(self):
        windows = [_win("audio-001-500s", 500.0, multiplier=3.0)]

        class FakeScore:
            def to_dict(self):
                return {
                    "retention_score": 80.0, "retention_breakdown": {},
                    "retention_passed": True, "retention_threshold": 45.0,
                    "retention_reasons": [], "rejection_reasons": [],
                    "hook_text": "hook", "transcript_excerpt": "x",
                    "word_count": 10, "words_per_second": 2.0,
                    "unique_ratio": 0.9,
                    "topic_label": "storytime",
                    "context_reason": "Self-contained anecdote.",
                    "some_future_field": {"nested": [1, 2]},
                }
        with mock.patch("src.selection.score_candidate",
                        return_value=FakeScore()):
            selected, retention, _rej, _note = evaluate_candidates(
                windows, self._fused(windows), _cues(490, STORY),
                "transcript", 600.0, top=5, threshold=45.0)
        data = retention[selected[0].id]
        self.assertEqual(data["topic_label"], "storytime")
        self.assertEqual(data["context_reason"], "Self-contained anecdote.")
        self.assertEqual(data["some_future_field"], {"nested": [1, 2]})
        self.assertFalse(data["retention_unverified"])
        self.assertIsNone(data["retention_unverified_reason"])


class TestPoolAllocationAndFallbacks(unittest.TestCase):
    def test_pool_allocation_reserves_transcript_slots(self):
        # 20 chat spikes + 10 transcript moments in a pool of 20:
        # tier 2 must not be starved out before scoring.
        chat = [_win(f"clip-{i:03d}", 100.0 + i * 100, source="chat")
                for i in range(20)]
        audio = [_win(f"transcript-{i:03d}", 5000.0 + i * 100)
                 for i in range(10)]
        fused = {}
        for w in chat:
            fused[w.id] = {"signals": ["chat"], "tier": 1,
                           "priority_label": "Chat spike"}
        for w in audio:
            fused[w.id] = {"signals": [], "tier": 2,
                           "priority_label": "Transcript moment"}
        pool = allocate_candidate_pool(chat + audio, fused, 20)
        self.assertEqual(len(pool), 20)
        tiers = [fused[w.id]["tier"] for w in pool]
        self.assertEqual(tiers.count(2), 5)
        self.assertEqual(tiers.count(1), 15)
        # Tier priority in presentation order.
        self.assertEqual(tiers, sorted(tiers))

    def test_evaluate_pool_size_scores_transcript_story(self):
        # End to end: chat spikes over music, one transcript story.
        # With per-tier pool allocation the story is scored/selected
        # instead of being capped out by chat.
        chat = [_win(f"clip-{i:03d}", 100.0 + i * 100, source="chat")
                for i in range(20)]
        story_win = _win("audio-001-5000s", 5000.0, multiplier=3.0)
        fused = {}
        for w in chat:
            fused[w.id] = {"signals": ["chat"], "tier": 1,
                           "priority_label": "Chat spike",
                           "chat_score": 5.0, "volume_score": 0.0,
                           "combined_score": 5.0, "source": "chat"}
        fused[story_win.id] = {"signals": [], "tier": 2,
                               "priority_label": "Transcript moment",
                               "chat_score": 0.0, "volume_score": 0.0,
                               "combined_score": 0.0, "source": "transcript"}
        cues = []
        for w in chat:
            cues += _cues(w.peak_time - 10, MUSIC)
        cues += _cues(4990, STORY)
        selected, retention, _rejected, _note = evaluate_candidates(
            chat + [story_win], fused, cues, "chat", 6000.0,
            top=5, threshold=45.0, pool_size=20)
        self.assertIn("audio-001-5000s", [w.id for w in selected])
        self.assertTrue(
            retention["audio-001-5000s"]["retention_passed"])

    def test_music_only_caption_track_is_unverified_fallback(self):
        # Platform captions over a long VOD contain only [music]
        # markers: speech was never transcribed, so candidates are
        # retention-unverified rather than all vetoed for low speech.
        windows = [_win("audio-001-1000s", 1000.0),
                   _win("audio-002-3000s", 3000.0)]
        fused = {w.id: {"signals": [], "tier": 2,
                        "priority_label": "Transcript moment",
                        "volume_score": 0.0, "source": "transcript"}
                 for w in windows}
        cues = [Cue(t, t + 30, "[music]") for t in range(0, 7200, 30)]
        selected, retention, rejected, note = evaluate_candidates(
            windows, fused, cues, "transcript", 7200.0, top=5, threshold=45.0)
        self.assertEqual(len(selected), 2)
        for w in selected:
            data = retention[w.id]
            self.assertTrue(data["retention_unverified"])
            self.assertEqual(data["retention_unverified_code"],
                             "no_speech_in_transcript")
            self.assertIsNone(data["retention_passed"])
        self.assertEqual(rejected, [])
        self.assertIn("did not reject", note)

    def test_transcript_proposal_gets_no_chat_bonus_from_own_words(self):
        # Chat replay exists; the only moment is a transcript story.
        # Its own words must not appear as sample chat or earn chat
        # score. (volume_available is a deprecated no-op.)
        cues = _cues(490, STORY)
        selected, retention, _rejected, _note = evaluate_candidates(
            [], {}, cues, "chat", 600.0, top=5, threshold=45.0,
            volume_available=True)
        self.assertTrue(selected)
        win = selected[0]
        self.assertEqual(win.source, "transcript")
        self.assertEqual(win.sample_messages, [])
        breakdown = retention[win.id]["retention_breakdown"]
        self.assertEqual(breakdown["chat"], 0.0)
        self.assertEqual(breakdown["volume"], 0.0)
        self.assertEqual(retention[win.id]["missing_signals"], [])


if __name__ == "__main__":
    unittest.main()
