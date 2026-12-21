"""Retention-scoring tests (stdlib only, no network / ffmpeg).

The failure under test: five loud volume-only clips from a stream with no
chat replay were contextless shouting and production talk ("full cam",
"full screen") -- nothing to retain a cold viewer. Loudness and tier must
never carry a window with no real moment in it.
"""

import json
import unittest

from src.captions import Cue
from src.retention import (
    DEFAULT_THRESHOLD,
    RetentionScore,
    dedupe_cues,
    propose_transcript_windows,
    refine_window,
    score_candidate,
)


def hook_story_cues(offset=0.0):
    """A clear little story with a hook, setup and payoff (~24s)."""
    lines = [
        (0, 4, "Wait, hold on, listen to this story from last night."),
        (4, 9, "I walked into the studio and Drake handed me ten thousand dollars."),
        (9, 14, "I said no way, what happened, why are you giving me this?"),
        (14, 19, "He laughed and said the bet was finally over, I had won."),
        (19, 24, "Everyone in the room screamed and he gave money to my brother too."),
    ]
    return [Cue(offset + s, offset + e, text) for s, e, text in lines]


def music_cues(offset=0.0):
    return [
        Cue(offset + 0, offset + 5, "[music]"),
        Cue(offset + 5, offset + 10, "[screaming] [music]"),
        Cue(offset + 10, offset + 15, "yeah yeah"),
        Cue(offset + 15, offset + 20, "[music] [applause]"),
    ]


def production_cues(offset=0.0):
    lines = [
        (0, 4, "Full cam, full screen, production please."),
        (4, 8, "Fix the camera and put it on full screen."),
        (8, 12, "Production team, check the camera, full cam now."),
        (12, 16, "Chat spam clip it, someone clip that, full screen."),
        (16, 20, "Okay production, switch camera, full cam, full screen."),
    ]
    return [Cue(offset + s, offset + e, text) for s, e, text in lines]


class TestVetoes(unittest.TestCase):
    def test_music_only_loud_peak_rejected(self):
        score = score_candidate(
            start=100, end=120, peak_time=110, cues=music_cues(100),
            tier=3, volume_multiplier=12.0)  # louder than anything real
        self.assertFalse(score.passed)
        self.assertLess(score.total, DEFAULT_THRESHOLD)
        self.assertLess(score.word_count, 12)
        self.assertTrue(score.rejection_reasons)
        self.assertIn("spoken words", " ".join(score.rejection_reasons))

    def test_speech_and_hook_beats_louder_music(self):
        music = score_candidate(
            start=100, end=120, peak_time=110, cues=music_cues(100),
            tier=3, volume_multiplier=12.0)
        story = score_candidate(
            start=200, end=224, peak_time=212, cues=hook_story_cues(200),
            tier=3, volume_multiplier=1.8)  # much quieter, no chat at all
        self.assertTrue(story.passed, story.to_dict())
        self.assertGreater(story.total, music.total)
        self.assertGreater(story.semantic, music.semantic)
        self.assertGreaterEqual(story.total, DEFAULT_THRESHOLD)

    def test_production_talk_rejected(self):
        # The old clip 3: "full cam / full screen" production talk.
        score = score_candidate(
            start=0, end=20, peak_time=10, cues=production_cues(),
            tier=3, volume_multiplier=6.0)
        self.assertFalse(score.passed)
        self.assertLess(score.total, DEFAULT_THRESHOLD)
        self.assertIn("Production talk", " ".join(score.rejection_reasons))
        self.assertEqual(score.hook_text, "")

    def test_tier1_with_weak_transcript_still_vetoed(self):
        # Chat + volume both spiked, but nobody says anything of substance.
        cues = [
            Cue(0, 5, "yeah yeah yeah"),
            Cue(5, 10, "[screaming]"),
            Cue(10, 15, "oh oh oh"),
            Cue(15, 20, "[music]"),
        ]
        score = score_candidate(
            start=0, end=20, peak_time=10, cues=cues, tier=1,
            chat_multiplier=9.0, volume_multiplier=10.0,
            sample_messages=["OMG!!!", "NO WAY", "CLIP IT"])
        self.assertFalse(score.passed)
        self.assertLess(score.total, DEFAULT_THRESHOLD)
        self.assertTrue(score.rejection_reasons)

    def test_low_speech_density_vetoed_even_with_enough_words(self):
        # 14 words spread over 45s = 0.31 words/sec: mostly silence/music.
        cues = [
            Cue(0, 3, "Wait what happened here tonight everyone please"),
            Cue(20, 23, "No way that is crazy right"),
            Cue(40, 43, "[music]"),
        ]
        score = score_candidate(
            start=0, end=45, peak_time=21, cues=cues,
            tier=3, volume_multiplier=8.0)
        self.assertGreaterEqual(score.word_count, 12)
        self.assertLess(score.words_per_second, 0.4)
        self.assertFalse(score.passed)


class TestSemanticScoring(unittest.TestCase):
    def test_repetition_penalised_vs_varied_story(self):
        repeated = [
            Cue(i * 4, i * 4 + 4, "That's what we do, that's what we do.")
            for i in range(5)
        ]
        varied = hook_story_cues()
        rep = score_candidate(start=0, end=20, peak_time=10, cues=repeated,
                              tier=3, volume_multiplier=5.0)
        var = score_candidate(start=0, end=24, peak_time=12, cues=varied,
                              tier=3, volume_multiplier=5.0)
        self.assertLess(rep.unique_ratio, var.unique_ratio)
        self.assertLess(rep.semantic, var.semantic)
        self.assertLess(rep.total, var.total)
        self.assertFalse(rep.passed)
        self.assertTrue(var.passed, var.to_dict())

    def test_only_overlapping_cues_count(self):
        cues = hook_story_cues(100) + production_cues(500)
        score = score_candidate(start=100, end=124, peak_time=112, cues=cues,
                                tier=3, volume_multiplier=2.0)
        self.assertTrue(score.passed, score.to_dict())
        self.assertNotIn("full cam", score.transcript_excerpt.lower())

    def test_hook_text_is_short_real_quote(self):
        score = score_candidate(start=0, end=24, peak_time=12,
                                cues=hook_story_cues(), tier=3,
                                volume_multiplier=2.0)
        self.assertTrue(score.hook_text)
        self.assertLessEqual(len(score.hook_text.split()), 8)
        self.assertIn(score.hook_text.lower().strip(".!?"),
                      score.transcript_excerpt.lower())

    def test_to_dict_shape_and_json_safety(self):
        score = score_candidate(start=0, end=24, peak_time=12,
                                cues=hook_story_cues(), tier=1,
                                chat_multiplier=4.0, volume_multiplier=3.0,
                                sample_messages=["OMG"])
        data = score.to_dict()
        json.dumps(data)  # must not raise
        self.assertEqual(
            set(data),
            {"retention_score", "retention_breakdown", "retention_passed",
             "retention_threshold", "retention_reasons", "rejection_reasons",
             "hook_text", "transcript_excerpt", "word_count",
             "words_per_second", "unique_ratio"})
        self.assertEqual(set(data["retention_breakdown"]),
                         {"chat", "volume", "speech", "semantic", "story"})
        self.assertEqual(data["retention_threshold"], DEFAULT_THRESHOLD)
        self.assertLessEqual(len(data["transcript_excerpt"]), 240)
        for value in data["retention_breakdown"].values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 100.0)

    def test_chat_unavailable_renormalised_not_zeroed(self):
        # No chat replay: a good story still passes on speech/semantic/story.
        score = score_candidate(start=0, end=24, peak_time=12,
                                cues=hook_story_cues(), tier=3,
                                chat_multiplier=None, volume_multiplier=1.6)
        self.assertEqual(score.chat, 0.0)
        self.assertTrue(score.passed, score.to_dict())

    def test_default_dataclass_and_threshold(self):
        self.assertEqual(DEFAULT_THRESHOLD, 45.0)
        blank = RetentionScore()
        self.assertFalse(blank.passed)
        self.assertEqual(blank.to_dict()["retention_score"], 0.0)


class TestRefineWindow(unittest.TestCase):
    def test_sentence_boundary_start_and_end(self):
        cues = hook_story_cues(90)  # sentences at 90-94, 94-99, ..., 109-114
        start, end, info = refine_window(96, 106, 101, cues, duration=300)
        # Start back to a sentence boundary at/before the peak sentence,
        # 3-10s before the peak; end on a sentence end after the payoff.
        self.assertIn(start, (90.0, 94.0, 99.0))
        self.assertGreaterEqual(101 - start, 3.0)
        self.assertLessEqual(101 - start, 12.0)
        self.assertIn(end, (104.0, 109.0, 114.0))
        self.assertGreater(end, 101)
        self.assertGreaterEqual(end - start, 15.0)
        self.assertLessEqual(end - start, 45.0)
        self.assertEqual(info["original_start"], 96.0)
        self.assertEqual(info["refined_start"], start)
        self.assertEqual(info["refined_end"], end)
        self.assertTrue(info["start_reason"])
        self.assertTrue(info["end_reason"])

    def test_silence_trimmed_at_edges(self):
        cues = hook_story_cues(90)  # speech 90-114
        start, end, info = refine_window(78, 128, 101, cues, duration=300)
        self.assertGreaterEqual(start, 89.0)   # no 12s silent lead-in
        self.assertLessEqual(end, 115.0)       # no 14s silent tail
        self.assertGreater(info["trimmed_leading_silence"], 1.2)
        self.assertGreater(info["trimmed_trailing_silence"], 1.2)
        self.assertGreater(end, start)

    def test_variable_length_within_15_to_45(self):
        short_cues = hook_story_cues(0)
        s1, e1, _ = refine_window(4, 16, 11, short_cues, duration=600)
        self.assertGreaterEqual(e1 - s1, 15.0)
        self.assertLessEqual(e1 - s1, 45.0)

        # A longer story refines to a longer clip, still within bounds.
        long_lines = [
            (0, 5, "Yesterday I went back to the old studio near my house."),
            (5, 10, "My brother was waiting outside with a strange envelope."),
            (10, 15, "Wait, hold on, inside was ten thousand dollars in cash."),
            (15, 20, "I asked him what happened and where it came from."),
            (20, 25, "He laughed and said Drake had paid the bet finally."),
            (25, 30, "Then everyone inside started screaming and celebrating."),
            (30, 35, "That is why I never doubt my brother anymore, ever."),
        ]
        long_cues = [Cue(s, e, t) for s, e, t in long_lines]
        s2, e2, _ = refine_window(8, 24, 17, long_cues, duration=600)
        self.assertGreaterEqual(e2 - s2, 15.0)
        self.assertLessEqual(e2 - s2, 45.0)
        self.assertNotEqual(round(e1 - s1), 20)  # not a fixed 20s window

    def test_refine_respects_duration_and_never_inverts(self):
        cues = hook_story_cues(280)  # speech 280-304, VOD ends at 300
        start, end, _ = refine_window(285, 310, 292, cues, duration=300)
        self.assertLessEqual(end, 300.0)
        self.assertGreater(end, start)
        # No cues at all still returns a sane window.
        start, end, info = refine_window(50, 55, 52, [], duration=100)
        self.assertGreater(end, start)
        self.assertLessEqual(end - start, 45.0)
        self.assertEqual(info["trimmed_leading_silence"], 0.0)


class TestProposeTranscriptWindows(unittest.TestCase):
    def test_finds_interesting_window_and_dedupes(self):
        bland = [Cue(i * 5, i * 5 + 5,
                     "We are walking around the room talking about things.")
                 for i in range(12)]  # 0-60s
        interesting = hook_story_cues(200)
        production = production_cues(400)
        windows = propose_transcript_windows(
            bland + interesting + production, duration=600)
        self.assertTrue(windows)
        best = windows[0]
        self.assertEqual(set(best), {"start", "end", "peak_time", "transcript"})
        # Best window is the story, not the bland or production sections.
        self.assertGreaterEqual(best["start"], 190.0)
        self.assertLessEqual(best["end"], 240.0)
        self.assertIn("ten thousand dollars", best["transcript"].lower())
        for window in windows:
            self.assertGreaterEqual(window["end"] - window["start"], 15.0)
            self.assertLessEqual(window["end"] - window["start"], 45.0)
            # Production talk never anchors a proposal.
            self.assertFalse(395 <= window["peak_time"] <= 425)
        peaks = [w["peak_time"] for w in windows]
        for i, peak in enumerate(peaks):
            for other in peaks[i + 1:]:
                self.assertGreaterEqual(abs(peak - other), 20.0)

    def test_empty_and_speech_free_cues(self):
        self.assertEqual(propose_transcript_windows([]), [])
        self.assertEqual(propose_transcript_windows(music_cues()), [])
        self.assertEqual(
            propose_transcript_windows(hook_story_cues(), max_candidates=0),
            [])


class TestDedupeCues(unittest.TestCase):
    def test_collapses_rolling_duplicates(self):
        cues = [
            Cue(0, 3, "hello everyone welcome"),
            Cue(2, 5, "hello everyone welcome to the stream"),
            Cue(4, 7, "welcome to the stream today we play"),
            Cue(6, 9, "today we play"),
            Cue(20, 23, "hello everyone welcome"),  # later repeat: real
        ]
        deduped = dedupe_cues(cues)
        words = " ".join(c.text for c in deduped).split()
        # Rolling words counted once; the genuine later repeat is kept.
        self.assertEqual(
            words,
            "hello everyone welcome to the stream today we play "
            "hello everyone welcome".split())
        self.assertEqual(deduped[0].start, 0.0)  # first occurrence kept
        self.assertEqual(deduped[0].text, "hello everyone welcome")
        # Inputs are not mutated.
        self.assertEqual(cues[1].text, "hello everyone welcome to the stream")

    def test_exact_duplicates_and_word_count_not_inflated(self):
        cues = [
            Cue(0, 4, "Wait what happened here"),
            Cue(1, 5, "Wait what happened here"),
            Cue(2, 6, "Wait what happened here tonight"),
        ]
        deduped = dedupe_cues(cues)
        self.assertEqual(" ".join(c.text for c in deduped),
                         "Wait what happened here tonight")
        score = score_candidate(start=0, end=6, peak_time=3, cues=cues)
        self.assertEqual(score.word_count, 5)


if __name__ == "__main__":
    unittest.main()
