"""Retention-scoring tests (stdlib only, no network / ffmpeg).

The failure under test: five loud volume-only clips from a stream with no
chat replay were contextless shouting and production talk ("full cam",
"full screen") -- nothing to retain a cold viewer. Loudness and tier must
never carry a window with no real moment in it.
"""

import json
import time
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
             "words_per_second", "unique_ratio", "missing_signals",
             "topic_label", "context_reason", "context_score",
             "retention_unverified"})
        self.assertTrue(data["topic_label"])
        self.assertIn("Topic:", data["context_reason"])
        self.assertGreater(data["context_score"], 50.0)
        self.assertFalse(data["retention_unverified"])
        self.assertEqual(set(data["retention_breakdown"]),
                         {"chat", "volume", "speech", "semantic", "story"})
        self.assertEqual(data["retention_threshold"], DEFAULT_THRESHOLD)
        self.assertLessEqual(len(data["transcript_excerpt"]), 240)
        for value in data["retention_breakdown"].values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 100.0)

    def test_chat_unavailable_imputed_not_zeroed(self):
        # No chat replay: a good story still passes on speech/semantic/story.
        score = score_candidate(start=0, end=24, peak_time=12,
                                cues=hook_story_cues(), tier=3,
                                chat_multiplier=None, volume_multiplier=1.6)
        self.assertEqual(score.chat, 0.0)
        self.assertEqual(score.missing_signals, ["chat"])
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
        self.assertEqual(set(best),
                         {"start", "end", "peak_time", "transcript",
                          "topic_label", "context_reason", "context_score"})
        self.assertTrue(best["topic_label"])
        self.assertTrue(best["context_reason"])
        # Near-duplicate containment: no two proposals overlap by half
        # or more of the shorter window.
        for i, window in enumerate(windows):
            for other in windows[i + 1:]:
                overlap = max(0.0, min(window["end"], other["end"])
                              - max(window["start"], other["start"]))
                shorter = min(window["end"] - window["start"],
                              other["end"] - other["start"])
                self.assertLess(overlap / shorter, 0.5)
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


class TestPeakContainmentAndCaptionStyles(unittest.TestCase):
    def test_refine_unpunctuated_giant_sentence_contains_peak(self):
        # One unpunctuated cue spanning the VOD: previously peak=2000
        # refined to 0-45s, a window not containing the peak at all.
        cues = [Cue(0, 3600, " ".join(f"word{j}" for j in range(5000)))]
        start, end, info = refine_window(1990, 2010, 2000, cues,
                                         duration=3600)
        self.assertLessEqual(start, 2000)
        self.assertGreaterEqual(end, 2000)
        self.assertTrue(info["contains_peak"])
        self.assertGreaterEqual(end - start, 15.0)
        self.assertLessEqual(end - start, 45.0)

    def test_refine_unpunctuated_cues_contains_peak(self):
        cues = [Cue(i, i + 4,
                    f"segment{i} alpha bravo charlie delta echo foxtrot")
                for i in range(0, 3600, 4)]
        start, end, info = refine_window(1990, 2010, 2000, cues,
                                         duration=3600)
        self.assertLessEqual(start, 2000)
        self.assertGreaterEqual(end, 2000)
        self.assertTrue(info["contains_peak"])
        self.assertLessEqual(end - start, 45.0)

    def test_lowercase_unpunctuated_story_not_penalised(self):
        lines = [
            "Wait, hold on, listen to this story from last night.",
            "I walked into the studio and Drake handed me ten thousand dollars.",
            "I said no way, what happened, why are you giving me this?",
            "He laughed and said the bet was finally over, I had won.",
            "Everyone in the room screamed and he gave money to my brother too.",
        ]
        punctuated = score_candidate(
            start=0, end=20, peak_time=10,
            cues=[Cue(i * 4, i * 4 + 4, text)
                  for i, text in enumerate(lines)],
            volume_multiplier=2.0)
        lowercase = score_candidate(
            start=0, end=20, peak_time=10,
            cues=[Cue(i * 4, i * 4 + 4, text.lower().rstrip(".!?"))
                  for i, text in enumerate(lines)],
            volume_multiplier=2.0)
        # Same story, auto-caption styling: story score at parity
        # (previously ~16 points lower), still passes.
        self.assertGreaterEqual(lowercase.story, punctuated.story - 5.0)
        self.assertTrue(lowercase.passed, lowercase.to_dict())

    def test_hook_quote_comes_from_inside_window(self):
        # First cue straddles the clip start; its early words (the
        # hooky part) were spoken before the clip and must not be
        # quoted as the hook or counted in the transcript.
        cues = [
            Cue(0, 10, "wait hold on no way ten thousand dollars "
                       "yesterday story"),
            Cue(10, 20, "then we walked around the room talking about "
                        "ordinary things today"),
        ]
        score = score_candidate(start=9, end=20, peak_time=12, cues=cues)
        self.assertNotIn("ten thousand", score.transcript_excerpt.lower())
        self.assertNotIn("ten thousand", score.hook_text.lower())
        self.assertIn(score.hook_text.lower().strip(".!?"),
                      score.transcript_excerpt.lower())

    def test_production_phrases_not_double_counted(self):
        # "production team" is one occurrence, not "production" plus
        # "production team" (which double-penalised and vetoed sooner).
        cues = [Cue(0, 20, "Wait, the production team told me yesterday "
                            "that Drake gave ten thousand dollars and "
                            "everyone laughed about the bet finally.")]
        score = score_candidate(start=0, end=20, peak_time=10, cues=cues,
                                volume_multiplier=2.0)
        self.assertNotIn("Production talk, not a viewer moment",
                         " ".join(score.rejection_reasons))
        self.assertTrue(score.passed, score.to_dict())

    def test_pass_guarantees_min_length_and_hook(self):
        # A great 10s moment does not pass as a clip below 15s.
        short = score_candidate(start=0, end=10, peak_time=5,
                                cues=hook_story_cues(),
                                volume_multiplier=3.0)
        self.assertFalse(short.passed)
        self.assertIn("minimum clip length",
                      " ".join(short.rejection_reasons))
        # Repetitive filler with no quotable hook does not pass either.
        filler = [Cue(i * 4, i * 4 + 4, "yeah yeah yeah yeah yeah")
                  for i in range(5)]
        score = score_candidate(start=0, end=20, peak_time=10,
                                cues=filler, volume_multiplier=9.0)
        self.assertFalse(score.passed)
        self.assertEqual(score.hook_text, "")

    def test_missing_chat_no_free_ride_and_volume_ignored(self):
        # Missing chat (transcript proposal) is imputed neutrally, and
        # volume is not a signal at all: a loud window scores exactly
        # the same as the identical quiet one (2026-12-24).
        cues = hook_story_cues()
        quiet = score_candidate(start=0, end=24, peak_time=12,
                                cues=cues, tier=2)
        loud = score_candidate(start=0, end=24, peak_time=12,
                               cues=cues, tier=2,
                               volume_multiplier=100.0)
        self.assertEqual(quiet.missing_signals, ["chat"])
        self.assertEqual(quiet.total, loud.total)
        self.assertEqual(quiet.to_dict(), loud.to_dict())
        self.assertEqual(loud.volume, 0.0)
        self.assertNotIn("volume", " ".join(loud.reasons).lower())
        # Same with a real chat spike: loudness adds nothing.
        chat_quiet = score_candidate(start=0, end=24, peak_time=12,
                                     cues=cues, tier=1,
                                     chat_multiplier=4.0)
        chat_loud = score_candidate(start=0, end=24, peak_time=12,
                                    cues=cues, tier=1, chat_multiplier=4.0,
                                    volume_multiplier=100.0)
        self.assertEqual(chat_quiet.total, chat_loud.total)

    def test_chat_bonus_requires_actual_spike(self):
        # Excited sample messages with no chat spike (multiplier 0)
        # must not manufacture a chat score.
        score = score_candidate(
            start=0, end=24, peak_time=12, cues=hook_story_cues(),
            tier=3, chat_multiplier=0.0, volume_multiplier=2.0,
            sample_messages=["OMG!!!", "NO WAY", "CLIP IT"])
        self.assertEqual(score.chat, 0.0)


def topic_story_cues(unpunctuated=False):
    """Prior topic, then a setup->payoff topic, then off-topic drift."""
    lines = [
        (0, 5, "The weather in London was rainy all morning today."),
        (5, 10, "Traffic on the bridge moved slowly for everyone driving."),
        (10, 15, "Listen, yesterday my brother hid ten thousand dollars "
                "in the studio."),
        (15, 20, "Wait, what happened when Drake opened the studio door?"),
        (20, 25, "He laughed and finally gave the money back to my "
                "brother."),
        (25, 30, "Anyway, the football match starts later and tickets "
                "are expensive."),
        (30, 35, "The stadium food and parking will cost a fortune "
                "tonight."),
    ]
    if unpunctuated:
        lines = [(s, e, text.lower().rstrip(".?")) for s, e, text in lines]
    return [Cue(s, e, text) for s, e, text in lines]


class TestTopicContext(unittest.TestCase):
    def test_refine_starts_at_setup_and_trims_off_topic_drift(self):
        # Peak inside the topic (15-20s); the clip must start where the
        # setup begins (10s, not the prior weather topic, not
        # mid-sentence) and end when the topic completes (25s), before
        # the "anyway" football drift.
        start, end, info = refine_window(16, 24, 17, topic_story_cues(),
                                         duration=60)
        self.assertEqual((start, end), (10.0, 25.0))
        self.assertIn("topic/setup boundary", info["start_reason"])
        self.assertIn("off-topic drift", info["end_reason"])
        self.assertTrue(info["topic_label"])
        self.assertIn("ends when the topic completes",
                      info["context_reason"])
        self.assertGreater(info["context_score"], 75.0)

    def test_refine_peak_in_pause_includes_payoff_sentence(self):
        # Chat spikes in the pause just before the payoff line lands;
        # ending at the topic boundary there would cut the payoff.
        lines = [
            (90, 95, "His kit should not be single target at all."),
            (95, 100, "That has nothing to do with the lore."),
            (100, 102, "That has nothing to do with the lore."),
            (105, 112, "And listen, I have died on her many times "
                       "because I press E and I am too slow."),
            (112, 114, "I die before the shield comes out."),
            (120, 125, "Anyway, football starts in an hour tonight."),
        ]
        cues = [Cue(s, e, text) for s, e, text in lines]
        start, end, info = refine_window(95, 115, 101, cues, duration=200)
        self.assertLessEqual(start, 101)
        self.assertGreaterEqual(end, 114.0)
        self.assertTrue(info["contains_peak"])

    def test_refine_topic_boundaries_unpunctuated(self):
        # Same boundaries from discourse markers/content shift alone,
        # with lowercase unpunctuated auto-captions.
        start, end, info = refine_window(
            16, 24, 17, topic_story_cues(unpunctuated=True), duration=60)
        self.assertEqual((start, end), (10.0, 25.0))
        self.assertTrue(info["contains_peak"])

    def test_off_topic_drift_penalised_in_scoring(self):
        cues = topic_story_cues()
        clean = score_candidate(start=10, end=25, peak_time=17, cues=cues,
                                volume_multiplier=3.0, chat_multiplier=3.0)
        drift = score_candidate(start=10, end=35, peak_time=17, cues=cues,
                                volume_multiplier=3.0, chat_multiplier=3.0)
        self.assertTrue(clean.passed, clean.to_dict())
        self.assertLess(drift.context_score, clean.context_score - 10.0)
        self.assertLess(drift.total, clean.total - 5.0)
        self.assertIn("off-topic drift", drift.context_reason)
        self.assertEqual(clean.topic_label, drift.topic_label)

    def test_mid_sentence_start_and_end_penalised(self):
        cues = topic_story_cues()
        aligned = score_candidate(start=10, end=25, peak_time=17,
                                  cues=cues, volume_multiplier=3.0)
        mid = score_candidate(start=12.5, end=27.5, peak_time=17,
                              cues=cues, volume_multiplier=3.0)
        self.assertLess(mid.context_score, aligned.context_score - 30.0)
        self.assertLess(mid.story, aligned.story - 20.0)
        self.assertLess(mid.total, aligned.total - 10.0)
        self.assertIn("mid-sentence", mid.context_reason)
        self.assertFalse(mid.passed)

    def test_refine_extends_end_to_sentence_completion(self):
        # Regression (sample v4): the window ended on "That one, fair
        # enough," while the speaker was still finishing the sentence.
        # Refinement must extend through the completion, not cut there.
        lines = [
            (0, 5, "Wait, hold on, listen to this story from last night."),
            (5, 10, "I died on her many times because I press E and "
                    "I am too slow."),
            (10, 13, "And then I die before the shield comes out."),
            (13, 15, "That is a skill issue."),
            (15, 17, "That one, fair enough,"),
            (17, 19, "I am dumb."),
            (19, 21, "Fair enough, I am dumb."),
            (24, 29, "Anyway, the football match starts later tonight."),
        ]
        cues = [Cue(s, e, text) for s, e, text in lines]
        start, end, info = refine_window(2, 17, 12, cues, duration=60)
        self.assertGreaterEqual(end, 19.0, info)
        self.assertTrue(info["ends_sentence_complete"], info)

    def test_refine_extends_start_to_sentence_beginning(self):
        lines = [
            (0, 5, "Wait, hold on, listen to this story from last night."),
            (5, 8, "because the shield never came out in time"),
            (8, 11, "and that is why I died in the domain."),
            (11, 16, "Everyone in chat screamed and laughed at me."),
            (16, 21, "He gave the money back to my brother after that."),
        ]
        cues = [Cue(s, e, text) for s, e, text in lines]
        start, end, info = refine_window(6, 20, 13, cues, duration=60)
        self.assertLessEqual(start, 5.0, info)
        self.assertTrue(info["starts_sentence_complete"], info)

    def test_incomplete_end_heavily_penalised_in_scoring(self):
        # Same window, but ending on the dangling fragment vs after
        # the sentence completes: the fragment end must score far
        # worse even though it is shorter/tidier.
        lines = [
            (0, 5, "Wait, hold on, listen to this story from last night."),
            (5, 10, "I died on her many times because I press E and "
                    "I am too slow."),
            (10, 15, "And then I die before the shield comes out."),
            (15, 17, "That one, fair enough,"),
            (17, 19, "I am dumb."),
            (22, 27, "Anyway, the football match starts later tonight."),
        ]
        cues = [Cue(s, e, text) for s, e, text in lines]
        cut = score_candidate(start=0, end=17, peak_time=12, cues=cues,
                              volume_multiplier=3.0, chat_multiplier=3.0)
        complete = score_candidate(start=0, end=19, peak_time=12,
                                   cues=cues, volume_multiplier=3.0,
                                   chat_multiplier=3.0)
        self.assertLess(cut.context_score,
                        complete.context_score - 25.0)
        self.assertLess(cut.total, complete.total - 8.0)
        self.assertIn("ends mid-sentence", cut.context_reason)

    def test_music_only_captions_unverified_fallback(self):
        # Caption track with only [music] markers: retention cannot be
        # verified, so the candidate passes through unverified (ranked
        # by spike signals) instead of every clip being vetoed.
        cues = [Cue(0, 10, "[music]"), Cue(10, 20, "[music] [applause]")]
        score = score_candidate(start=0, end=20, peak_time=10, cues=cues,
                                volume_multiplier=9.0)
        self.assertTrue(score.passed)
        self.assertTrue(score.retention_unverified)
        self.assertTrue(score.to_dict()["retention_unverified"])
        self.assertIn("unverified", " ".join(score.reasons))
        # But a music window inside a transcript that does contain
        # speech is a real music peak and still vetoes.
        mixed = cues + hook_story_cues(100)
        vetoed = score_candidate(start=0, end=20, peak_time=10,
                                 cues=mixed, volume_multiplier=9.0)
        self.assertFalse(vetoed.passed)
        self.assertFalse(vetoed.retention_unverified)


class TestProposalPerformance(unittest.TestCase):
    def test_two_hour_transcript_proposals_fast(self):
        # Regression: every cue interesting, 2h at one cue/3s. This
        # took >2 minutes with full-transcript rescans per anchor.
        cues = [
            Cue(t, t + 3,
                f"Wait what happened yesterday person{i} gave ten "
                f"thousand dollars and everyone laughed at story{i}")
            for i, t in enumerate(range(0, 7200, 3))
        ]
        started = time.monotonic()
        windows = propose_transcript_windows(cues, duration=7200)
        elapsed = time.monotonic() - started
        self.assertTrue(windows)
        for window in windows:
            self.assertLessEqual(window["start"], window["peak_time"])
            self.assertGreaterEqual(window["end"], window["peak_time"])
        # Generous, non-flaky bound: orders of magnitude under the old
        # time, well above the ~1-2s observed.
        self.assertLess(elapsed, 10.0,
                        f"2h proposals took {elapsed:.1f}s")


if __name__ == "__main__":
    unittest.main()
