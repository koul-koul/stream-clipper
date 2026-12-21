"""Retention-first selection integration tests (src/selection.py)."""

import unittest

from src.captions import Cue
from src.detect_spikes import SpikeWindow
from src.selection import evaluate_candidates


def _win(wid, peak, source="audio", multiplier=6.0):
    return SpikeWindow(
        id=wid, peak_time=peak, clip_start=peak - 10, clip_end=peak + 10,
        peak_rate_per_sec=-1.0, baseline_rate_per_sec=-16.0,
        multiplier=multiplier, message_count=0,
        sample_messages=["Audio peak"], source=source)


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
    def test_loud_music_and_production_rejected_story_selected(self):
        windows = [_win("audio-001-100s", 100.0, multiplier=9.0),
                   _win("audio-002-300s", 300.0, multiplier=8.0),
                   _win("audio-003-500s", 500.0, multiplier=3.0)]
        fused = {w.id: {"signals": ["volume"], "tier": 3,
                        "priority_label": "Volume only", "chat_score": 0.0,
                        "volume_score": w.multiplier,
                        "combined_score": w.multiplier,
                        "audio_peak_time": w.peak_time, "source": "audio"}
                 for w in windows}
        cues = (_cues(90, MUSIC) + _cues(290, PRODUCTION)
                + _cues(490, STORY))
        selected, retention, rejected, note = evaluate_candidates(
            windows, fused, cues, "audio", 600.0, top=5, threshold=45.0)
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

    def test_no_candidate_passes_says_so_honestly(self):
        windows = [_win("audio-001-100s", 100.0, multiplier=9.0)]
        fused = {windows[0].id: {"signals": ["volume"], "tier": 3,
                                 "priority_label": "Volume only",
                                 "chat_score": 0.0, "volume_score": 9.0,
                                 "combined_score": 9.0,
                                 "audio_peak_time": 100.0, "source": "audio"}}
        selected, _retention, rejected, note = evaluate_candidates(
            windows, fused, _cues(90, MUSIC), "audio", 200.0,
            top=5, threshold=45.0)
        self.assertEqual(selected, [])
        self.assertEqual(len(rejected), 1)
        self.assertIn("No moment", note)
        self.assertIn("retention bar", note)

    def test_no_transcript_is_unverified_not_faked(self):
        windows = [_win("audio-001-100s", 100.0)]
        selected, retention, rejected, note = evaluate_candidates(
            windows, {}, [], "audio", 200.0, top=5, threshold=45.0)
        self.assertEqual([w.id for w in selected], ["audio-001-100s"])
        self.assertTrue(retention["audio-001-100s"]["retention_unverified"])
        self.assertIsNone(retention["audio-001-100s"]["retention_score"])
        self.assertEqual(rejected, [])
        self.assertIn("not verified", note)

    def test_transcript_moment_can_rescue_quiet_story(self):
        # No spike windows at all, but the transcript has a real story.
        cues = _cues(490, STORY)
        selected, retention, _rejected, _note = evaluate_candidates(
            [], {}, cues, "audio", 600.0, top=5, threshold=45.0)
        self.assertTrue(selected, "transcript proposal should be selected")
        self.assertEqual(selected[0].source, "transcript")
        self.assertTrue(retention[selected[0].id]["retention_passed"])


if __name__ == "__main__":
    unittest.main()
