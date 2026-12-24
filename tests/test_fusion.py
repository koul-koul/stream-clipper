"""Chat-ranking tests (stdlib only, no network / ffmpeg).

Rule under test (Tanishq, 2026-12-24): volume spikes are not used.
There is a single chat tier ("Chat spike", tier 1), ranked by
combined_score == chat_score. Audio windows passed by legacy callers
must not create, boost, reorder or relabel anything.
"""

import unittest

from src.detect_spikes import SpikeWindow
from src.fusion import FusedClip, fuse_spikes


def chat_window(peak, multiplier, n=1):
    return SpikeWindow(
        id=f"clip-{n:03d}-{int(peak)}s",
        peak_time=float(peak),
        clip_start=float(peak - 10),
        clip_end=float(peak + 10),
        peak_rate_per_sec=multiplier * 2.0,
        baseline_rate_per_sec=2.0,
        multiplier=float(multiplier),
        message_count=50,
        sample_messages=["OMG"],
        source="chat",
    )


def audio_window(peak, multiplier, n=1):
    """Legacy loudness window: must be ignored by fuse_spikes."""
    return SpikeWindow(
        id=f"audio-{n:03d}-{int(peak)}s",
        peak_time=float(peak),
        clip_start=float(peak - 10),
        clip_end=float(peak + 10),
        peak_rate_per_sec=-12.0,
        baseline_rate_per_sec=-22.0,
        multiplier=float(multiplier),
        message_count=0,
        sample_messages=["Audio peak"],
        source="audio",
    )


class TestChatOnlyRanking(unittest.TestCase):
    def test_single_chat_tier_and_label(self):
        clips = fuse_spikes(
            [chat_window(300, 9.0, n=2), chat_window(100, 3.0, n=1)],
            [audio_window(103, 10.0, n=1), audio_window(500, 10.0, n=2)])
        self.assertEqual([c.window.id for c in clips],
                         ["clip-002-300s", "clip-001-100s"])
        for clip in clips:
            self.assertEqual(clip.tier, 1)
            self.assertEqual(clip.priority_label, "Chat spike")
            self.assertEqual(clip.signals, ["chat"])
            self.assertEqual(clip.source, "chat")
            self.assertEqual(clip.volume_score, 0.0)
            self.assertIsNone(clip.audio_peak_time)
            self.assertEqual(clip.combined_score, clip.chat_score)
            d = clip.to_dict()
            self.assertEqual(
                (d["tier"], d["priority_label"], d["signals"],
                 d["volume_score"], d["combined_score"], d["source"]),
                (1, "Chat spike", ["chat"], 0.0, d["chat_score"], "chat"))

    def test_audio_windows_do_not_affect_rank_or_score(self):
        chats = [chat_window(100, 3.0, n=1), chat_window(300, 4.0, n=2),
                 chat_window(500, 4.0, n=3)]
        quiet = fuse_spikes(chats, [])
        loud = fuse_spikes(
            chats,
            [audio_window(100, 100.0, n=1), audio_window(300, 50.0, n=2),
             audio_window(900, 100.0, n=3)],
            volume_weight=5.0, min_volume_multiplier=0,
            require_correspondence=True)
        self.assertEqual([c.to_dict() for c in quiet],
                         [c.to_dict() for c in loud])

    def test_no_chat_no_clips_however_loud(self):
        self.assertEqual(fuse_spikes([], [audio_window(100, 100.0)]), [])
        self.assertEqual(fuse_spikes([]), [])

    def test_ranked_by_chat_score_then_peak_time(self):
        clips = fuse_spikes([chat_window(500, 4.0, n=3),
                             chat_window(100, 4.0, n=1),
                             chat_window(300, 9.0, n=2)])
        self.assertEqual([c.window.peak_time for c in clips],
                         [300.0, 100.0, 500.0])

    def test_max_clips_caps_to_best_chat(self):
        chats = [chat_window(i * 100, float(i), n=i) for i in range(1, 8)]
        clips = fuse_spikes(chats, [audio_window(100, 99.0)], max_clips=3)
        self.assertEqual([c.chat_score for c in clips], [7.0, 6.0, 5.0])
        self.assertEqual(fuse_spikes(chats, max_clips=0), [])
        with self.assertRaises(ValueError):
            fuse_spikes(chats, max_clips=-1)

    def test_fused_clip_defaults_cannot_carry_volume(self):
        clip = FusedClip(window=chat_window(100, 3.0), signals=["volume"],
                         chat_score=3.0, volume_score=9.0,
                         combined_score=99.0, audio_peak_time=100.0)
        self.assertEqual(clip.signals, ["chat"])
        self.assertEqual(clip.volume_score, 0.0)
        self.assertEqual(clip.combined_score, 3.0)
        self.assertIsNone(clip.audio_peak_time)


if __name__ == "__main__":
    unittest.main()
