"""Signal-fusion tests (stdlib only, no network / ffmpeg).

Priority rule under test (Tanishq): tier 1 chat+volume, then tier 2
chat-only, then tier 3 volume-only -- volume-only clips are included
last, unless strict mode (require_correspondence) excludes them.
"""

import inspect
import unittest

from src.detect_spikes import SpikeWindow
from src.fusion import FusedClip, fuse_spikes, normalized_volume_strength

_HAS_SOURCE = "source" in inspect.signature(SpikeWindow).parameters


def chat_window(peak, multiplier, clip_start=None, clip_end=None, n=1):
    kwargs = dict(
        id=f"clip-{n:03d}-{int(peak)}s",
        peak_time=float(peak),
        clip_start=float(peak - 10 if clip_start is None else clip_start),
        clip_end=float(peak + 10 if clip_end is None else clip_end),
        peak_rate_per_sec=multiplier * 2.0,
        baseline_rate_per_sec=2.0,
        multiplier=float(multiplier),
        message_count=50,
        sample_messages=["OMG"],
    )
    if _HAS_SOURCE:
        kwargs["source"] = "chat"
    return SpikeWindow(**kwargs)


def audio_window(peak, multiplier, n=1):
    kwargs = dict(
        id=f"audio-{n:03d}-{int(peak)}s",
        peak_time=float(peak),
        clip_start=float(peak - 10),
        clip_end=float(peak + 10),
        peak_rate_per_sec=-12.0,  # RMS dB, as detect_audio_energy_spikes sets
        baseline_rate_per_sec=-22.0,
        multiplier=float(multiplier),
        message_count=0,
        sample_messages=["Audio peak (-12.0 dB vs -22.0 dB median)"],
    )
    if _HAS_SOURCE:
        kwargs["source"] = "audio"
    return SpikeWindow(**kwargs)


class TestTiers(unittest.TestCase):
    def test_tier_ordering_both_then_chat_then_volume(self):
        both_chat = chat_window(100, 3.0, n=1)
        shout = audio_window(103, 2.0, n=1)
        chat_only = chat_window(300, 9.0, n=2)      # huge raw score
        volume_only = audio_window(500, 10.0, n=2)  # loudest possible
        clips = fuse_spikes([chat_only, both_chat], [volume_only, shout])
        # Tier beats raw score across tiers, regardless of magnitude.
        self.assertEqual(
            [c.window.id for c in clips],
            [both_chat.id, chat_only.id, volume_only.id],
        )
        self.assertEqual([c.tier for c in clips], [1, 2, 3])
        self.assertEqual(
            [c.priority_label for c in clips],
            ["Chat + volume", "Chat only", "Volume only"],
        )
        self.assertEqual(
            [c.source for c in clips], ["chat+volume", "chat", "audio"]
        )
        dicts = [c.to_dict() for c in clips]
        self.assertEqual([d["tier"] for d in dicts], [1, 2, 3])
        self.assertEqual(dicts[2]["priority_label"], "Volume only")
        self.assertEqual(dicts[2]["signals"], ["volume"])

    def test_volume_only_included_last_when_chat_present(self):
        chat = chat_window(100, 3.0)
        far_shout = audio_window(500, 10.0)  # loud, but no chat near it
        clips = fuse_spikes([chat], [far_shout])
        self.assertEqual(len(clips), 2)
        self.assertEqual(clips[0].tier, 2)
        last = clips[-1]
        self.assertEqual(last.window.id, far_shout.id)
        self.assertEqual(last.tier, 3)
        self.assertEqual(last.signals, ["volume"])
        self.assertEqual(last.chat_score, 0.0)
        self.assertEqual(last.volume_score, 10.0)
        self.assertEqual(last.combined_score, 10.0)
        self.assertEqual(last.audio_peak_time, 500.0)

    def test_within_tier_ranked_by_combined_score(self):
        clips = fuse_spikes(
            [chat_window(100, 3.0, n=1), chat_window(300, 5.0, n=2)],
            [audio_window(500, 2.0, n=1), audio_window(700, 8.0, n=2)],
        )
        self.assertEqual([c.tier for c in clips], [2, 2, 3, 3])
        self.assertEqual(
            [c.combined_score for c in clips], [5.0, 3.0, 8.0, 2.0]
        )

    def test_max_clips_fair_pool_guarantees_tier_slots(self):
        both = chat_window(100, 3.0, n=1)
        chat_a = chat_window(300, 5.0, n=2)
        chat_b = chat_window(500, 4.0, n=3)
        audios = [
            audio_window(102, 2.0, n=1),   # matches `both` -> tier 1
            audio_window(700, 10.0, n=2),  # tier 3
            audio_window(900, 9.0, n=3),   # tier 3
        ]
        chats = [both, chat_a, chat_b]
        self.assertEqual(
            [c.tier for c in fuse_spikes(chats, audios)], [1, 2, 2, 3, 3]
        )
        # Fair pool: a 3-candidate cap guarantees each present tier a
        # slot (loudest volume-only included) instead of chat filling
        # the pool before tier 3 is ever scored.
        capped = fuse_spikes(chats, audios, max_clips=3)
        self.assertEqual(
            [c.window.id for c in capped], [both.id, chat_a.id, audios[1].id]
        )
        self.assertEqual([c.tier for c in capped], [1, 2, 3])
        capped4 = fuse_spikes(chats, audios, max_clips=4)
        self.assertEqual(capped4[-1].tier, 3)
        self.assertIn(audios[1].id, [c.window.id for c in capped4])
        # Legacy strict tier filling remains available explicitly.
        legacy = fuse_spikes(chats, audios, max_clips=3, fair_pool=False)
        self.assertEqual(
            [c.window.id for c in legacy], [both.id, chat_a.id, chat_b.id])
        self.assertEqual(fuse_spikes(chats, audios, max_clips=0), [])
        self.assertEqual(len(fuse_spikes(chats, audios, max_clips=99)), 5)

    def test_strict_mode_excludes_tier3(self):
        chat = chat_window(100, 3.0)
        matched = audio_window(103, 2.0, n=1)
        far_shout = audio_window(500, 10.0, n=2)
        clips = fuse_spikes(
            [chat], [matched, far_shout], require_correspondence=True
        )
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].tier, 1)
        # Strict + no chat at all: volume may not stand alone -> empty.
        self.assertEqual(
            fuse_spikes([], [far_shout], require_correspondence=True), []
        )

    def test_no_chat_all_audio_is_tier3(self):
        quieter = audio_window(100, 2.0, n=1)
        louder = audio_window(300, 5.0, n=2)
        clips = fuse_spikes([], [quieter, louder])
        self.assertEqual([c.window.id for c in clips], [louder.id, quieter.id])
        self.assertTrue(all(c.tier == 3 for c in clips))
        self.assertTrue(all(c.source == "audio" for c in clips))
        self.assertEqual(clips[0].combined_score, 5.0)
        d = clips[0].to_dict()
        self.assertEqual((d["tier"], d["source"]), (3, "audio"))
        self.assertEqual(d["message_count"], 0)


class TestChatPlusVolume(unittest.TestCase):
    def test_overlap_ranks_highest_and_labelled_both(self):
        plain = chat_window(100, 4.0, n=1)
        shouted = chat_window(300, 4.0, n=2)
        shout = audio_window(305, 3.16)  # +10 dB -> strength 0.5
        clips = fuse_spikes([plain, shouted], [shout])
        self.assertEqual([c.window.id for c in clips], [shouted.id, plain.id])
        top = clips[0]
        self.assertEqual(top.tier, 1)
        self.assertEqual(top.signals, ["chat", "volume"])
        self.assertEqual(top.source, "chat+volume")
        self.assertEqual(top.chat_score, 4.0)
        self.assertEqual(top.volume_score, 3.16)
        self.assertAlmostEqual(top.combined_score, 4.0 * 1.25, places=2)
        self.assertEqual(top.audio_peak_time, 305.0)
        d = top.to_dict()
        self.assertEqual(d["id"], shouted.id)  # original id kept
        self.assertEqual(d["source"], "chat+volume")
        self.assertEqual(d["tier"], 1)
        self.assertEqual(d["priority_label"], "Chat + volume")
        self.assertEqual(d["signals"], ["chat", "volume"])
        self.assertAlmostEqual(d["combined_score"], 5.0, places=2)
        self.assertEqual(d["audio_peak_time"], 305.0)
        self.assertEqual(d["message_count"], 50)  # window fields merged

    def test_chat_only_still_clips(self):
        clips = fuse_spikes([chat_window(100, 3.5)], [])
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].tier, 2)
        self.assertEqual(clips[0].signals, ["chat"])
        self.assertEqual(clips[0].source, "chat")
        self.assertEqual(clips[0].combined_score, 3.5)
        self.assertEqual(clips[0].volume_score, 0.0)
        self.assertIsNone(clips[0].audio_peak_time)
        self.assertIsNone(clips[0].to_dict()["audio_peak_time"])

    def test_weak_volume_below_min_multiplier_ignored(self):
        chat = chat_window(100, 4.0)
        weak = audio_window(101, 1.4)  # below default 1.5 gate
        clips = fuse_spikes([chat], [weak])
        # Weak volume neither boosts nor appears as tier 3.
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].tier, 2)
        self.assertEqual(clips[0].combined_score, 4.0)
        # Sensitivity is tunable: lowering the gate lets it match.
        clips = fuse_spikes([chat], [weak], min_volume_multiplier=1.0)
        self.assertEqual(clips[0].tier, 1)
        self.assertGreater(clips[0].combined_score, 4.0)

    def test_weak_audio_filtered_without_chat_too(self):
        self.assertEqual(fuse_spikes([], [audio_window(100, 1.2)]), [])
        clips = fuse_spikes(
            [], [audio_window(100, 1.2)], min_volume_multiplier=0
        )
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].tier, 3)

    def test_one_audio_boosts_only_nearest_chat(self):
        near = chat_window(100, 4.0, n=1)
        farther = chat_window(115, 4.0, n=2)
        shout = audio_window(104, 3.16)  # within tolerance of both peaks
        clips = fuse_spikes([near, farther], [shout])
        by_id = {c.window.id: c for c in clips}
        self.assertEqual(by_id[near.id].tier, 1)
        self.assertEqual(by_id[farther.id].tier, 2)
        self.assertEqual(by_id[farther.id].combined_score, 4.0)
        self.assertEqual(len(clips), 2)  # shout not duplicated as tier 3

    def test_strongest_audio_wins_per_chat_no_stacking_no_duplicate(self):
        chat = chat_window(100, 4.0)
        clips = fuse_spikes(
            [chat], [audio_window(99, 2.0, n=1), audio_window(103, 10.0, n=2)]
        )
        self.assertEqual(len(clips), 1)  # weaker match not tier-3 duplicate
        self.assertEqual(clips[0].volume_score, 10.0)
        self.assertEqual(clips[0].audio_peak_time, 103.0)
        # Capped: max boost is +50% at default weight, never stacked.
        self.assertAlmostEqual(clips[0].combined_score, 6.0, places=6)

    def test_no_windows_no_clips(self):
        self.assertEqual(fuse_spikes([], []), [])


class TestTolerance(unittest.TestCase):
    def test_tolerance_boundary_inclusive(self):
        chat = chat_window(100, 4.0)  # clip 90-110
        at_edge = audio_window(112, 2.0)  # exactly 12s from peak, outside clip
        clips = fuse_spikes([chat], [at_edge], tolerance_seconds=12.0)
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].tier, 1)

    def test_just_beyond_tolerance_becomes_tier3(self):
        chat = chat_window(100, 4.0)
        beyond = audio_window(112.5, 2.0)
        clips = fuse_spikes([chat], [beyond], tolerance_seconds=12.0)
        self.assertEqual([c.tier for c in clips], [2, 3])
        self.assertEqual(clips[1].window.id, beyond.id)
        # ...and strict mode drops it instead.
        strict = fuse_spikes(
            [chat], [beyond], tolerance_seconds=12.0,
            require_correspondence=True,
        )
        self.assertEqual([c.tier for c in strict], [2])

    def test_peak_inside_clip_window_matches_beyond_tolerance(self):
        wide = chat_window(100, 4.0, clip_start=70, clip_end=140)
        inside = audio_window(130, 2.0)  # 30s from peak, inside clip window
        clips = fuse_spikes([wide], [inside], tolerance_seconds=12.0)
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].tier, 1)


class TestRankingAndScoring(unittest.TestCase):
    def test_peak_time_tiebreak_within_tier(self):
        a = chat_window(300, 4.0, n=1)
        b = chat_window(100, 4.0, n=2)  # same score, earlier peak first
        c = chat_window(200, 6.0, n=3)
        clips = fuse_spikes([a, b, c], [])
        self.assertEqual([x.window.id for x in clips], [c.id, b.id, a.id])

    def test_normalized_volume_strength(self):
        self.assertEqual(normalized_volume_strength(0.5), 0.0)
        self.assertEqual(normalized_volume_strength(1.0), 0.0)
        self.assertAlmostEqual(normalized_volume_strength(2.0), 0.301, places=3)
        self.assertAlmostEqual(normalized_volume_strength(3.1623), 0.5, places=3)
        self.assertEqual(normalized_volume_strength(10.0), 1.0)
        self.assertEqual(normalized_volume_strength(100.0), 1.0)  # capped

    def test_volume_weight_zero_disables_boost_but_keeps_tier1(self):
        clips = fuse_spikes(
            [chat_window(100, 4.0)], [audio_window(101, 10.0)],
            volume_weight=0.0,
        )
        self.assertEqual(clips[0].tier, 1)
        self.assertEqual(clips[0].combined_score, 4.0)

    def test_invalid_params_raise(self):
        with self.assertRaises(ValueError):
            fuse_spikes([], [], tolerance_seconds=-1)
        with self.assertRaises(ValueError):
            fuse_spikes([], [], volume_weight=-0.1)
        with self.assertRaises(ValueError):
            fuse_spikes([], [], min_volume_multiplier=-1)
        with self.assertRaises(ValueError):
            fuse_spikes([], [], max_clips=-1)

    def test_fused_clip_defaults(self):
        clip = FusedClip(window=chat_window(100, 3.0))
        self.assertEqual(clip.signals, ["chat"])
        self.assertEqual(clip.tier, 2)
        self.assertEqual(clip.priority_label, "Chat only")
        self.assertEqual(clip.source, "chat")


class TestFairPoolStarvation(unittest.TestCase):
    def test_twenty_chat_spikes_do_not_starve_tier3(self):
        chats = [chat_window(1000 + i * 100, 5.0, n=i + 1) for i in range(20)]
        audios = [audio_window(50000 + i * 100, 9.0, n=i + 1)
                  for i in range(10)]
        pool = fuse_spikes(chats, audios, max_clips=20)
        tiers = [c.tier for c in pool]
        self.assertEqual(len(pool), 20)
        # Chat-only + volume-only shares renormalise to 12/8.
        self.assertEqual(tiers.count(3), 8)
        self.assertEqual(tiers.count(2), 12)
        # Pool stays tier-ordered; best volume-only moments are kept.
        self.assertEqual(tiers, sorted(tiers))

    def test_fair_pool_with_all_tiers_and_unused_share(self):
        chats = [chat_window(100 + i * 100, 5.0, n=i + 1) for i in range(30)]
        matched = [audio_window(102, 3.0, n=1)]  # one tier-1 clip only
        far = [audio_window(50000 + i * 100, 9.0, n=i + 2) for i in range(10)]
        pool = fuse_spikes(chats, matched + far, max_clips=20)
        tiers = [c.tier for c in pool]
        self.assertEqual(len(pool), 20)
        self.assertEqual(tiers.count(1), 1)   # unused tier-1 share flows on
        self.assertGreaterEqual(tiers.count(3), 5)  # tier-3 guarantee


if __name__ == "__main__":
    unittest.main()
