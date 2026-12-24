import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import clipper
from src.detect_spikes import SpikeWindow

from src.post_caption import generate_post_caption
from src.reference_style import (
    HOOK_COLOUR, HOOK_FONT, decide_layout, fullscreen_filter,
    hook_title_ass, layout_heights, parse_facecam, split_filter,
)


class LayoutTests(unittest.TestCase):
    def test_equal_halves_no_bar_or_strip(self):
        # Brand bar + bottom strip removed 2026-12-23: clean
        # two-panel fill, panels meet at the centre seam.
        top, bottom = layout_heights(1920)
        self.assertEqual((top, bottom), (960, 960))
        self.assertEqual(top + bottom, 1920)

    def test_split_filter_gameplay_over_facecam(self):
        vf = split_filter(1080, 1920, "bottom-left")
        self.assertIn("[game][face]vstack=inputs=2", vf)
        self.assertIn("crop=iw*0.2500:ih*0.2800:iw*0.0000:ih*0.7200", vf)
        self.assertIn("scale=1080:960", vf)
        self.assertNotIn("drawbox", vf)   # no black brand bar
        self.assertNotIn("[bar]", vf)
        self.assertNotIn("[strip]", vf)

    def test_no_facecam_manual_split_falls_back_to_blur_fill(self):
        # Manual split override keeps the old blurred-fill bottom panel;
        # auto with no facecam goes full-screen instead (below).
        self.assertIsNone(parse_facecam("none"))
        self.assertIn("gblur", split_filter(facecam="none"))

    def test_auto_no_facecam_is_fullscreen(self):
        decision = decide_layout("auto", facecam="none")
        self.assertEqual(decision.layout, "fullscreen")
        self.assertIn("no facecam", decision.reason)

    def test_auto_irl_or_just_chatting_is_fullscreen(self):
        for kwargs in ({"category": "Just Chatting"},
                       {"category": "IRL"},
                       {"categories": ["Travel & Outdoors"]},
                       {"categories": ["People & Blogs"]},
                       {"source_kind": "irl"},
                       {"layout_hint": "no-game"},
                       {"title": "IRL day in Tokyo"}):
            self.assertEqual(decide_layout("auto", **kwargs).layout,
                             "fullscreen", kwargs)

    def test_auto_corner_facecam_over_gameplay_is_split(self):
        self.assertEqual(decide_layout("auto").layout, "split")
        self.assertEqual(
            decide_layout("auto", facecam="top-right",
                          category="Grand Theft Auto V").layout, "split")
        self.assertEqual(
            decide_layout("auto", facecam="0.7:0.6:0.3:0.4").layout,
            "split")

    def test_manual_fullscreen_overrides_everything(self):
        for kwargs in ({}, {"facecam": "bottom-left"},
                       {"category": "Grand Theft Auto V"}):
            decision = decide_layout("fullscreen", **kwargs)
            self.assertEqual(decision.layout, "fullscreen")
            self.assertIn("manual override", decision.reason)
        # Manual split also wins over an IRL hint / no facecam.
        self.assertEqual(
            decide_layout("split", facecam="none",
                          category="Just Chatting").layout, "split")
        with self.assertRaises(ValueError):
            decide_layout("zoom")

    def test_fullscreen_filter_no_partition_no_blur(self):
        vf = fullscreen_filter(1080, 1920)
        self.assertEqual(
            vf, "scale=1080:1920:force_original_aspect_ratio=increase,"
                "crop=1080:1920,setsar=1")
        self.assertNotIn("vstack", vf)
        self.assertNotIn("gblur", vf)
        self.assertNotIn("split=", vf)

    def test_hook_title_fullscreen_upper_third_not_seam(self):
        ass = hook_title_ass("He tries it live", layout="fullscreen")
        # Upper third of 1920 = 576, not the 933 seam position.
        self.assertIn(r"{\an2\pos(540,576)}", ass)
        self.assertNotIn("933", ass)

    def test_explicit_facecam_crop(self):
        self.assertEqual(parse_facecam("0.7:0.6:0.3:0.4"), (0.7, 0.6, 0.3, 0.4))
        self.assertIsNotNone(parse_facecam("bogus"))  # default preset

    def test_hook_title_centred_above_seam_coloured(self):
        ass = hook_title_ass("Zy0xxx on why C6 shouldn't be single target")
        # Horizontally centred (x=540), bottom-anchored just above
        # the 960px seam -- on the gameplay, not the creator's face.
        self.assertIn(r"{\an2\pos(540,933)}", ass)
        # Vivid colour, display font distinct from subtitle Arial,
        # heavy outline, no white bubble (BorderStyle 1, not 3).
        self.assertIn(HOOK_COLOUR, ass)
        self.assertIn(HOOK_FONT, ass)
        self.assertNotIn(",Arial,", ass)
        self.assertIn(",1,8.1,4.0,2,", ass)
        # Balanced two-line wrap, first ~4 seconds only.
        self.assertIn(r"Zy0xxx on why C6\Nshouldn't be single target", ass)
        self.assertIn("0:00:04.00", ass)

    def test_hook_title_empty_and_short(self):
        self.assertEqual(hook_title_ass(""), "")
        self.assertIn("He tries it live", hook_title_ass("He tries it live"))


class QueueLayoutMetadataTests(unittest.TestCase):
    def _queue(self, **kwargs):
        window = SpikeWindow(
            id="clip-001-100s", peak_time=100.0, clip_start=90.0,
            clip_end=110.0, peak_rate_per_sec=10.0,
            baseline_rate_per_sec=2.0, multiplier=5.0, message_count=40,
            sample_messages=["OMG"], source="chat")
        calls = {}

        def fake_cut(**cut_kwargs):
            calls.update(cut_kwargs)
            Path(cut_kwargs["output_path"]).write_bytes(b"x")
            return Path(cut_kwargs["output_path"])

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(clipper, "cut_vertical_reel",
                                  side_effect=fake_cut):
            queue_path = clipper.build_review_queue(
                video_path=Path(tmp) / "vid.mp4", windows=[window],
                output_dir=Path(tmp) / "clips", **kwargs)
            queue = json.loads(queue_path.read_text())
        return queue[0], calls

    def test_auto_none_facecam_queue_records_fullscreen(self):
        entry, calls = self._queue(mode="auto", facecam="none")
        self.assertEqual(calls["mode"], "fullscreen")
        self.assertEqual(entry["layout_mode"], "fullscreen")
        self.assertEqual(entry["resolved_layout"], "fullscreen")
        self.assertEqual(entry["layout_requested"], "auto")
        self.assertIn("no facecam", entry["layout_reason"])
        self.assertEqual(entry["facecam"], "none")
        self.assertEqual(entry["volume_score"], 0.0)

    def test_auto_irl_category_queue_records_fullscreen(self):
        entry, calls = self._queue(mode="auto", category="Just Chatting")
        self.assertEqual(calls["mode"], "fullscreen")
        self.assertIn("just chatting", entry["layout_reason"])

    def test_manual_fullscreen_and_auto_split(self):
        entry, calls = self._queue(mode="fullscreen",
                                   category="Grand Theft Auto V")
        self.assertEqual(calls["mode"], "fullscreen")
        self.assertIn("manual override", entry["layout_reason"])
        entry, calls = self._queue(mode="auto",
                                   category="Grand Theft Auto V")
        self.assertEqual(calls["mode"], "split")
        self.assertEqual(entry["resolved_layout"], "split")


class CutFilterTests(unittest.TestCase):
    def _vf(self, **kwargs):
        captured = {}

        def fake_run(cmd, **_kw):
            captured["cmd"] = cmd
            class R:  # noqa: D401 - minimal CompletedProcess stand-in
                returncode = 0
            return R()

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(clipper, "require_binary",
                                  return_value="ffmpeg"), \
                mock.patch.object(clipper.subprocess, "run",
                                  side_effect=fake_run):
            clipper.cut_vertical_reel(
                Path(tmp) / "vid.mp4", Path(tmp) / "out.mp4",
                0.0, 20.0, **kwargs)
        cmd = captured["cmd"]
        return cmd[cmd.index("-vf") + 1]

    def test_auto_none_facecam_filter_has_no_vstack(self):
        vf = self._vf(mode="auto", facecam="none")
        self.assertNotIn("vstack", vf)
        self.assertNotIn("gblur", vf)
        self.assertIn("scale=1080:1920", vf)
        self.assertIn("crop=1080:1920", vf)

    def test_auto_corner_gameplay_filter_is_split(self):
        vf = self._vf(mode="auto", facecam="bottom-left",
                      category="Grand Theft Auto V")
        self.assertIn("vstack=inputs=2", vf)

    def test_manual_fullscreen_overrides_corner_facecam(self):
        vf = self._vf(mode="fullscreen", facecam="bottom-left")
        self.assertNotIn("vstack", vf)


class PostCaptionFormatTests(unittest.TestCase):
    def test_hook_blank_long_paragraph_no_stats(self):
        post = generate_post_caption(
            transcript=("I want you to draw a house. Okay stop stop. "
                        "This looks like a little kid made this. "
                        "Make everything green right now please."),
            streamer="Zy0xxx", platform="twitch",
            source_title="HUGE STREAM TITLE", multiplier=3.2,
            peak_time=754, hook_text="Zy0xxx tries the AI assistant",
            signals=["chat"])
        lines = post["caption"].split("\n")
        self.assertEqual(lines[0], "Zy0xxx tries the AI assistant")
        self.assertEqual(lines[1], "")
        self.assertGreater(len(lines[2].split()), 25)
        self.assertIn("Zy0xxx", lines[2])
        self.assertNotIn("HUGE STREAM TITLE", post["caption"])
        self.assertNotIn("12:34", post["caption"])
        self.assertNotIn("spike", post["caption"].lower())
        self.assertLessEqual(len(post["hashtags"]), 5)


if __name__ == "__main__":
    unittest.main()
