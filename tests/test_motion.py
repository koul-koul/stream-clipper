"""Tests for src/motion.py — unit tests plus one real FFmpeg burn-in test.

The integration test generates a tiny synthetic clip (testsrc + sine, like the
demo), burns merged captions+motion ASS with the progress bar and punch-in
zoom, and checks the output with ffprobe. It skips gracefully (and says why)
when ffmpeg/ffprobe or the libass-backed subtitles filter is unavailable.
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.captions import Cue, build_ass
from src.motion import (
    MotionSettings,
    build_motion_ass,
    merge_ass,
    progress_bar_filter,
    punch_in_filter,
)


class MotionSettingsTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        settings = MotionSettings()
        self.assertTrue(settings.enabled)
        self.assertEqual(settings.intensity, "subtle")
        with self.assertRaises(ValueError):
            MotionSettings(intensity="extreme")


class BuildMotionAssTests(unittest.TestCase):
    def test_hook_and_badge_events(self):
        ass = build_motion_ass(peak_offset_seconds=10.0, duration=20.0,
                               spike_label="3.2x chat spike!", spike_score=3.2)
        self.assertIn("Style: MotionHook,", ass)
        self.assertIn("Style: MotionBadge,", ass)
        # Hook: 0 -> 1.5s (subtle), upper-cased label, fade + ease-out pop.
        self.assertIn("Dialogue: 1,0:00:00.00,0:00:01.50,MotionHook,", ass)
        self.assertIn("3.2X CHAT SPIKE!", ass)
        self.assertIn("\\fad(", ass)
        self.assertIn("\\t(0,280,0.45,", ass)
        # Badge pops in just before the peak and lingers after it.
        self.assertIn("Dialogue: 1,0:00:09.75,0:00:11.75,MotionBadge,", ass)
        self.assertIn("3.2x SPIKE", ass)

    def test_badge_without_score_and_label_escaping(self):
        ass = build_motion_ass(5.0, 10.0, "GG {insane} play")
        self.assertIn("GG \\{INSANE\\} PLAY", ass)
        self.assertIn("}SPIKE", ass)

    def test_bold_is_bigger_and_longer(self):
        subtle = build_motion_ass(10.0, 20.0, "hype", intensity="subtle")
        bold = build_motion_ass(10.0, 20.0, "hype", intensity="bold")
        self.assertIn("0:00:01.50,MotionHook", subtle)
        self.assertIn("0:00:02.00,MotionHook", bold)
        self.assertNotEqual(subtle, bold)

    def test_peak_clamped_and_short_clip(self):
        ass = build_motion_ass(peak_offset_seconds=999.0, duration=4.0,
                               spike_label="hype")
        self.assertIn("0:00:03.75,0:00:04.00,MotionBadge", ass)
        short = build_motion_ass(0.5, 1.0, "hype")
        self.assertIn("0:00:00.00,0:00:01.00,MotionHook", short)  # hook capped

    def test_disabled_settings_yield_eventless_document(self):
        ass = build_motion_ass(5.0, 10.0, "hype",
                               settings=MotionSettings(enabled=False))
        self.assertIn("[Events]", ass)
        self.assertNotIn("Dialogue:", ass)

    def test_toggles_and_invalid_args(self):
        ass = build_motion_ass(5.0, 10.0, "hype",
                               settings=MotionSettings(show_badge=False))
        self.assertIn("MotionHook", ass)
        self.assertNotIn(",MotionBadge,", ass)
        with self.assertRaises(ValueError):
            build_motion_ass(5.0, 0.0, "hype")
        with self.assertRaises(ValueError):
            build_motion_ass(5.0, 10.0, "hype", intensity="extreme")

    def test_hook_text_quote_replaces_spike_label_for_2_2_seconds(self):
        ass = build_motion_ass(
            peak_offset_seconds=10.0, duration=20.0,
            spike_label="3.2x chat spike!", spike_score=3.2,
            hook_text="Wait, he actually said that out loud?!")
        # Exact quote, case preserved, on the card for ~2.2 s...
        self.assertIn("Dialogue: 1,0:00:00.00,0:00:02.20,MotionHookQuote,", ass)
        self.assertIn("Wait, he actually said that out loud?!", ass)
        # ...and the spike label does not replace/share the card.
        self.assertNotIn("3.2X CHAT SPIKE!", ass)
        self.assertNotIn(",MotionHook,", ass)
        # Spike badge at the peak is unchanged.
        self.assertIn("Dialogue: 1,0:00:09.75,0:00:11.75,MotionBadge,", ass)
        self.assertIn("3.2x SPIKE", ass)

    def test_hook_text_style_is_dark_minimal_top_safe_zone(self):
        ass = build_motion_ass(10.0, 20.0, "hype", intensity="bold",
                               hook_text="a short honest quote from the stream")
        line = next(ln for ln in ass.splitlines()
                    if ln.startswith("Style: MotionHookQuote,"))
        fields = line.split(",")
        self.assertTrue(40 <= int(fields[2]) <= 56)   # readable, not loud
        self.assertEqual(fields[3], "&H00FFFFFF")     # white text, no accent
        self.assertEqual(fields[15], "3")             # opaque-box border style
        self.assertEqual(fields[18], "8")             # top-center
        self.assertGreaterEqual(int(fields[21]), 120)  # below top platform UI
        # Even bold intensity keeps the quote card at 2.2 s.
        self.assertIn("0:00:02.20,MotionHookQuote", ass)

    def test_long_hook_text_wraps_to_two_lines_and_truncates_safely(self):
        hook = ("this is a very long quote that keeps going and going "
                "well past what any viewer could read in two seconds flat")
        ass = build_motion_ass(10.0, 20.0, "hype", hook_text=hook)
        dialogue = next(ln for ln in ass.splitlines()
                        if ",MotionHookQuote," in ln)
        text = dialogue.rsplit("}", 1)[-1]
        lines = text.split("\\N")
        self.assertLessEqual(len(lines), 2)
        for line in lines:
            self.assertLessEqual(len(line), 42)
        self.assertIn("…", text)               # truncation is visible
        self.assertNotIn("two seconds flat", text)

    def test_hook_text_clamped_to_short_duration_and_escaped(self):
        ass = build_motion_ass(0.5, 1.0, "hype",
                               hook_text="GG {no way} \\o/")
        self.assertIn("Dialogue: 1,0:00:00.00,0:00:01.00,MotionHookQuote,", ass)
        self.assertIn("GG \\{no way\\} \\\\o/", ass)  # escaped, case kept

    def test_empty_hook_text_is_back_compatible(self):
        for hook_text in ("", "   "):
            ass = build_motion_ass(10.0, 20.0, "3.2x chat spike!",
                                   spike_score=3.2, hook_text=hook_text)
            self.assertNotIn("MotionHookQuote", ass)
            self.assertIn(
                "Dialogue: 1,0:00:00.00,0:00:01.50,MotionHook,", ass)
            self.assertIn("3.2X CHAT SPIKE!", ass)


class FilterTests(unittest.TestCase):
    def test_progress_bar_filter(self):
        fragment = progress_bar_filter(duration=20.0, width=1080, height=1920)
        self.assertTrue(fragment.startswith("drawbox="))
        self.assertIn("w='iw*min(1,t/20.000)'", fragment)
        self.assertIn("t=fill", fragment)
        bold = progress_bar_filter(20.0, 1080, 1920, intensity="bold")
        self.assertIn("0xFFD700", bold)
        self.assertNotEqual(fragment, bold)

    def test_progress_bar_disabled(self):
        self.assertEqual(progress_bar_filter(20.0, intensity="off"), "")
        self.assertEqual(progress_bar_filter(20.0, enabled=False), "")
        with self.assertRaises(ValueError):
            progress_bar_filter(0.0)

    def test_punch_in_filter(self):
        fragment = punch_in_filter(peak_offset=10.0, duration=20.0,
                                   width=1080, height=1920)
        self.assertIn("scale=", fragment)
        self.assertIn("eval=frame", fragment)
        self.assertIn("exp(-pow((t-10.000)/0.6,2))", fragment)  # Gaussian bump
        self.assertIn("crop=1080:1920:", fragment)
        self.assertIn("setsar=1", fragment)
        bold = punch_in_filter(10.0, 20.0, intensity="bold")
        self.assertIn("0.12*exp", bold)

    def test_punch_in_disabled_and_clamped(self):
        self.assertIsNone(punch_in_filter(10.0, 20.0, intensity="off"))
        self.assertIsNone(punch_in_filter(10.0, 20.0, enabled=False))
        clamped = punch_in_filter(999.0, 20.0)
        self.assertIn("(t-20.000)", clamped)
        with self.assertRaises(ValueError):
            punch_in_filter(10.0, 0.0)


class MergeAssTests(unittest.TestCase):
    def test_merge_captions_and_motion(self):
        captions = build_ass([Cue(0.0, 2.0, "hello world")])
        motion = build_motion_ass(5.0, 10.0, "hype moment")
        merged = merge_ass(captions, motion)
        for style in ("Caption,", "CaptionPhrase,", "MotionHook,", "MotionBadge,"):
            self.assertIn(f"Style: {style}", merged)
        self.assertEqual(merged.count("[Events]"), 1)
        self.assertEqual(merged.count("Dialogue:"), 3)  # 1 caption + hook + badge
        self.assertIn("PlayResX: 1080", merged)

    def test_merge_requires_a_document(self):
        with self.assertRaises(ValueError):
            merge_ass()
        with self.assertRaises(ValueError):
            merge_ass("", "  ")


def _ffmpeg_has_subtitles_filter(ffmpeg):
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-filters"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return any(line.split()[1:2] == ["subtitles"]
               for line in out.stdout.splitlines() if line.split())


class FfmpegBurnInTests(unittest.TestCase):
    def test_burn_captions_motion_progress_and_punch_in(self):
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            self.skipTest("ffmpeg/ffprobe not on PATH")
        if not _ffmpeg_has_subtitles_filter(ffmpeg):
            self.skipTest("ffmpeg lacks libass subtitles filter")

        width, height, duration = 270, 480, 3.0  # small/fast stand-in for 1080x1920
        cues = [Cue(0.2, 2.8, "hello brave world",
                    words=[(0.2, 1.0, "hello"), (1.0, 1.9, "brave"),
                           (1.9, 2.8, "world")])]
        combined = merge_ass(
            build_ass(cues, width=width, height=height),
            build_motion_ass(1.5, duration, "2.5x chat spike!",
                             width=width, height=height, spike_score=2.5),
        )
        filters = ",".join(filter(None, [
            punch_in_filter(1.5, duration, width, height),
            progress_bar_filter(duration, width, height),
            "subtitles=combined.ass",
        ]))

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            (workdir / "combined.ass").write_text(combined, encoding="utf-8")
            output = workdir / "out.mp4"
            cmd = [
                ffmpeg, "-y",
                "-f", "lavfi", "-i",
                f"testsrc=size={width}x{height}:rate=24:duration={duration}",
                "-f", "lavfi", "-i",
                f"sine=frequency=440:duration={duration}",
                "-vf", filters,
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(output),
            ]
            proc = subprocess.run(cmd, cwd=workdir, capture_output=True,
                                  text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            self.assertTrue(output.is_file() and output.stat().st_size > 0)

            probe = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries",
                 "format=duration:stream=width,height,codec_type",
                 "-of", "default=noprint_wrappers=1", str(output)],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(probe.returncode, 0, probe.stderr)
            self.assertIn(f"width={width}", probe.stdout)
            self.assertIn(f"height={height}", probe.stdout)
            probed = float([ln for ln in probe.stdout.splitlines()
                            if ln.startswith("duration=")][0].split("=")[1])
            self.assertAlmostEqual(probed, duration, delta=0.6)


if __name__ == "__main__":
    unittest.main()
