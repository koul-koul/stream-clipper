import unittest

from src.post_caption import generate_post_caption
from src.reference_style import (
    HOOK_COLOUR, HOOK_FONT, hook_title_ass, layout_heights, parse_facecam,
    split_filter,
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

    def test_no_facecam_falls_back_to_blur_fill(self):
        self.assertIsNone(parse_facecam("none"))
        self.assertIn("gblur", split_filter(facecam="none"))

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


class PostCaptionFormatTests(unittest.TestCase):
    def test_hook_blank_long_paragraph_no_stats(self):
        post = generate_post_caption(
            transcript=("I want you to draw a house. Okay stop stop. "
                        "This looks like a little kid made this. "
                        "Make everything green right now please."),
            streamer="Zy0xxx", platform="twitch",
            source_title="HUGE STREAM TITLE", multiplier=3.2,
            peak_time=754, hook_text="Zy0xxx tries the AI assistant",
            signals=["chat", "volume"])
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
