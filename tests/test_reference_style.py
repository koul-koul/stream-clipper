import unittest

from src.captions import Cue, build_ass
from src.post_caption import generate_post_caption
from src.reference_style import (
    brand_ass, hook_bubble_ass, layout_heights, parse_facecam, split_filter,
)


class LayoutTests(unittest.TestCase):
    def test_measured_proportions(self):
        panel, bar, strip = layout_heights(1920)
        self.assertEqual((panel, bar), (862, 82))
        self.assertEqual(2 * panel + bar + strip, 1920)

    def test_split_filter_gameplay_over_facecam(self):
        vf = split_filter(1080, 1920, "bottom-left")
        self.assertIn("[game][bar][face][strip]vstack=inputs=4", vf)
        self.assertIn("crop=iw*0.2500:ih*0.2800:iw*0.0000:ih*0.7200", vf)

    def test_no_facecam_falls_back_to_blur_fill(self):
        self.assertIsNone(parse_facecam("none"))
        self.assertIn("gblur", split_filter(facecam="none"))

    def test_explicit_facecam_crop(self):
        self.assertEqual(parse_facecam("0.7:0.6:0.3:0.4"), (0.7, 0.6, 0.3, 0.4))
        self.assertIsNotNone(parse_facecam("bogus"))  # default preset

    def test_brand_bar_platform_and_url(self):
        ass = brand_ass("twitch", "Zy0xxx", duration=30)
        self.assertIn("TWITCH", ass)
        self.assertIn("TWITCH.TV/ZY0XXX", ass)

    def test_hook_bubble(self):
        self.assertIn("Hook", hook_bubble_ass("He tries it live"))
        self.assertEqual(hook_bubble_ass(""), "")


class ReferenceCaptionTests(unittest.TestCase):
    def test_one_uppercase_word_at_a_time(self):
        cue = Cue(0, 2, "hello brave world",
                  words=[(0, 0.6, "hello"), (0.6, 1.3, "brave"),
                         (1.3, 2.0, "world")])
        ass = build_ass([cue], style="reference")
        for word in ("HELLO", "BRAVE", "WORLD"):
            self.assertIn(word, ass)
        self.assertNotIn("\\k", ass)
        self.assertNotIn("&H0000D7FF", ass)  # no yellow highlight

    def test_no_word_timings_split_evenly(self):
        ass = build_ass([Cue(0, 3, "one two three")], style="reference")
        self.assertIn("ONE", ass)
        self.assertIn("THREE", ass)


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
