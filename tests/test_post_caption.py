import unittest

from src.post_caption import format_timestamp, generate_post_caption, humanize


class HumanizeTests(unittest.TestCase):
    def test_strips_ai_stock_phrases(self):
        out = humanize("You won't believe what happened next. "
                       "In this video, watch as he does an absolutely insane play!")
        self.assertNotIn("won't believe", out.lower())
        self.assertNotIn("in this video", out.lower())
        self.assertNotIn("insane", out.lower())

    def test_em_dash_overuse_collapsed(self):
        out = humanize("He saw it — he screamed — chat exploded — nobody moved")
        self.assertLessEqual(out.count("—"), 1)

    def test_generic_hype_and_cta_removed(self):
        out = humanize("This epic viral moment! Don't forget to like and follow for more.")
        self.assertNotIn("epic", out.lower())
        self.assertNotIn("viral", out.lower())
        self.assertNotIn("like and follow", out.lower())


class GenerateTests(unittest.TestCase):
    def test_transcript_quote_leads_hooks_and_caption(self):
        post = generate_post_caption(
            transcript="Wait, what are you doing? No no no, get out of there right now!",
            tier=1, signals=["chat", "volume"], multiplier=4.2,
            peak_time=754, source_title="Ranked grind with viewers",
            streamer="BenDaDonnn", platform="YouTube")
        self.assertEqual(len(post["hooks"]), 3)
        self.assertEqual(post["hooks"][0]["formula"], "quote")
        self.assertTrue(post["caption"].startswith(post["hooks"][0]["text"]))
        self.assertIn("chat spike + volume spike", post["caption"])
        self.assertIn("12:34", post["caption"])
        self.assertIn("Ranked grind with viewers", post["caption"])
        self.assertIn("#BenDaDonnn", post["hashtags"])
        self.assertEqual(post["generated_from"], "transcript")
        scores = [h["score"] for h in post["hooks"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_no_transcript_falls_back_to_signals_honestly(self):
        post = generate_post_caption(
            tier=3, signals=["volume"], multiplier=2.1, peak_time=65)
        self.assertEqual(post["generated_from"], "signals")
        self.assertIn("audio peak", post["caption"])
        self.assertNotIn("chat spike", post["caption"])
        self.assertGreaterEqual(len(post["hooks"]), 2)

    def test_chat_samples_used_when_no_transcript(self):
        post = generate_post_caption(
            sample_messages=["HE ACTUALLY DID IT", "clip it"],
            tier=2, signals=["chat"], multiplier=3.0, peak_time=30)
        self.assertEqual(post["generated_from"], "chat")
        self.assertIn("chat spike", post["caption"])

    def test_caption_hook_inside_visible_prefix(self):
        post = generate_post_caption(
            transcript="Stop stop stop, look at the screen!",
            tier=2, signals=["chat"], peak_time=9)
        self.assertLessEqual(len(post["hooks"][0]["text"]), 125)

    def test_timestamp_format(self):
        self.assertEqual(format_timestamp(65), "1:05")
        self.assertEqual(format_timestamp(3725), "1:02:05")


if __name__ == "__main__":
    unittest.main()
