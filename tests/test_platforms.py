"""Platform detection + downloader argv safety tests (stdlib only, no network)."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import fetch_stream
from src.platforms import detect_platform


class TestYouTube(unittest.TestCase):
    def test_watch(self):
        info = detect_platform("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        self.assertIsNone(info.error)
        self.assertEqual(info.platform, "youtube")
        self.assertEqual(info.chat_support, "youtube_replay")
        self.assertFalse(info.is_live_channel)

    def test_youtu_be(self):
        info = detect_platform("https://youtu.be/dQw4w9WgXcQ?t=42")
        self.assertEqual((info.platform, info.error), ("youtube", None))

    def test_shorts_and_live_and_mobile(self):
        for url in (
            "https://www.youtube.com/shorts/abc123",
            "https://www.youtube.com/live/abc123",
            "https://m.youtube.com/watch?v=abc123",
        ):
            info = detect_platform(url)
            self.assertEqual(info.platform, "youtube", url)
            self.assertIsNone(info.error, url)

    def test_channel_page_rejected(self):
        info = detect_platform("https://www.youtube.com/@SomeChannel")
        self.assertIsNotNone(info.error)
        self.assertEqual(info.platform, "youtube")


class TestTwitch(unittest.TestCase):
    def test_vod(self):
        info = detect_platform("https://www.twitch.tv/videos/1234567890")
        self.assertIsNone(info.error)
        self.assertEqual(info.platform, "twitch")
        self.assertEqual(info.chat_support, "twitch_optional")

    def test_clips_have_no_chat_replay(self):
        for url in (
            "https://www.twitch.tv/somechannel/clip/FunnyClipSlug",
            "https://clips.twitch.tv/FunnyClipSlug",
        ):
            info = detect_platform(url)
            self.assertIsNone(info.error, url)
            self.assertEqual(info.platform, "twitch", url)
            # Honest: clips carry no chat replay -> audio fallback labelling.
            self.assertEqual(info.chat_support, "none_audio_fallback", url)

    def test_live_channel_is_clear_error(self):
        info = detect_platform("https://www.twitch.tv/somechannel")
        self.assertTrue(info.is_live_channel)
        self.assertIsNotNone(info.error)
        self.assertIn("VOD", info.error)


class TestOtherPlatforms(unittest.TestCase):
    def test_kick_vod_and_channel(self):
        info = detect_platform("https://kick.com/chan/videos/550e8400-e29b-41d4-a716-446655440000")
        self.assertEqual((info.platform, info.error), ("kick", None))
        self.assertEqual(info.chat_support, "none_audio_fallback")
        live = detect_platform("https://kick.com/chan")
        self.assertTrue(live.is_live_channel)
        self.assertIsNotNone(live.error)

    def test_vimeo_facebook_instagram_x_tiktok(self):
        cases = {
            "https://vimeo.com/123456789": "vimeo",
            "https://www.facebook.com/somepage/videos/123456": "facebook",
            "https://fb.watch/abc123/": "facebook",
            "https://www.instagram.com/reel/ABC123/": "instagram",
            "https://x.com/user/status/123456789": "x",
            "https://twitter.com/user/status/123456789": "x",
            "https://www.tiktok.com/@user/video/123456789": "tiktok",
            "https://vm.tiktok.com/ZMabc123/": "tiktok",
        }
        for url, platform in cases.items():
            info = detect_platform(url)
            self.assertEqual(info.platform, platform, url)
            self.assertIsNone(info.error, url)
            self.assertEqual(info.chat_support, "none_audio_fallback", url)

    def test_profile_pages_rejected(self):
        for url in (
            "https://www.instagram.com/someuser/",
            "https://x.com/someuser",
            "https://www.tiktok.com/@someuser",
        ):
            self.assertIsNotNone(detect_platform(url).error, url)

    def test_generic_https_is_other(self):
        info = detect_platform("https://videos.example.com/watch/123")
        self.assertIsNone(info.error)
        self.assertEqual(info.platform, "other")
        self.assertIn("yt-dlp may support it", info.display_name)
        self.assertEqual(info.chat_support, "none_audio_fallback")


class TestRejections(unittest.TestCase):
    def test_rejected_urls(self):
        for url in (
            "http://localhost:8000/video",
            "https://127.0.0.1/video",
            "https://192.168.1.10/video",
            "https://10.0.0.5/video",
            "https://[::1]/video",
            "https://user:password@example.com/video",
            "ftp://example.com/video",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "https:///missing-host",
            "https://intranet/video",
            "",
            "   ",
            "not a url",
            None,
            42,
        ):
            info = detect_platform(url)
            self.assertIsNotNone(info.error, repr(url))
            self.assertFalse(info.is_valid, repr(url))

    def test_lookalike_hosts_do_not_match(self):
        # Substring checks would be fooled by both of these; hostname parsing isn't.
        info = detect_platform("https://youtube.com.evil.example/watch?v=abc")
        self.assertNotEqual(info.platform, "youtube")
        info = detect_platform("https://evil.example/?next=https://www.youtube.com/watch?v=abc")
        self.assertNotEqual(info.platform, "youtube")
        self.assertFalse(fetch_stream.is_youtube_url("https://youtube.com.evil.example/watch?v=abc"))
        self.assertFalse(fetch_stream.is_twitch_url("https://evil.example/twitch.tv/videos/1"))
        self.assertTrue(fetch_stream.is_youtube_url("https://www.youtube.com/watch?v=abc"))
        self.assertTrue(fetch_stream.is_twitch_url("https://www.twitch.tv/videos/123"))


class TestDownloaderArgv(unittest.TestCase):
    """URLs come from a web form now: argv must be injection-safe."""

    def test_yt_dlp_argv_separator_and_caption_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)

            def fake_run(cmd, **kwargs):
                out_template = cmd[cmd.index("--output") + 1]
                base = Path(out_template).parent
                (base / "vid123.mp4").write_bytes(b"fake")
                (base / "vid123.en.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n")
                (base / "vid123.live_chat.json").write_text("{}\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            url = "https://www.youtube.com/watch?v=vid123"
            with mock.patch.object(fetch_stream.subprocess, "run", side_effect=fake_run) as run:
                video, chat, captions = fetch_stream.download_stream_chat_and_captions(url, work)
            cmd = run.call_args[0][0]
            self.assertEqual(cmd[-2:], ["--", url])  # URL can never parse as an option
            self.assertIn("--write-subs", cmd)
            self.assertIn("--write-auto-subs", cmd)
            self.assertTrue(any("live_chat" in a for a in cmd))
            self.assertEqual(video.name, "vid123.mp4")
            self.assertEqual(chat.name, "vid123.live_chat.json")
            self.assertEqual(captions.name, "vid123.en.srt")

            # Existing 2-tuple wrapper keeps CLI callers working.
            with mock.patch.object(fetch_stream.subprocess, "run", side_effect=fake_run):
                video2, chat2 = fetch_stream.download_stream_and_chat(url, work)
            self.assertEqual((video2.name, chat2.name), ("vid123.mp4", "vid123.live_chat.json"))

    def test_chat_downloader_argv_separator(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                if cmd[0] == "chat_downloader":
                    Path(cmd[cmd.index("--output") + 1]).write_text("[]")
                else:
                    base = Path(cmd[cmd.index("--output") + 1]).parent
                    (base / "vod9.mp4").write_bytes(b"fake")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            url = "https://www.twitch.tv/videos/999"
            with mock.patch.object(fetch_stream.subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(fetch_stream.shutil, "which", return_value="/usr/bin/chat_downloader"):
                _video, chat, captions = fetch_stream.download_stream_chat_and_captions(url, work)
            chat_cmd = [c for c in calls if c[0] == "chat_downloader"][0]
            self.assertEqual(chat_cmd[-2:], ["--", url])
            self.assertEqual(chat.name, "vod9.twitch_chat.json")
            self.assertIsNone(captions)


if __name__ == "__main__":
    unittest.main()
