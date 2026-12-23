"""Web API tests: stdlib only, no network, no ffmpeg dependency.

The pipeline's external steps (download, ffprobe duration, ffmpeg cutting)
are monkeypatched; detection, queue/caption building, routing, validation,
Range serving and publish dry-run run for real.
"""

import http.client
import json
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from src import clipper, fetch_stream, webapp
from src.detect_spikes import SpikeWindow


def _spiky_chat(path: Path) -> Path:
    messages = [{"time": float(t), "user": "v", "message": "gg"} for t in range(0, 65, 2)]
    messages += [{"time": 18.0 + i * 0.05, "user": f"h{i}", "message": "CLIP IT!"}
                 for i in range(20)]
    path.write_text(json.dumps(messages), encoding="utf-8")
    return path


def _fake_cut(video_path, output_path, start, end, mode="blur", **kwargs):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"x" * 100)
    # Simulate a captions sidecar written next to the clip.
    output_path.with_suffix(".srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8")
    return output_path


class WebAppTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.frontend = root / "frontend"
        cls.frontend.mkdir()
        (cls.frontend / "index.html").write_text("<h1>clipper</h1>", encoding="utf-8")
        (cls.frontend / "app.js").write_text("console.log(1)", encoding="utf-8")
        cls.output = root / "web_output"
        cls._patchers = [
            mock.patch.object(webapp, "FRONTEND_DIR", cls.frontend),
            mock.patch.object(webapp, "WEB_OUTPUT_DIR", cls.output),
        ]
        for p in cls._patchers:
            p.start()
        cls.server = webapp.create_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        for p in cls._patchers:
            p.stop()
        cls.tmp.cleanup()

    def setUp(self):
        with webapp._JOBS_LOCK:
            webapp._JOBS.clear()

    # -- helpers -------------------------------------------------------------
    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        payload = None
        hdrs = dict(headers or {})
        if body is not None:
            payload = body if isinstance(body, (str, bytes)) else json.dumps(body)
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            data = raw
        return resp.status, data, dict(resp.getheaders())

    def wait_job(self, job_id, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            status, job, _ = self.request("GET", f"/api/jobs/{job_id}")
            self.assertEqual(status, 200)
            if job["status"] in ("done", "error"):
                return job
            time.sleep(0.02)
        self.fail(f"job {job_id} did not finish")

    def patched_pipeline(self, download, audio_result=None):
        if audio_result is None:
            audio_result = ([], [{"t": 0.0, "db": -30.0}, {"t": 18.0, "db": -12.0}])
        return (
            mock.patch.object(webapp, "download_stream_chat_and_captions", side_effect=download),
            mock.patch.object(webapp, "get_video_duration", return_value=65.0),
            mock.patch.object(clipper, "cut_vertical_reel", side_effect=_fake_cut),
            mock.patch.object(webapp, "detect_audio_energy_spikes_with_timeline",
                              return_value=audio_result),
            # Deterministic "no transcript" path: when faster-whisper happens
            # to be installed, unmocked candidate transcription downloads a
            # model and these jobs time out instead of exercising the
            # retention-unverified behaviour they assert.
            mock.patch.object(
                webapp, "transcribe_windows",
                side_effect=webapp.CaptionsUnavailable("not installed in tests")),
        )


class TestHealthPlatformStatic(WebAppTestCase):
    def test_health_shape_and_honest_booleans(self):
        status, data, _ = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        for key in ("ffmpeg", "yt_dlp", "chat_downloader"):
            self.assertIsInstance(data[key], bool)

    def test_platform_endpoint(self):
        status, data, _ = self.request(
            "GET", "/api/platform?url=https%3A%2F%2Fwww.twitch.tv%2Fvideos%2F123")
        self.assertEqual(status, 200)
        self.assertEqual(data["platform"], "twitch")
        self.assertEqual(data["chat_support"], "twitch_optional")

        status, data, _ = self.request(
            "GET", "/api/platform?url=https%3A%2F%2Fwww.twitch.tv%2Fsomechannel")
        self.assertEqual(status, 400)
        self.assertTrue(data["is_live_channel"])
        self.assertIn("VOD", data["error"])

        status, data, _ = self.request("GET", "/api/platform?url=http%3A%2F%2Flocalhost%2Fx")
        self.assertEqual(status, 400)
        self.assertIn("error", data)

    def test_static_and_traversal(self):
        status, data, _ = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"clipper", data)
        status, _data, _ = self.request("GET", "/static/app.js")
        self.assertEqual(status, 200)
        status, _data, _ = self.request("GET", "/static/../src/webapp.py")
        self.assertEqual(status, 404)
        status, _data, _ = self.request("GET", "/api/nope")
        self.assertEqual(status, 404)


class TestValidation(WebAppTestCase):
    def test_bad_requests(self):
        cases = [
            ({"type": "bogus"}, "type"),
            ({"type": "url"}, "url is required"),
            ({"type": "url", "url": "https://www.twitch.tv/somechannel"}, "VOD"),
            ({"type": "url", "url": "https://www.youtube.com/watch?v=x",
              "settings": {"multiplier": 0.5}}, "multiplier"),
            ({"type": "demo", "settings": {"mode": "zoom"}}, "mode"),
            ({"type": "demo", "settings": {"captions": "sometimes"}}, "captions"),
            ({"type": "demo", "settings": {"caption_style": "neon"}}, "caption_style"),
            ({"type": "demo", "settings": {"motion": "wild"}}, "motion"),
            ({"type": "demo", "settings": {"min_msgs": 2.5}}, "min_msgs"),
            ({"type": "demo", "settings": {"before": 0, "after": 0}}, "before"),
            ({"type": "demo", "settings": {"max_height": 99999}}, "max_height"),
            ({"type": "demo", "settings": {"require_both_signals": "yes"}}, "require_both_signals"),
            ({"type": "demo", "settings": {"volume_sensitivity": 0.5}}, "volume_sensitivity"),
            ({"type": "demo", "settings": {"volume_sensitivity": 99}}, "volume_sensitivity"),
            ({"type": "demo", "settings": "fast"}, "settings"),
        ]
        for body, needle in cases:
            status, data, _ = self.request("POST", "/api/jobs", body)
            self.assertEqual(status, 400, body)
            self.assertIn(needle, data["error"], body)

    def test_non_json_and_oversized_body(self):
        status, data, _ = self.request("POST", "/api/jobs", "{not json")
        self.assertEqual(status, 400)
        status, data, _ = self.request(
            "POST", "/api/jobs", json.dumps({"type": "demo", "pad": "x" * 70000}))
        self.assertEqual(status, 413)

    def test_settings_defaults_include_captions_motion(self):
        settings = webapp.validate_settings({})
        self.assertEqual(settings["captions"], "auto")
        self.assertEqual(settings["retention_threshold"], 45.0)
        self.assertEqual(settings["caption_style"], "reference")
        self.assertEqual(settings["motion"], "off")
        settings = webapp.validate_settings(
            {"captions": "whisper", "caption_style": "minimal", "motion": "off"})
        self.assertEqual(settings["captions"], "whisper")
        self.assertFalse(webapp.validate_settings({})["require_both_signals"])
        self.assertEqual(webapp.validate_settings({})["volume_sensitivity"], 1.5)


class TestJobLifecycle(WebAppTestCase):
    def test_url_job_chat_based_with_captions_sidecar(self):
        def download(url, work_dir, max_height):
            work_dir.mkdir(parents=True, exist_ok=True)
            video = work_dir / "vid.mp4"
            video.write_bytes(b"fake")
            chat = _spiky_chat(work_dir / "vid.chat.json")
            captions = work_dir / "vid.en.srt"
            captions.write_text(
                "1\n00:00:08,000 --> 00:00:11,000\n"
                "Wait, hold on, watch what happens next.\n\n"
                "2\n00:00:11,000 --> 00:00:14,000\n"
                "I told everyone this shot was impossible.\n\n"
                "3\n00:00:14,000 --> 00:00:17,000\n"
                "Oh my god, did that really just happen?\n\n"
                "4\n00:00:17,000 --> 00:00:20,000\n"
                "Everyone is laughing, that was the craziest play!\n\n"
                "5\n00:00:20,000 --> 00:00:23,000\n"
                "That is why you never give up in this game.\n\n"
                "6\n00:00:23,000 --> 00:00:26,000\n"
                "I still cannot believe we actually won that.\n")
            return video, chat, captions

        patchers = self.patched_pipeline(download)
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])

        status, data, _ = self.request("POST", "/api/jobs", {
            "type": "url", "url": "https://www.youtube.com/watch?v=vid",
            "settings": {"captions": "auto", "motion": "bold"},
        })
        self.assertEqual(status, 201)
        self.assertEqual(data["status"], "queued")
        job = self.wait_job(data["id"])

        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["source"], "chat")
        self.assertFalse(job["is_demo"])
        self.assertEqual(job["platform"]["platform"], "youtube")
        self.assertTrue(job["platform_captions"])
        self.assertTrue(job["spikes"])
        self.assertTrue(all(s["source"] == "chat" for s in job["spikes"]))
        self.assertTrue(job["timeline"])
        self.assertEqual(len(job["clips"]), len(job["spikes"]))

        # Dual timelines + fused signal metadata (tier 2 chat-only here).
        self.assertEqual(job["audio_timeline"],
                         [{"t": 0.0, "db": -30.0}, {"t": 18.0, "db": -12.0}])
        self.assertEqual(job["spikes"][0]["signals"], ["chat"])
        self.assertEqual(job["spikes"][0]["tier"], 2)
        self.assertEqual(job["spikes"][0]["priority_label"], "Chat only")
        self.assertEqual(job["spikes"][0]["chat_score"], job["spikes"][0]["multiplier"])
        self.assertEqual(job["spikes"][0]["volume_score"], 0.0)
        self.assertEqual(job["spikes"][0]["combined_score"],
                         job["spikes"][0]["chat_score"])

        clip = job["clips"][0]
        self.assertEqual(clip["source"], "chat")
        self.assertEqual(clip["signals"], ["chat"])
        self.assertEqual(clip["combined_score"], clip["chat_score"])
        self.assertNotIn("chat spike", clip["caption"])
        self.assertEqual(clip["captions_status"], "platform")
        self.assertTrue(clip["retention_passed"], clip)
        self.assertGreaterEqual(clip["retention_score"], 45)
        self.assertIn("semantic", clip["retention_breakdown"])
        self.assertTrue(clip["hook_text"])
        self.assertIsNotNone(clip["srt_url"])  # sidecar next to clip is detected
        self.assertIsNotNone(clip["vtt_url"])

        # Clip file + Range seeking + sidecar serving.
        status, raw, headers = self.request("GET", clip["video_url"])
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Accept-Ranges"), "bytes")
        status, raw, headers = self.request(
            "GET", clip["video_url"], headers={"Range": "bytes=0-3"})
        self.assertEqual(status, 206)
        self.assertEqual(len(raw), 4)
        self.assertTrue(headers.get("Content-Range", "").startswith("bytes 0-3/"))
        status, raw, headers = self.request("GET", clip["srt_url"])
        self.assertEqual(status, 200)
        self.assertIn(b"impossible", raw)
        # Traversal / unknown files are refused.
        status, _d, _h = self.request(
            "GET", f"/api/jobs/{job['id']}/clips/..%2F..%2Fsecret.mp4")
        self.assertEqual(status, 404)
        status, _d, _h = self.request("GET", f"/api/jobs/{job['id']}/clips/nope.mp4")
        self.assertEqual(status, 404)

        # Publish is dry-run only; there is no live endpoint.
        status, data, _ = self.request(
            "POST", f"/api/jobs/{job['id']}/publish-dry-run", {"clip_id": clip["id"]})
        self.assertEqual(status, 200)
        self.assertTrue(data["dry_run"])
        status, _d, _h = self.request(
            "POST", f"/api/jobs/{job['id']}/publish", {"clip_id": clip["id"]})
        self.assertEqual(status, 404)
        status, _d, _h = self.request(
            "POST", f"/api/jobs/{job['id']}/publish-dry-run", {"clip_id": "nope"})
        self.assertEqual(status, 404)

    def test_audio_fallback_is_labelled_audio_never_chat(self):
        def download(url, work_dir, max_height):
            work_dir.mkdir(parents=True, exist_ok=True)
            video = work_dir / "vid.mp4"
            video.write_bytes(b"fake")
            return video, None, None  # no chat replay, no platform captions

        audio_window = SpikeWindow(
            id="audio-001-30s", peak_time=30.0, clip_start=20.0, clip_end=40.0,
            peak_rate_per_sec=-10.0, baseline_rate_per_sec=-30.0, multiplier=10.0,
            message_count=0,
            sample_messages=["Audio peak (-10.0 dB vs -30.0 dB median)"],
            source="audio",
        )
        patchers = self.patched_pipeline(
            download,
            audio_result=([audio_window], [{"t": 30.0, "db": -10.0}]))
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])

        status, data, _ = self.request("POST", "/api/jobs", {
            "type": "url", "url": "https://vimeo.com/123456789"})
        self.assertEqual(status, 201)
        job = self.wait_job(data["id"])
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["source"], "audio")
        self.assertFalse(job["platform_captions"])
        clip = job["clips"][0]
        self.assertEqual(clip["source"], "audio")
        self.assertNotIn("audio peak (", clip["caption"])
        self.assertNotIn("chat spike", clip["caption"])
        self.assertEqual(job["timeline"], [{"t": 30.0, "count": 10.0}])
        self.assertEqual(job["audio_timeline"], [{"t": 30.0, "db": -10.0}])
        self.assertEqual(clip["signals"], ["volume"])
        self.assertEqual(clip["tier"], 3)
        self.assertEqual(clip["priority_label"], "Volume only")
        self.assertEqual(clip["volume_score"], 10.0)
        self.assertEqual(clip["chat_score"], 0.0)
        self.assertEqual(clip["combined_score"], 10.0)

    def test_chat_present_no_chat_spikes_volume_fills_tier3(self):
        def download(url, work_dir, max_height):
            work_dir.mkdir(parents=True, exist_ok=True)
            video = work_dir / "vid.mp4"
            video.write_bytes(b"fake")
            chat = work_dir / "vid.chat.json"
            chat.write_text(json.dumps(
                [{"time": float(t * 6), "user": "v", "message": "hi"} for t in range(10)]))
            return video, chat, None

        loud = SpikeWindow(
            id="audio-001-30s", peak_time=30.0, clip_start=20.0, clip_end=40.0,
            peak_rate_per_sec=-8.0, baseline_rate_per_sec=-30.0, multiplier=12.0,
            message_count=0, sample_messages=["Audio peak"], source="audio")
        patchers = self.patched_pipeline(
            download, audio_result=([loud], [{"t": 30.0, "db": -8.0}]))
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])

        status, data, _ = self.request("POST", "/api/jobs", {
            "type": "url", "url": "https://www.youtube.com/watch?v=quiet"})
        job = self.wait_job(data["id"])
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["source"], "chat")  # chat was loaded
        # Priority tiers: no chat spikes, so the volume spike fills tier 3,
        # clearly labelled volume-only / audio, never as a chat spike.
        self.assertEqual(len(job["clips"]), 1)
        self.assertEqual(job["clips"][0]["tier"], 3)
        self.assertEqual(job["clips"][0]["priority_label"], "Volume only")
        self.assertEqual(job["clips"][0]["source"], "audio")
        self.assertNotIn("chat spike", job["clips"][0]["caption"])
        self.assertEqual(job["audio_timeline"], [{"t": 30.0, "db": -8.0}])

    def test_demo_job(self):
        def fake_demo(demo_dir):
            demo_dir.mkdir(parents=True, exist_ok=True)
            video = demo_dir / "sample_stream.mp4"
            video.write_bytes(b"fake")
            return video, _spiky_chat(demo_dir / "sample_chat.json")

        patchers = (
            mock.patch.object(webapp, "create_synthetic_demo_assets", side_effect=fake_demo),
            mock.patch.object(webapp, "get_video_duration", return_value=65.0),
            mock.patch.object(clipper, "cut_vertical_reel", side_effect=_fake_cut),
            mock.patch.object(webapp, "detect_audio_energy_spikes_with_timeline",
                              return_value=([], [{"t": 0.0, "db": -20.0}])),
        )
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])

        status, data, _ = self.request("POST", "/api/jobs", {"type": "demo"})
        self.assertEqual(status, 201)
        job = self.wait_job(data["id"])
        self.assertEqual(job["status"], "done", job)
        self.assertTrue(job["is_demo"])
        self.assertEqual(job["source"], "chat")
        self.assertEqual(job["platform"]["platform"], "demo")
        self.assertTrue(job["clips"])

    def test_download_failure_is_friendly_and_leaks_nothing(self):
        def download(url, work_dir, max_height):
            raise RuntimeError(
                "yt-dlp failed: ERROR: Private video. Sign in if you've been "
                "granted access. https://www.youtube.com/watch?v=x&token=SECRET123")

        patchers = self.patched_pipeline(download)
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])

        status, data, _ = self.request("POST", "/api/jobs", {
            "type": "url", "url": "https://www.youtube.com/watch?v=x&token=SECRET123"})
        job = self.wait_job(data["id"])
        self.assertEqual(job["status"], "error")
        self.assertIn("private", job["error"].lower())
        self.assertNotIn("SECRET123", json.dumps(job))


def _audio_window():
    return SpikeWindow(
        id="audio-001-30s", peak_time=30.0, clip_start=20.0, clip_end=40.0,
        peak_rate_per_sec=-10.0, baseline_rate_per_sec=-30.0, multiplier=10.0,
        message_count=0, sample_messages=["Audio peak"], source="audio")


class TestRetentionHonesty(WebAppTestCase):
    """Retention bar / strict mode must behave the way the UI describes."""

    def _run_audio_job(self, settings):
        def download(url, work_dir, max_height):
            work_dir.mkdir(parents=True, exist_ok=True)
            video = work_dir / "vid.mp4"
            video.write_bytes(b"fake")
            return video, None, None  # no chat replay, no platform captions

        patchers = self.patched_pipeline(
            download, audio_result=([_audio_window()],
                                    [{"t": 30.0, "db": -10.0}]))
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])
        status, data, _ = self.request("POST", "/api/jobs", {
            "type": "url", "url": "https://vimeo.com/123456789",
            "settings": settings})
        self.assertEqual(status, 201)
        return self.wait_job(data["id"])

    def test_no_transcript_clips_are_labelled_unverified_not_passed(self):
        # Subtitles off => no transcript => the bar cannot reject anything.
        job = self._run_audio_job({"captions": "off", "retention_threshold": 100})
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(len(job["clips"]), 1)  # cut despite threshold 100
        self.assertTrue(job["retention_unverified"])
        self.assertEqual(job["retention_outcome"], "unverified")
        self.assertTrue(job["clips"][0]["retention_unverified"])
        self.assertIsNone(job["clips"][0]["retention_passed"])
        self.assertIn("unverified", job["message"])
        self.assertNotIn("passed the retention bar", job["message"])
        self.assertIn("not verified", job["quality_note"])

    def test_strict_mode_honoured_in_audio_fallback(self):
        job = self._run_audio_job({"require_both_signals": True})
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["source"], "audio")
        self.assertEqual(job["clips"], [])
        self.assertEqual(job["spikes"], [])
        self.assertEqual(job["retention_outcome"], "strict_no_chat")
        self.assertIn("volume must match chat", job["quality_note"])
        self.assertIn("Turn strict mode off", job["quality_note"])
        # The excluded peak is still visible on the timeline.
        self.assertEqual(job["timeline"], [{"t": 30.0, "count": 10.0}])

    def test_no_spikes_is_not_labelled_retention_rejection(self):
        def download(url, work_dir, max_height):
            work_dir.mkdir(parents=True, exist_ok=True)
            video = work_dir / "vid.mp4"
            video.write_bytes(b"fake")
            chat = work_dir / "vid.chat.json"
            chat.write_text(json.dumps(
                [{"time": float(t * 6), "user": "v", "message": "hi"}
                 for t in range(10)]))
            return video, chat, None

        patchers = self.patched_pipeline(download, audio_result=([], []))
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])
        status, data, _ = self.request("POST", "/api/jobs", {
            "type": "url", "url": "https://www.youtube.com/watch?v=quiet",
            "settings": {"captions": "off"}})
        job = self.wait_job(data["id"])
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["clips"], [])
        self.assertEqual(job["rejected_candidates"], [])
        self.assertEqual(job["retention_outcome"], "no_candidates")
        # No misleading "no moment passed the bar" / unverified note.
        self.assertIsNone(job["quality_note"])
        self.assertIn("no chat spikes", job["message"])

    def test_outcome_and_selection_status_distinguish_overflow(self):
        overflow = {"retention_passed": True}
        below = {"retention_passed": False}
        self.assertEqual(webapp._selection_status(overflow), "passed_overflow")
        self.assertEqual(webapp._selection_status(below), "below_bar")
        self.assertEqual(
            webapp._retention_outcome(5, [overflow], unverified=False),
            "selected_with_overflow")
        self.assertEqual(
            webapp._retention_outcome(0, [overflow], unverified=False),
            "passed_overflow")
        self.assertEqual(
            webapp._retention_outcome(0, [below], unverified=False),
            "all_rejected")
        self.assertEqual(
            webapp._retention_outcome(0, [], unverified=True), "no_candidates")
        self.assertEqual(
            webapp._retention_outcome(2, [], unverified=True), "unverified")

    def test_frontend_contract_static(self):
        root = Path(__file__).resolve().parent.parent / "frontend"
        html = (root / "index.html").read_text(encoding="utf-8")
        js = (root / "app.js").read_text(encoding="utf-8")
        css = (root / "styles.css").read_text(encoding="utf-8")
        # Hint and behaviour agree: bar only applies with a transcript.
        self.assertNotIn("rejected, however loud they are. Lower it only", html)
        self.assertIn("transcript",
                      html.split('id="set-retention-threshold"')[1][:600])
        self.assertIn("no chat replay", html)  # strict-mode consequence
        # JS reads the unverified flag/outcome and never injects user data
        # as HTML.
        self.assertIn("retention_unverified", js)
        self.assertIn("retention_outcome", js)
        self.assertIn("strict_no_chat", js)
        self.assertNotIn("innerHTML", js)
        # Mobile badges wrap/stack instead of overflowing the card.
        self.assertIn("flex-wrap: wrap", css.split(".clip-badges {")[1][:300])
        small = css.split("@media (max-width: 480px)")[1]
        self.assertIn(".clip-badges", small)
        self.assertIn("flex-direction: column", small)


class TestBackendFixPassContract(WebAppTestCase):
    def test_karaoke_highlight_settings_defaults_and_fallback(self):
        settings = webapp.validate_settings({})
        self.assertTrue(settings["caption_highlight"])
        self.assertEqual(settings["caption_highlight_color"], "#FFD700")
        self.assertEqual(settings["caption_highlight_colour"], "#FFD700")
        custom = webapp.validate_settings(
            {"caption_highlight": False, "caption_highlight_color": "#112233"})
        self.assertFalse(custom["caption_highlight"])
        self.assertEqual(custom["caption_highlight_color"], "#112233")
        preset = webapp.validate_settings({"caption_highlight_colour": "cyan"})
        self.assertEqual(preset["caption_highlight_color"], "#00E5FF")
        # Invalid colour falls back to yellow, never fails the job.
        bad = webapp.validate_settings({"caption_highlight_color": "bogus"})
        self.assertEqual(bad["caption_highlight_color"], "#FFD700")
        with self.assertRaises(webapp.ValidationError):
            webapp.validate_settings({"caption_highlight": "yes"})

    def test_transcribe_whole_pool_not_first_twenty(self):
        windows = [SpikeWindow(
            id=f"audio-{i:03d}-{i * 100}s", peak_time=float(i * 100),
            clip_start=float(i * 100 - 10), clip_end=float(i * 100 + 10),
            peak_rate_per_sec=-10.0, baseline_rate_per_sec=-30.0,
            multiplier=5.0, message_count=0, sample_messages=[],
            source="audio") for i in range(1, 41)]  # 40-candidate pool
        captured = {}

        def fake_transcribe(video_path, spans):
            captured["spans"] = spans
            return []
        job = {"settings": webapp.validate_settings({}), "is_demo": False,
               "_caption_path": None, "id": "testjob"}
        with mock.patch.object(webapp, "transcribe_windows",
                               side_effect=fake_transcribe), \
                mock.patch.object(webapp, "_update_job", lambda *a, **k: None):
            cues, status, _note, coverage = webapp._resolve_captions(
                job, Path("vid.mp4"), windows)
        # All 40 candidates transcribed (was: first 20), coverage exact.
        self.assertEqual(len(captured["spans"]), 40)
        self.assertEqual(coverage, captured["spans"])
        self.assertEqual(cues, [])
        self.assertEqual(status, "whisper")  # heard silence = evidence

    def test_unverified_reason_and_strict_fields_in_payload(self):
        # Reuse the audio-fallback shape: no chat, no captions.
        def download(url, work_dir, max_height):
            work_dir.mkdir(parents=True, exist_ok=True)
            video = work_dir / "vid.mp4"
            video.write_bytes(b"fake")
            return video, None, None
        patchers = self.patched_pipeline(
            download, audio_result=([_audio_window()],
                                    [{"t": 30.0, "db": -10.0}]))
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])
        status, data, _ = self.request("POST", "/api/jobs", {
            "type": "url", "url": "https://vimeo.com/123456789",
            "settings": {"captions": "off",
                         "caption_highlight_color": "#112233"}})
        self.assertEqual(status, 201)
        job = self.wait_job(data["id"])
        self.assertTrue(job["retention_unverified"])
        self.assertIn("retention bar did not reject",
                      job["retention_unverified_reason"])
        self.assertFalse(job["strict_volume_match"])
        self.assertIsNone(job["strict_volume_match_note"])
        clip = job["clips"][0]
        self.assertTrue(clip["retention_unverified"])
        self.assertIn("retention bar did not reject",
                      clip["retention_unverified_reason"])
        # Topic/context keys always present (None until retention fills).
        self.assertIn("topic_label", clip)
        self.assertIn("context_reason", clip)
        self.assertIn("topic_label", job["spikes"][0])
        # Karaoke config threaded settings -> clipper -> queue -> payload.
        self.assertTrue(clip["caption_highlight"])
        self.assertEqual(clip["caption_highlight_color"], "#112233")
        self.assertEqual(job["settings"]["caption_highlight_color"], "#112233")

    def test_strict_audio_fallback_payload_fields(self):
        def download(url, work_dir, max_height):
            work_dir.mkdir(parents=True, exist_ok=True)
            video = work_dir / "vid.mp4"
            video.write_bytes(b"fake")
            return video, None, None
        patchers = self.patched_pipeline(
            download, audio_result=([_audio_window()],
                                    [{"t": 30.0, "db": -10.0}]))
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])
        status, data, _ = self.request("POST", "/api/jobs", {
            "type": "url", "url": "https://vimeo.com/123456789",
            "settings": {"require_both_signals": True}})
        job = self.wait_job(data["id"])
        self.assertEqual(job["clips"], [])
        self.assertTrue(job["strict_volume_match"])
        self.assertIn("volume must match chat",
                      job["strict_volume_match_note"])
        self.assertFalse(job["retention_unverified"])
        self.assertIsNone(job["retention_unverified_reason"])


class TestAudioLabellingUnit(unittest.TestCase):
    def test_detect_audio_energy_spikes_source_audio(self):
        lines = []
        for t in range(0, 60):
            db = -10.0 if t == 30 else -30.0
            lines.append(f"pts_time:{t}.0")
            lines.append(f"lavfi.astats.Overall.RMS_level={db}")
        fake = subprocess.CompletedProcess([], 0, stdout="\n".join(lines), stderr="")
        with mock.patch.object(fetch_stream.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                mock.patch.object(fetch_stream.subprocess, "run", return_value=fake):
            windows = fetch_stream.detect_audio_energy_spikes(
                Path("whatever.mp4"), video_duration=60.0)
        self.assertTrue(windows)
        self.assertTrue(all(w.source == "audio" for w in windows))
        self.assertEqual(windows[0].to_dict()["source"], "audio")

    def test_audio_timeline_variant(self):
        lines = []
        for t in range(0, 60):
            db = -10.0 if t == 30 else -30.0
            lines.append(f"pts_time:{t}.0")
            lines.append(f"lavfi.astats.Overall.RMS_level={db}")
        fake = subprocess.CompletedProcess([], 0, stdout="\n".join(lines), stderr="")
        with mock.patch.object(fetch_stream.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                mock.patch.object(fetch_stream.subprocess, "run", return_value=fake):
            windows, timeline = fetch_stream.detect_audio_energy_spikes_with_timeline(
                Path("whatever.mp4"), video_duration=60.0)
            series = fetch_stream.audio_rms_timeline(Path("whatever.mp4"))
        self.assertTrue(windows)
        self.assertEqual(timeline, series)
        self.assertIn({"t": 30.0, "db": -10.0}, timeline)
        self.assertTrue(all(set(p) == {"t", "db"} for p in timeline))

    def test_tier_sorting(self):
        def win(id_, source, mult, **extra):
            w = SpikeWindow(id=id_, peak_time=1.0, clip_start=0.0, clip_end=2.0,
                            peak_rate_per_sec=1.0, baseline_rate_per_sec=1.0,
                            multiplier=mult, message_count=0, sample_messages=[],
                            source=source)
            for k, v in extra.items():
                setattr(w, k, v)
            return w
        windows = [
            win("vol", "audio", 99.0),
            win("chat-weak", "chat", 3.0),
            win("both", "chat", 4.0, tier=1, signals=["chat", "volume"],
                combined_score=50.0),
            win("chat-strong", "chat", 9.0),
        ]
        ordered = [w.id for w in webapp._sort_windows(windows)]
        self.assertEqual(ordered, ["both", "chat-strong", "chat-weak", "vol"])
        both = webapp._spike_dict(windows[2])
        self.assertEqual((both["tier"], both["priority_label"], both["combined_score"]),
                         (1, "Chat + volume", 50.0))

    def test_spike_window_defaults_to_chat(self):
        window = SpikeWindow(
            id="clip-001-1s", peak_time=1.0, clip_start=0.0, clip_end=2.0,
            peak_rate_per_sec=5.0, baseline_rate_per_sec=1.0, multiplier=5.0,
            message_count=10, sample_messages=["gg"])
        self.assertEqual(window.source, "chat")


if __name__ == "__main__":
    unittest.main()
