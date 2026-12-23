"""Tests for src/captions.py — no network, no faster-whisper, no model downloads."""

import sys
import tempfile
import types
import re
import unittest
import warnings
from pathlib import Path
from unittest import mock

from src.captions import (
    DEFAULT_HIGHLIGHT_COLOUR,
    CaptionsUnavailable,
    Cue,
    build_ass,
    cues_missing_word_timings,
    ensure_word_timings,
    highlight_colour_to_ass,
    normalise_highlight_colour,
    escape_ass_text,
    parse_srt,
    parse_vtt,
    slice_cues,
    transcribe_audio,
    write_srt,
    write_vtt,
)

SRT_SAMPLE = """1
00:00:01,000 --> 00:00:03,500
Hello <i>world</i>, this is
a multi-line cue.

2
00:01:02,250 --> 00:01:05,000
Second cue!

not-a-cue block without timestamps

3
00:02:00.000 --> 00:02:02.500
Dot separator also works.
"""

VTT_SAMPLE = """WEBVTT - demo

NOTE this block is a comment
spanning two lines

STYLE
::cue { color: lime }

cue-identifier-1
00:01.000 --> 00:03.500 align:start position:0%
<v Streamer>Hello &amp; welcome</v>
to the stream

01:02.250 --> 01:05.000
Second &lt;cue&gt; here

00:10.000 --> 00:12.000
word<00:10.500> by<00:11.000> word
"""


class ParseSrtTests(unittest.TestCase):
    def test_parses_timestamps_multiline_and_strips_tags(self):
        cues = parse_srt(SRT_SAMPLE)
        self.assertEqual(len(cues), 3)
        self.assertEqual(cues[0].start, 1.0)
        self.assertEqual(cues[0].end, 3.5)
        self.assertEqual(cues[0].text, "Hello world, this is\na multi-line cue.")
        self.assertEqual(cues[1].start, 62.25)
        self.assertEqual(cues[2].start, 120.0)  # dot separator tolerated

    def test_empty_and_garbage(self):
        self.assertEqual(parse_srt(""), [])
        self.assertEqual(parse_srt("hello\nworld"), [])


class ParseVttTests(unittest.TestCase):
    def test_parses_header_notes_settings_tags_and_entities(self):
        cues = parse_vtt(VTT_SAMPLE)
        self.assertEqual(len(cues), 3)
        self.assertEqual(cues[0].start, 1.0)
        self.assertEqual(cues[0].end, 3.5)
        self.assertEqual(cues[0].text, "Hello & welcome\nto the stream")
        # Cues come back sorted by start: 1s, 10s (word timings), 62s.
        self.assertEqual(cues[2].text, "Second <cue> here")

    def test_inline_timestamps_become_word_timings(self):
        cues = parse_vtt(VTT_SAMPLE)
        words = cues[1].words
        self.assertEqual([w[2] for w in words], ["word", "by", "word"])
        self.assertAlmostEqual(words[0][0], 10.0)
        self.assertAlmostEqual(words[1][0], 10.5)
        self.assertAlmostEqual(words[2][1], 12.0)


class SliceCuesTests(unittest.TestCase):
    def setUp(self):
        self.cues = [
            Cue(0.0, 5.0, "before"),
            Cue(8.0, 12.0, "straddles start",
                words=[(8.0, 9.0, "straddles"), (10.0, 11.0, "start")]),
            Cue(15.0, 18.0, "inside"),
            Cue(28.0, 35.0, "straddles end"),
            Cue(40.0, 45.0, "after"),
        ]

    def test_retimes_clamps_and_drops_outside(self):
        sliced = slice_cues(self.cues, clip_start=10.0, clip_end=30.0)
        self.assertEqual([c.text for c in sliced],
                         ["straddles start", "inside", "straddles end"])
        self.assertEqual((sliced[0].start, sliced[0].end), (0.0, 2.0))   # clamped
        self.assertEqual((sliced[1].start, sliced[1].end), (5.0, 8.0))   # re-timed
        self.assertEqual((sliced[2].start, sliced[2].end), (18.0, 20.0))  # clamped

    def test_words_retimed_clamped_and_dropped(self):
        sliced = slice_cues(self.cues, clip_start=10.0, clip_end=30.0)
        # "straddles" (8-9s) fell outside; "start" (10-11s) -> (0-1s).
        self.assertEqual(sliced[0].words, [(0.0, 1.0, "start")])

    def test_invalid_window_raises(self):
        with self.assertRaises(ValueError):
            slice_cues(self.cues, clip_start=10.0, clip_end=10.0)


class RoundTripTests(unittest.TestCase):
    def setUp(self):
        self.cues = [
            Cue(1.0, 3.5, "Hello world"),
            # No <...> here: SRT parsing strips tags by design, so angle
            # brackets cannot round-trip through SRT (VTT escapes them).
            Cue(62.25, 65.0, "Multi\nline & more"),
        ]

    def test_srt_round_trip(self):
        parsed = parse_srt(write_srt(self.cues))
        self.assertEqual([(c.start, c.end, c.text) for c in parsed],
                         [(c.start, c.end, c.text) for c in self.cues])

    def test_vtt_round_trip(self):
        text = write_vtt(self.cues)
        self.assertTrue(text.startswith("WEBVTT"))
        parsed = parse_vtt(text)
        self.assertEqual([(c.start, c.end, c.text) for c in parsed],
                         [(c.start, c.end, c.text) for c in self.cues])
        # VTT escapes angle brackets, so they survive the round trip.
        angled = parse_vtt(write_vtt([Cue(0.0, 1.0, "a < b & c > d")]))
        self.assertEqual(angled[0].text, "a < b & c > d")


class BuildAssTests(unittest.TestCase):
    def test_karaoke_tags_from_word_timings(self):
        cue = Cue(1.0, 3.0, "hello brave world",
                  words=[(1.0, 1.5, "hello"), (1.6, 2.2, "brave"),
                         (2.3, 3.0, "world")])
        ass = build_ass([cue], style="bold")
        self.assertIn("PlayResX: 1080", ass)
        self.assertIn("PlayResY: 1920", ass)
        self.assertIn("Style: Caption,", ass)
        # \k spans run word-start -> next word-start (60cs, 70cs), last -> cue end (70cs)
        self.assertIn("{\\k60}hello {\\k70}brave {\\k70}world", ass)
        self.assertIn("Dialogue: 0,0:00:01.00,0:00:03.00,Caption,", ass)

    def test_leading_silence_becomes_empty_karaoke_span(self):
        cue = Cue(0.0, 2.0, "late word", words=[(0.5, 1.0, "late"),
                                                (1.0, 2.0, "word")])
        self.assertIn("{\\k50}{\\k50}late", build_ass([cue]))

    def test_untimed_cue_gets_estimated_karaoke_highlight_off_plain(self):
        # No word timings: estimated timings keep the single-line
        # karaoke look instead of a multi-line plain phrase.
        plain = Cue(0.0, 2.0, "no word timings")
        ass = build_ass([plain])
        self.assertIn("\\k", ass)
        self.assertIn("Dialogue: 0,0:00:00.00,0:00:02.00,Caption,", ass)
        ass_plain = build_ass([plain], highlight_words=False)
        self.assertNotIn("\\k", ass_plain)
        self.assertIn("CaptionPhrase", ass_plain)

        with_words = Cue(0.0, 2.0, "has words", words=[(0.0, 2.0, "has")])
        ass_off = build_ass([with_words], highlight_words=False)
        self.assertNotIn("\\k", ass_off)

    def test_styles_differ_and_bad_style_raises(self):
        cue = Cue(0.0, 2.0, "hi")
        bold = build_ass([cue], style="bold")
        minimal = build_ass([cue], style="minimal")
        self.assertNotEqual(bold, minimal)
        # Bold is larger (76px @1080, sized up in v2) than minimal (52px),
        # both bottom-center (align 2).
        self.assertIn("Arial,76,", bold)
        self.assertIn("Arial,52,", minimal)
        with self.assertRaises(ValueError):
            build_ass([cue], style="fancy")

    def test_escaping(self):
        self.assertEqual(escape_ass_text("a{b}c\\d\ne"), "a\\{b\\}c\\\\d\\Ne")
        cue = Cue(0.0, 2.0, "GG {no way} \\o/")
        ass = build_ass([cue], highlight_words=False)
        self.assertIn("GG \\{no way\\} \\\\o/", ass)

    def test_empty_cues_still_valid_document(self):
        ass = build_ass([])
        self.assertIn("[Events]", ass)
        self.assertNotIn("Dialogue:", ass)

    @staticmethod
    def _style_fields(ass, name):
        line = next(ln for ln in ass.splitlines()
                    if ln.startswith(f"Style: {name},"))
        return line.split(",")

    @staticmethod
    def _dialogues(ass):
        return [ln for ln in ass.splitlines() if ln.startswith("Dialogue:")]

    def test_caption_style_size_and_safe_zone_margins(self):
        # v2 retention sizing: larger type, side margins inside the safe zone
        # (clear of Instagram's action rail), bottom margin above its UI.
        for style, min_size, min_margin_v in (("bold", 72, 340),
                                              ("minimal", 50, 320)):
            fields = self._style_fields(
                build_ass([Cue(0.0, 2.0, "hi")], style=style), "Caption")
            self.assertGreaterEqual(int(fields[2]), min_size)       # fontsize
            self.assertEqual(fields[18], "2")                       # bottom-center
            self.assertGreaterEqual(int(fields[19]), 72)            # MarginL
            self.assertGreaterEqual(int(fields[20]), 72)            # MarginR
            self.assertGreaterEqual(int(fields[21]), min_margin_v)  # MarginV

    def test_long_word_timed_cue_splits_into_short_phrases(self):
        words = [(i * 0.5, i * 0.5 + 0.5, f"w{i}") for i in range(12)]
        cue = Cue(0.0, 6.0, " ".join(w[2] for w in words), words=words)
        dialogues = self._dialogues(build_ass([cue]))
        self.assertEqual(len(dialogues), 3)  # 5 + 5 + 2 words, never a wall
        for line in dialogues:
            text = line.rsplit(",,", 1)[-1]
            plain = text.replace("{\\k50}", " ").split()
            self.assertLessEqual(len(plain), 5)
            self.assertIn("\\k", text)  # karaoke kept in every phrase
        # Phrase timing follows the words: 0-2.5, 2.5-5, 5-6.
        self.assertIn("Dialogue: 0,0:00:00.00,0:00:02.50,Caption,", dialogues[0])
        self.assertIn("Dialogue: 0,0:00:02.50,0:00:05.00,Caption,", dialogues[1])
        self.assertIn("Dialogue: 0,0:00:05.00,0:00:06.00,Caption,", dialogues[2])
        self.assertIn("{\\k50}w10 {\\k50}w11", dialogues[2])

    def test_long_cue_without_word_timings_splits_single_line(self):
        # Regression: untimed long cues used to render as one
        # multi-line plain phrase. Now they chunk like timed cues.
        cue = Cue(0.0, 4.0, "one two three four five six seven eight")
        dialogues = self._dialogues(build_ass([cue]))
        self.assertGreater(len(dialogues), 1)
        for line in dialogues:
            self.assertIn("\\k", line)  # estimated karaoke timings
            text = line.rsplit(",,", 1)[-1]
            plain = re.sub(r"\{[^}]*\}", "", text)
            self.assertLessEqual(len(plain.strip()), 24)

    def test_phrases_fit_single_line_char_budget(self):
        # Long words chunk earlier than the 5-word cap so no phrase
        # wraps to a second line at caption size.
        cue = Cue(0.0, 3.0, "His C6 shouldn't be single target.")
        dialogues = self._dialogues(build_ass([cue]))
        self.assertGreater(len(dialogues), 1)
        ass = build_ass([cue])
        self.assertIn("WrapStyle: 2", ass)  # libass never wraps

    def test_long_cue_splits_as_plain_phrases_when_highlight_off(self):
        words = [(float(i), float(i) + 1.0, f"w{i}") for i in range(7)]
        cue = Cue(0.0, 7.0, " ".join(w[2] for w in words), words=words)
        ass = build_ass([cue], highlight_words=False)
        self.assertNotIn("\\k", ass)
        self.assertEqual(len(self._dialogues(ass)), 2)  # 5 + 2

    def test_overlapping_duplicate_cues_render_once(self):
        # YouTube rolling auto-captions: same line, overlapping cues.
        cues = [
            Cue(0.0, 2.0, "hello world"),
            Cue(1.0, 3.0, "hello  world"),      # duplicate, overlaps
            Cue(5.0, 6.0, "hello world"),       # repeat later: kept
            Cue(0.5, 1.5, "other speaker"),     # different text: kept
        ]
        ass = build_ass(cues)
        dialogues = self._dialogues(ass)
        self.assertEqual(len(dialogues), 3)
        # Rendered once, extended to cover the duplicate's span.
        self.assertIn("Dialogue: 0,0:00:00.00,0:00:03.00,Caption,",
                      dialogues[0])
        # Merged + later repeat (karaoke tags sit between the words).
        self.assertEqual(ass.count("}hello"), 2)
        # Input cues are not mutated by the merge.
        self.assertEqual((cues[0].start, cues[0].end), (0.0, 2.0))


class TranscribeTests(unittest.TestCase):
    def _temp_audio(self):
        # A real 16 kHz mono WAV: transcribe_audio extracts samples via
        # FFmpeg and hands faster-whisper an array (no PyAV decode path).
        import struct
        import wave

        handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        with wave.open(handle.name, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(struct.pack("<" + "h" * 16000,
                                        *([1000] * 16000)))
        return handle.name

    def test_missing_faster_whisper_raises_captions_unavailable(self):
        # Simulate the package being absent, whatever the host has installed.
        with mock.patch.dict(sys.modules, {"faster_whisper": None}):
            with self.assertRaises(CaptionsUnavailable) as ctx:
                transcribe_audio(self._temp_audio())
        message = str(ctx.exception)
        self.assertIn("pip install faster-whisper", message)
        self.assertIn("75 MB", message)

    def test_missing_file_raises_before_dependency_check(self):
        with self.assertRaises(FileNotFoundError):
            transcribe_audio("/nonexistent/definitely-not-here.mp4")

    def test_fake_whisper_module_produces_cues_with_words(self):
        word = types.SimpleNamespace(start=1.0, end=1.4, word=" hello")
        word2 = types.SimpleNamespace(start=1.5, end=2.0, word=" world")
        segment = types.SimpleNamespace(
            start=1.0, end=2.0, text=" hello world ", words=[word, word2])
        empty = types.SimpleNamespace(start=3.0, end=3.5, text="  ", words=[])

        class FakeModel:
            def __init__(self, model_size, device=None, compute_type=None):
                self.model_size = model_size

            def transcribe(self, samples, language=None, word_timestamps=False,
                           vad_filter=False):
                assert word_timestamps and vad_filter
                assert len(samples) == 16000  # 1s of 16 kHz samples
                return iter([segment, empty]), types.SimpleNamespace(language="en")

        fake = types.ModuleType("faster_whisper")
        fake.WhisperModel = FakeModel
        with mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            cues = transcribe_audio(self._temp_audio(), model_size="tiny")
        self.assertEqual(len(cues), 1)  # empty segment skipped
        self.assertEqual(cues[0].text, "hello world")
        self.assertEqual(cues[0].words,
                         [(1.0, 1.4, "hello"), (1.5, 2.0, "world")])



class KaraokeHighlightColourTests(unittest.TestCase):
    """Built-in word-by-word karaoke: yellow by default, configurable."""

    CUE = Cue(1.0, 3.0, "hello brave world",
              words=[(1.0, 1.5, "hello"), (1.6, 2.2, "brave"),
                     (2.3, 3.0, "world")])

    def _caption_primary(self, ass):
        for line in ass.splitlines():
            if line.startswith("Style: Caption,"):
                return line.split(",")[3]  # PrimaryColour
        self.fail("Caption style missing")

    def test_default_is_yellow_karaoke(self):
        self.assertEqual(DEFAULT_HIGHLIGHT_COLOUR, "#FFD700")
        ass = build_ass([self.CUE])  # no settings supplied
        # Amber-yellow #FFD700 in ASS &HAABBGGRR order.
        self.assertEqual(self._caption_primary(ass), "&H0000D7FF")
        self.assertIn("{\\k60}hello {\\k70}brave {\\k70}world", ass)

    def test_custom_hex_colour_converted_to_ass_bgr(self):
        # #112233 -> blue=33 green=22 red=11 -> &H00332211
        ass = build_ass([self.CUE], highlight_color="#112233")
        self.assertEqual(self._caption_primary(ass), "&H00332211")
        self.assertEqual(highlight_colour_to_ass("#00FF00"), "&H0000FF00")
        self.assertEqual(normalise_highlight_colour("00ff00"), "#00FF00")

    def test_named_preset_colour(self):
        ass = build_ass([self.CUE], highlight_color="cyan")
        self.assertEqual(self._caption_primary(ass),
                         highlight_colour_to_ass("#00E5FF"))
        self.assertEqual(normalise_highlight_colour(" Yellow "), "#FFD700")

    def test_invalid_colour_falls_back_to_yellow(self):
        for bad in ("not-a-colour", "#12345", "#GGGGGG", "", None, 42):
            self.assertEqual(normalise_highlight_colour(bad), "#FFD700")
        ass = build_ass([self.CUE], highlight_color="bogus")
        self.assertEqual(self._caption_primary(ass), "&H0000D7FF")
        self.assertIn("\\k", ass)  # karaoke still on

    def test_highlight_off_produces_no_karaoke_tags(self):
        ass = build_ass([self.CUE], highlight_words=False,
                        highlight_color="#00FF00")
        self.assertNotIn("\\k", ass)
        self.assertIn("CaptionPhrase", ass)


class ClipperKaraokeThreadingTests(unittest.TestCase):
    """clipper.build_review_queue threads highlight config to build_ass
    and passes retention/topic fields through to the queue unchanged."""

    def _run_queue(self, tmp, **kwargs):
        import json
        from src import clipper
        from src.detect_spikes import SpikeWindow
        window = SpikeWindow(
            id="audio-001-10s", peak_time=10.0, clip_start=5.0,
            clip_end=15.0, peak_rate_per_sec=-10.0,
            baseline_rate_per_sec=-30.0, multiplier=5.0, message_count=0,
            sample_messages=["Audio peak"], source="audio")
        cues = [Cue(6.0, 8.0, "hello brave world",
                    words=[(6.0, 6.6, "hello"), (6.6, 7.3, "brave"),
                           (7.3, 8.0, "world")])]
        out = Path(tmp) / "clips"
        with mock.patch.object(
                clipper, "cut_vertical_reel",
                side_effect=lambda video_path, output_path, start, end,
                **kw: Path(output_path).write_bytes(b"x") or Path(output_path)):
            queue_path = clipper.build_review_queue(
                video_path=Path(tmp) / "vid.mp4", windows=[window],
                output_dir=out, caption_cues=cues, captions_status="whisper",
                retention_by_id={window.id: {
                    "retention_score": 80.0, "retention_passed": True,
                    "retention_unverified": False,
                    "topic_label": "storytime",
                    "context_reason": "Self-contained anecdote.",
                    "some_future_field": 7}},
                **kwargs)
        queue = json.loads(Path(queue_path).read_text())
        ass = (out / "audio-001-10s.ass").read_text()
        return queue[0], ass

    def test_default_pipeline_yellow_karaoke_and_topic_passthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            item, ass = self._run_queue(tmp)
        self.assertIn("&H0000D7FF", ass)
        self.assertIn("\\k", ass)
        self.assertTrue(item["caption_highlight"])
        self.assertEqual(item["caption_highlight_color"], "#FFD700")
        self.assertEqual(item["topic_label"], "storytime")
        self.assertEqual(item["context_reason"], "Self-contained anecdote.")
        self.assertEqual(item["some_future_field"], 7)

    def test_custom_colour_and_highlight_off_threaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            item, ass = self._run_queue(
                tmp, caption_highlight_color="#112233")
        self.assertIn("&H00332211", ass)
        self.assertEqual(item["caption_highlight_color"], "#112233")
        with tempfile.TemporaryDirectory() as tmp:
            item, ass = self._run_queue(
                tmp, caption_highlight=False,
                caption_highlight_color="bogus")
        self.assertNotIn("\\k", ass)
        self.assertFalse(item["caption_highlight"])
        # Invalid colour fell back to yellow in the queue echo too.
        self.assertEqual(item["caption_highlight_color"], "#FFD700")

    def test_untimed_platform_cues_replaced_by_measured_in_queue(self):
        # Regression: ensure_word_timings replaces untimed cues with
        # measured Whisper cues (different count); the queue must use
        # those, report the source, and never estimate silently.
        import json
        from src import clipper
        from src.detect_spikes import SpikeWindow
        window = SpikeWindow(
            id="audio-002-10s", peak_time=10.0, clip_start=5.0,
            clip_end=15.0, peak_rate_per_sec=-10.0,
            baseline_rate_per_sec=-30.0, multiplier=5.0, message_count=0,
            sample_messages=[], source="audio")
        untimed = [Cue(7.0, 9.0, "hello brave world"),
                   Cue(9.0, 11.0, "second platform line")]
        measured = [Cue(6.0, 8.0, "hello brave world", words=[
            (6.0, 6.6, "hello"), (6.6, 7.3, "brave"),
            (7.3, 8.0, "world")])]
        report = {"word_timings_source": "whisper",
                  "estimated_cue_count": 0, "warning": None}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "clips"
            with mock.patch.object(
                    clipper, "ensure_word_timings",
                    return_value=(measured, report)) as ensure, \
                    mock.patch.object(
                        clipper, "cut_vertical_reel",
                        side_effect=lambda video_path, output_path, start,
                        end, **kw: Path(output_path).write_bytes(b"x")
                        or Path(output_path)):
                queue_path = clipper.build_review_queue(
                    video_path=Path(tmp) / "vid.mp4", windows=[window],
                    output_dir=out, caption_cues=untimed,
                    captions_status="platform")
            ensure.assert_called_once()
            item = json.loads(Path(queue_path).read_text())[0]
            ass = (out / "audio-002-10s.ass").read_text()
        self.assertEqual(item["caption_word_timings_source"], "whisper")
        self.assertIsNone(item["caption_timing_warning"])
        self.assertIn("\\k", ass)
        self.assertNotIn("second platform line", ass)


class EnsureWordTimingsTests(unittest.TestCase):
    """Karaoke sync guard: real Whisper word timings, never silent
    estimation (sample v3 captions drifted out of sync)."""

    def test_timed_cues_pass_through_as_real(self):
        cue = Cue(0.0, 2.0, "hello world",
                  words=[(0.0, 1.0, "hello"), (1.0, 2.0, "world")])
        cues, report = ensure_word_timings([cue], None)
        self.assertEqual(report["word_timings_source"], "real")
        self.assertIsNone(report["warning"])
        self.assertEqual(cues[0].words, cue.words)

    def test_untimed_cues_get_measured_whisper_words(self):
        # Platform cue boundaries are ~2s late vs the audio; measured
        # words must re-anchor the cue to the actual speech.
        platform = Cue(2.46, 6.40, "I have reason to believe")
        measured = [Cue(0.44, 1.50, "I have reason to believe", words=[
            (0.44, 0.74, "I"), (0.74, 0.88, "have"),
            (0.88, 1.10, "reason"), (1.10, 1.26, "to"),
            (1.26, 1.50, "believe")])]
        with mock.patch("src.captions.transcribe_windows",
                        return_value=measured) as transcribe:
            cues, report = ensure_word_timings(
                [platform], "vod.mp4", model_size="base")
        transcribe.assert_called_once()
        self.assertEqual(report["word_timings_source"], "whisper")
        self.assertIsNone(report["warning"])
        self.assertFalse(cues[0].timings_estimated)
        self.assertAlmostEqual(cues[0].start, 0.44)
        self.assertAlmostEqual(cues[0].words[2][0], 0.88)
        # Input cue not mutated.
        self.assertEqual(platform.words, [])

    def test_estimation_is_explicit_warned_fallback(self):
        untimed = Cue(0.0, 2.0, "no timings here")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cues, report = ensure_word_timings([untimed], None)
        self.assertEqual(report["word_timings_source"], "estimated")
        self.assertEqual(report["estimated_cue_count"], 1)
        self.assertIn("ESTIMATED", report["warning"])
        self.assertTrue(cues[0].timings_estimated)
        self.assertTrue(any("ESTIMATED" in str(w.message) for w in caught))

    def test_estimation_refused_when_fallback_disabled(self):
        with self.assertRaises(CaptionsUnavailable):
            ensure_word_timings([Cue(0.0, 2.0, "no timings")], None,
                                allow_estimated_fallback=False)

    def test_build_ass_warns_and_can_refuse_estimated(self):
        untimed = Cue(0.0, 2.0, "no word timings")
        self.assertEqual(cues_missing_word_timings([untimed]), [untimed])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build_ass([untimed])
        self.assertTrue(any("ESTIMATED" in str(w.message) for w in caught))
        with self.assertRaises(ValueError):
            build_ass([untimed], allow_estimated_timings=False)

    def test_caption_clears_after_pause(self):
        cue = Cue(0.0, 10.0, "hello world again", words=[
            (0.0, 0.5, "hello"), (0.5, 1.0, "world"),
            (9.0, 9.5, "again")])
        dialogues = [ln for ln in build_ass([cue]).splitlines()
                     if ln.startswith("Dialogue:")]
        # First phrase must not hang on screen through the 8s pause.
        self.assertIn("0:00:00.00,0:00:01.60", dialogues[0])


if __name__ == "__main__":
    unittest.main()
