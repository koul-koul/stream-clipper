"""Speech captions for stream clips: parse, slice, style and (optionally) transcribe.

Tanishq asked for subtitles of whatever the person is speaking in the stream.
This module is the caption half of that; ``src/motion.py`` is the motion-graphics
half. Everything here is standard-library only at import time. The one optional
dependency, ``faster-whisper``, is imported lazily inside :func:`transcribe_audio`
and is never required to parse, slice or render captions you already have
(e.g. an SRT/VTT downloaded alongside a VOD).

Typical coordinator flow for one spike window::

    cues = transcribe_audio(source_video)                 # whole VOD, once
    clip_cues = slice_cues(cues, window.clip_start, window.clip_end)
    ass_text = build_ass(clip_cues, style="bold")         # 1080x1920 by default
    Path("clip.ass").write_text(ass_text, encoding="utf-8")
    # then burn with FFmpeg's libass-backed filter, after any crop/zoom:
    #   -vf "...,subtitles=clip.ass"
    # To burn captions + motion graphics together, either merge the two ASS
    # documents with motion.merge_ass(captions_ass, motion_ass) and burn once,
    # or chain two filters: subtitles=captions.ass,subtitles=motion.ass

Accuracy / language limits (read before promising anything):
    * Transcription quality depends entirely on the Whisper model size and the
      audio. ``tiny`` (~75 MB download, approximate) is fast but the least
      accurate; ``base`` (~145 MB), ``small`` (~465 MB), ``medium`` (~1.5 GB)
      and ``large-v3`` (~3 GB) trade size/speed for accuracy. Sizes are
      approximate and vary by quantization.
    * English is Whisper's strongest language. Other languages work but with
      more errors, and code-switching (e.g. Hinglish), streamer slang, proper
      names, shouting, overlapping game audio/music and crosstalk all degrade
      results. Captions are a draft to review, not a verbatim transcript.
    * Word timestamps are approximate (typically within ~100-200 ms), which is
      plenty for karaoke highlighting but not frame-exact.
    * Silence or non-speech audio (like the sine-tone demo) should yield few or
      no cues; voice-activity filtering is enabled to reduce hallucinated text
      over music/noise, but it can also clip very quiet speech.
"""

from __future__ import annotations

import html
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

__all__ = [
    "CaptionsUnavailable",
    "Cue",
    "WordTiming",
    "parse_srt",
    "parse_vtt",
    "slice_cues",
    "write_srt",
    "write_vtt",
    "build_ass",
    "escape_ass_text",
    "highlight_colour_to_ass",
    "normalise_highlight_colour",
    "DEFAULT_HIGHLIGHT_COLOUR",
    "HIGHLIGHT_COLOUR_PRESETS",
    "transcribe_audio",
    "transcribe_windows",
    "ensure_word_timings",
    "cues_missing_word_timings",
    "ESTIMATED_TIMINGS_WARNING",
]

# (start_seconds, end_seconds, word)
WordTiming = Tuple[float, float, str]

DEFAULT_FONT = "Arial"  # common sans; fontconfig maps it to Liberation Sans on Linux


class CaptionsUnavailable(RuntimeError):
    """Raised when transcription cannot run (missing faster-whisper, model
    download failure, unreadable audio, ...). The message says how to fix it."""


@dataclass
class Cue:
    """One caption cue. Times are seconds (floats).

    ``words`` optionally carries per-word timings ``(start, end, word)`` in the
    same time base as ``start``/``end``; when present, :func:`build_ass` uses
    them for word-by-word karaoke highlighting.
    """

    start: float
    end: float
    text: str
    words: List[WordTiming] = field(default_factory=list)
    # True only when ``words`` were estimated proportionally (last-resort
    # fallback in ensure_word_timings) rather than measured from audio.
    # Estimated karaoke drifts out of sync; callers must surface this.
    timings_estimated: bool = False

    def __post_init__(self) -> None:
        self.start = max(0.0, float(self.start))
        self.end = max(self.start, float(self.end))
        self.text = str(self.text)
        self.words = [
            (max(0.0, float(s)), max(float(s), float(e)), str(w))
            for (s, e, w) in (self.words or [])
        ]


# --------------------------------------------------------------------------
# Timestamp helpers
# --------------------------------------------------------------------------

_TS_RE = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"
)


def _parse_timestamp(value: str) -> Optional[float]:
    m = _TS_RE.fullmatch(value.strip())
    if not m:
        return None
    hours = int(m.group(1) or 0)
    minutes = int(m.group(2))
    seconds = int(m.group(3))
    millis = int(m.group(4).ljust(3, "0"))
    return hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def _format_timestamp(seconds: float, sep: str) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


_TAG_RE = re.compile(r"<[^>]+>")
_ASS_OVERRIDE_RE = re.compile(r"\{\\[^}]*\}")


def _strip_markup(text: str) -> str:
    text = _ASS_OVERRIDE_RE.sub("", text)
    text = _TAG_RE.sub("", text)
    return text


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def parse_srt(text: str) -> List[Cue]:
    """Parse SubRip (.srt) content into cues.

    Handles optional numeric indices, ``HH:MM:SS,mmm`` (also ``.mmm`` and
    ``MM:SS,mmm``) timestamps, multi-line cue text, and strips HTML-style tags
    (``<i>``, ``<font ...>``) and ASS override blocks. Malformed blocks are
    skipped rather than raising, so one bad cue never loses the whole file.
    """
    cues: List[Cue] = []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    for block in re.split(r"\n\s*\n", normalized):
        lines = [ln.rstrip() for ln in block.strip("\n").split("\n")]
        lines = [ln for ln in lines if ln.strip() != ""]
        if not lines:
            continue
        # Optional numeric index line.
        if lines and re.fullmatch(r"\d+", lines[0].strip()):
            lines = lines[1:]
        if not lines or "-->" not in lines[0]:
            continue
        start_raw, _, rest = lines[0].partition("-->")
        end_raw = rest.strip().split()[0] if rest.strip() else ""
        start = _parse_timestamp(start_raw)
        end = _parse_timestamp(end_raw)
        if start is None or end is None:
            continue
        body = "\n".join(_strip_markup(ln).strip() for ln in lines[1:]).strip()
        if body:
            cues.append(Cue(start=start, end=end, text=body))
    cues.sort(key=lambda c: (c.start, c.end))
    return cues


_VTT_INLINE_TS_RE = re.compile(r"<(?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3}>")


def _vtt_word_timings(raw_body: str, cue_start: float, cue_end: float) -> List[WordTiming]:
    """Extract word timings from WebVTT inline timestamp tags.

    YouTube auto-caption VTT looks like ``hello<00:00:01.200> world``. Each
    text segment between timestamps is split into words spread evenly across
    the segment's span. Returns [] when there are no inline timestamps.
    """
    parts = _VTT_INLINE_TS_RE.split(raw_body)
    stamps = _VTT_INLINE_TS_RE.findall(raw_body)
    if not stamps:
        return []
    boundaries = [cue_start]
    for stamp in stamps:
        parsed = _parse_timestamp(stamp.strip("<>"))
        boundaries.append(parsed if parsed is not None else boundaries[-1])
    boundaries.append(cue_end)

    words: List[WordTiming] = []
    for i, segment in enumerate(parts):
        seg_start, seg_end = boundaries[i], boundaries[i + 1]
        seg_words = _strip_markup(segment).split()
        if not seg_words:
            continue
        step = max(0.0, seg_end - seg_start) / len(seg_words)
        for j, word in enumerate(seg_words):
            w_start = seg_start + j * step
            words.append((w_start, w_start + step, word))
    return words


def parse_vtt(text: str) -> List[Cue]:
    """Parse WebVTT (.vtt) content into cues.

    Handles the ``WEBVTT`` header, ``NOTE``/``STYLE``/``REGION`` blocks, optional
    cue identifiers, cue settings after the end timestamp (``align:start`` etc.),
    ``MM:SS.mmm`` and ``HH:MM:SS.mmm`` timestamps, voice/class tags
    (``<v Speaker>``, ``<c>``), HTML entities, multi-line text, and inline
    timestamp tags (converted to per-word timings when present).
    """
    cues: List[Cue] = []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    for block in re.split(r"\n\s*\n", normalized):
        lines = [ln.rstrip() for ln in block.strip("\n").split("\n")]
        lines = [ln for ln in lines if ln.strip() != ""]
        if not lines:
            continue
        head = lines[0].strip()
        if head.startswith("WEBVTT") or head in ("NOTE", "STYLE", "REGION") \
                or head.startswith(("NOTE ", "STYLE ", "REGION ")):
            # Header block may share the block with nothing else; metadata
            # blocks carry no cues.
            continue
        # Optional cue identifier line (anything without "-->").
        if "-->" not in lines[0]:
            lines = lines[1:]
        if not lines or "-->" not in lines[0]:
            continue
        start_raw, _, rest = lines[0].partition("-->")
        end_raw = rest.strip().split()[0] if rest.strip() else ""
        start = _parse_timestamp(start_raw)
        end = _parse_timestamp(end_raw)
        if start is None or end is None:
            continue
        raw_body = "\n".join(lines[1:])
        words = _vtt_word_timings(raw_body, start, end)
        body_lines = [
            html.unescape(_strip_markup(ln)).strip() for ln in lines[1:]
        ]
        body = "\n".join(ln for ln in body_lines if ln).strip()
        if body:
            cues.append(Cue(start=start, end=end, text=body, words=words))
    cues.sort(key=lambda c: (c.start, c.end))
    return cues


# --------------------------------------------------------------------------
# Slicing / writing
# --------------------------------------------------------------------------

def slice_cues(cues: Sequence[Cue], clip_start: float, clip_end: float) -> List[Cue]:
    """Return the cues overlapping ``[clip_start, clip_end]``, re-timed so the
    clip starts at 0.

    Cues fully outside the window are dropped; partially overlapping cues are
    clamped to the window. Word timings are re-timed/clamped the same way and
    words fully outside are dropped. Cue text is kept verbatim even when a cue
    is clamped (without word timings there is no reliable way to know which
    words fell outside), so a cue straddling the clip edge may show a word or
    two that were spoken just before the cut.
    """
    if clip_end <= clip_start:
        raise ValueError(f"clip_end ({clip_end}) must be after clip_start ({clip_start})")
    sliced: List[Cue] = []
    for cue in cues:
        if cue.end <= clip_start or cue.start >= clip_end:
            continue
        new_start = max(cue.start, clip_start) - clip_start
        new_end = min(cue.end, clip_end) - clip_start
        if new_end <= new_start:
            continue
        words: List[WordTiming] = []
        for w_start, w_end, word in cue.words:
            if w_end <= clip_start or w_start >= clip_end:
                continue
            words.append((
                max(w_start, clip_start) - clip_start,
                min(w_end, clip_end) - clip_start,
                word,
            ))
        sliced.append(Cue(start=new_start, end=new_end, text=cue.text, words=words,
                          timings_estimated=cue.timings_estimated))
    sliced.sort(key=lambda c: (c.start, c.end))
    return sliced


def write_srt(cues: Iterable[Cue]) -> str:
    """Serialize cues as SubRip text (millisecond precision)."""
    blocks = []
    for i, cue in enumerate(cues, start=1):
        blocks.append(
            f"{i}\n"
            f"{_format_timestamp(cue.start, ',')} --> {_format_timestamp(cue.end, ',')}\n"
            f"{cue.text.strip()}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_vtt(cues: Iterable[Cue]) -> str:
    """Serialize cues as WebVTT text (millisecond precision).

    Word timings are not written back as inline timestamp tags; use
    :func:`build_ass` when word-by-word highlighting matters.
    """
    blocks = ["WEBVTT"]
    for cue in cues:
        # Escape the characters WebVTT text must not contain raw.
        body = (
            cue.text.strip()
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        blocks.append(
            f"{_format_timestamp(cue.start, '.')} --> {_format_timestamp(cue.end, '.')}\n"
            f"{body}"
        )
    return "\n\n".join(blocks) + "\n"


# --------------------------------------------------------------------------
# ASS rendering (burn-in)
# --------------------------------------------------------------------------

def escape_ass_text(text: str) -> str:
    """Escape text for an ASS Dialogue line.

    Backslashes and braces start override tags in ASS, so they are escaped;
    newlines become the ASS hard line break ``\\N``.
    """
    escaped = (
        text.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )
    escaped = escaped.replace("\r\n", "\n").replace("\r", "\n")
    return escaped.replace("\n", "\\N")


def _ass_time(seconds: float) -> str:
    """ASS timestamp: H:MM:SS.cc (centiseconds)."""
    total_cs = int(round(max(0.0, seconds) * 100))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


# ASS colours are &HAABBGGRR (alpha, blue, green, red).
_STYLES = {
    # Big, heavy outline: readable over busy gameplay, the usual short-form
    # look. Sized up for retention (v2): with phrase cues capped at ~5 words
    # (see _phrase_cues) the larger type stays uncluttered, and the bottom
    # margin keeps it clear of Instagram's caption/action UI zone.
    "bold": dict(
        font_size_ratio=0.070,   # ~76px at 1080 wide (was 68px)
        bold=-1,
        outline_ratio=0.0065,    # ~7px
        shadow_ratio=0.0037,     # ~4px
        base_colour="&H00FFFFFF",       # white (unsung / phrase)
        highlight_colour="&H0000D7FF",  # amber-yellow (sung word)
        margin_v_ratio=0.188,    # bottom-third, above platform UI (~361px @1920)
    ),
    # Smaller, lighter: calmer, lets the video breathe.
    "minimal": dict(
        font_size_ratio=0.048,   # ~52px at 1080 wide (was 48px)
        bold=0,
        outline_ratio=0.0037,    # ~4px
        shadow_ratio=0.0019,     # ~2px
        base_colour="&H00FFFFFF",
        highlight_colour="&H00E6D28C",  # soft cyan-blue
        margin_v_ratio=0.172,    # ~330px @1920, still above platform UI
    ),
}

# Retention packaging: never show a wall of text. Cues are split into
# short single-line phrase cues in build_ass: at most this many words AND
# at most this many characters, so a phrase fits on ONE line at the bold
# 76px size inside the 80px side margins (the uploaded-clip look: one
# line, yellow karaoke highlight moving word by word). A single word
# longer than the budget still renders alone.
_MAX_WORDS_PER_PHRASE = 5
_MAX_CHARS_PER_PHRASE = 24
# Caption clears this long after its last word ends (pause handling).
_PHRASE_HOLD_SECONDS = 0.6


# Built-in karaoke highlight: amber-yellow, the Twitch-clip look. This is
# the default for the whole pipeline (webapp settings -> clipper ->
# build_ass); a user colour overrides it, an invalid one falls back to it.
DEFAULT_HIGHLIGHT_COLOUR = "#FFD700"

HIGHLIGHT_COLOUR_PRESETS = {
    "yellow": "#FFD700",
    "amber": "#FFD700",
    "gold": "#FFD700",
    "orange": "#FF8C00",
    "red": "#FF3B30",
    "pink": "#FF5DA2",
    "magenta": "#FF00FF",
    "purple": "#B388FF",
    "blue": "#4DA3FF",
    "cyan": "#00E5FF",
    "green": "#3DFF73",
    "lime": "#B6FF00",
    "white": "#FFFFFF",
}

_HEX_COLOUR_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")


def normalise_highlight_colour(value) -> str:
    """Normalise a user highlight colour to ``#RRGGBB`` (uppercase).

    Accepts ``#RRGGBB`` / ``RRGGBB`` hex and named presets
    (``HIGHLIGHT_COLOUR_PRESETS``). Anything else -- wrong type, bad
    hex, unknown name, empty -- falls back safely to the yellow
    default instead of failing the job or emitting a broken ASS style.
    """
    if isinstance(value, str):
        text = value.strip().lower()
        if text in HIGHLIGHT_COLOUR_PRESETS:
            return HIGHLIGHT_COLOUR_PRESETS[text]
        match = _HEX_COLOUR_RE.match(text)
        if match:
            return "#" + match.group(1).upper()
    return DEFAULT_HIGHLIGHT_COLOUR


def highlight_colour_to_ass(value) -> str:
    """Convert a highlight colour to ASS ``&HAABBGGRR`` (alpha 00).

    ASS stores blue/green/red, the reverse of web hex: ``#FFD700``
    (amber-yellow) -> ``&H0000D7FF``. Invalid input falls back to the
    yellow default via :func:`normalise_highlight_colour`.
    """
    hex_colour = normalise_highlight_colour(value)
    red, green, blue = hex_colour[1:3], hex_colour[3:5], hex_colour[5:7]
    return f"&H00{blue}{green}{red}".upper()


# US-spelling aliases.
normalise_highlight_color = normalise_highlight_colour
highlight_color_to_ass = highlight_colour_to_ass
DEFAULT_HIGHLIGHT_COLOR = DEFAULT_HIGHLIGHT_COLOUR
HIGHLIGHT_COLOR_PRESETS = HIGHLIGHT_COLOUR_PRESETS


def build_ass(
    cues: Sequence[Cue],
    style: str = "bold",
    width: int = 1080,
    height: int = 1920,
    highlight_words: bool = True,
    font_name: str = DEFAULT_FONT,
    highlight_color: Optional[str] = None,
    highlight_colour: Optional[str] = None,
    allow_estimated_timings: bool = True,
) -> str:
    """Build an ASS subtitle document for burning into a vertical clip.

    Captions sit in the bottom third (bottom-center alignment, side margins so
    text never touches the edges, bottom margin high enough to clear the
    platform caption/UI area), with a dark outline and shadow for readability
    over gameplay. ``style`` is ``"bold"`` (large, heavy outline, amber word
    highlight) or ``"minimal"`` (smaller, lighter, soft-blue highlight).

    When a cue has word timings and ``highlight_words`` is true (the
    default), words light up one by one via ASS karaoke ``\\k`` tags:
    the currently-spoken word takes the highlight colour (the style's
    PrimaryColour; amber-yellow ``#FFD700`` for ``"bold"``), words not
    yet spoken use SecondaryColour. ``highlight_color`` (alias
    ``highlight_colour``) overrides that colour: ``#RRGGBB`` hex or a
    named preset (see ``HIGHLIGHT_COLOUR_PRESETS``); invalid values
    fall back to yellow. ``highlight_words=False`` disables karaoke
    entirely (plain phrase, no ``\\k`` tags). Cues without word
    timings get estimated word timings (proportional to word length
    across the cue span) so they still render as single-line karaoke
    instead of a multi-line wall of text -- but estimated timings
    drift out of sync with speech, so that path always emits a
    ``UserWarning`` (never silent), and
    ``allow_estimated_timings=False`` raises instead. The pipeline
    obtains real timings first via :func:`ensure_word_timings`;
    estimation is only its explicit, reported last resort. Burn with FFmpeg's
    ``subtitles=`` filter (requires libass); combine with motion graphics via
    ``motion.merge_ass`` or by chaining two ``subtitles=`` filters.

    Retention packaging (v2): long cues are split into short single-line
    phrase cues (at most ~5 words and ~24 characters, WrapStyle 2 so libass
    never wraps them), each timed from its own words, so the larger type
    never becomes a wall of text; and identical cues that overlap in time
    (YouTube rolling auto-captions repeat the same line across consecutive
    cues) render once, extended to cover the overlap. A repeated line at a
    different, non-overlapping time still renders again.
    """
    if highlight_words:
        untimed = cues_missing_word_timings(cues)
        if untimed:
            if not allow_estimated_timings:
                raise ValueError(
                    f"{len(untimed)} caption cue(s) have no word timings; "
                    "refusing to estimate karaoke timings (they drift out "
                    "of sync). Run ensure_word_timings(cues, video_path) "
                    "to obtain real Whisper word timestamps first.")
            warnings.warn(
                f"{ESTIMATED_TIMINGS_WARNING} ({len(untimed)} cue(s))",
                UserWarning, stacklevel=2)
    if style not in _STYLES:
        raise ValueError(f"style must be one of {sorted(_STYLES)}, got {style!r}")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    cfg = _STYLES[style]
    requested_colour = highlight_color if highlight_color is not None else highlight_colour
    # None keeps the style's own highlight (bold = yellow default);
    # any supplied value is validated, invalid -> yellow fallback.
    highlight_ass = (cfg["highlight_colour"] if requested_colour is None
                     else highlight_colour_to_ass(requested_colour))
    font_size = max(12, round(width * cfg["font_size_ratio"]))
    outline = max(1.0, width * cfg["outline_ratio"])
    shadow = max(0.0, width * cfg["shadow_ratio"])
    # ~80px @1080: inside the side safe zone, clear of Instagram's right-hand
    # action rail, so larger phrase captions never run under platform UI.
    margin_side = max(24, round(width * 0.074))
    margin_v = max(24, round(height * cfg["margin_v_ratio"]))

    def style_line(name: str, primary: str, secondary: str) -> str:
        return (
            f"Style: {name},{font_name},{font_size},{primary},{secondary},"
            f"&H00000000,&H64000000,{cfg['bold']},0,0,0,100,100,0,0,1,"
            f"{outline:.1f},{shadow:.1f},2,{margin_side},{margin_side},{margin_v},1"
        )

    lines = [
        "[Script Info]",
        "Title: Stream clip captions",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",  # no automatic wrapping: captions are single-line
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        # Karaoke style: Primary = already-spoken (highlighted) word colour,
        # Secondary = not-yet-spoken colour.
        style_line("Caption", highlight_ass, cfg["base_colour"]),
        # Phrase style: everything in the base colour, no karaoke sweep.
        style_line("CaptionPhrase", cfg["base_colour"], cfg["base_colour"]),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text",
    ]

    for cue in _dedupe_overlapping(cues):
        text = cue.text.strip()
        if not text or cue.end <= cue.start:
            continue
        for phrase in _phrase_cues(cue, highlight_words):
            if highlight_words and phrase.words:
                rendered = _karaoke_text(phrase)
                style_name = "Caption"
            else:
                rendered = escape_ass_text(phrase.text.strip())
                style_name = "CaptionPhrase"
            lines.append(
                f"Dialogue: 0,{_ass_time(phrase.start)},{_ass_time(phrase.end)},"
                f"{style_name},,0,0,0,,{rendered}"
            )
    return "\n".join(lines) + "\n"


def _normalised_cue_text(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _dedupe_overlapping(cues: Sequence[Cue]) -> List[Cue]:
    """Collapse identical cues that overlap in time into one cue.

    YouTube rolling auto-captions emit the same line in consecutive,
    overlapping cues, which burned in as duplicated/stacked lines. The first
    occurrence wins (preferring a word-timed copy so karaoke survives), its
    span is extended to cover the duplicates, and input cues are not mutated.
    Identical text at non-overlapping times, and different text overlapping
    (e.g. two speakers), are kept as-is.
    """
    kept: List[Cue] = []
    for cue in cues:
        if not cue.text.strip() or cue.end <= cue.start:
            continue
        normalised = _normalised_cue_text(cue.text)
        duplicate_index = None
        for index, existing in enumerate(kept):
            if (_normalised_cue_text(existing.text) == normalised
                    and cue.start < existing.end
                    and cue.end > existing.start):
                duplicate_index = index
                break
        if duplicate_index is None:
            kept.append(Cue(cue.start, cue.end, cue.text, list(cue.words),
                            timings_estimated=cue.timings_estimated))
        else:
            existing = kept[duplicate_index]
            start = min(existing.start, cue.start)
            end = max(existing.end, cue.end)
            # Keep whichever copy carries word timings for karaoke.
            words = existing.words or list(cue.words)
            kept[duplicate_index] = Cue(start, end, existing.text, list(words),
                                        timings_estimated=existing.timings_estimated)
    return kept


def _words_cover_text(cue: Cue) -> bool:
    """True when the word timings account for (essentially) all cue text."""
    def tokens(value: str) -> List[str]:
        return re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE)

    return tokens(" ".join(w for _s, _e, w in cue.words)) == tokens(cue.text)


def _estimated_word_timings(cue: Cue) -> List[WordTiming]:
    """Estimate word timings for a cue that has none.

    The cue span is divided between its words in proportion to word
    length (+1 for the following space), so untimed cues (platform
    captions, hand-built cues) still chunk into single-line phrases
    with a moving karaoke highlight instead of rendering as one
    multi-line plain phrase.
    """
    tokens = cue.text.split()
    if not tokens or cue.end <= cue.start:
        return []
    weights = [len(token) + 1 for token in tokens]
    total = float(sum(weights))
    span = cue.end - cue.start
    timings: List[WordTiming] = []
    cursor = cue.start
    for token, weight in zip(tokens, weights):
        end = cursor + span * weight / total
        timings.append((cursor, min(end, cue.end), token))
        cursor = end
    return timings


def _phrase_cues(cue: Cue, highlight_words: bool) -> List[Cue]:
    """Split a cue into short single-line phrase cues.

    Chunks hold at most ``_MAX_WORDS_PER_PHRASE`` words and
    ``_MAX_CHARS_PER_PHRASE`` characters (greedy), so each phrase fits
    on one line at caption size. Each phrase starts at its first word
    (the first phrase keeps the cue start, preserving any
    leading-silence karaoke span) and ends where the next phrase's
    first word starts, or at the cue end for the last phrase — so
    karaoke ``\\k`` spans stay correct within every phrase. Cues
    without word timings get estimated timings first (see
    :func:`_estimated_word_timings`); with highlighting off the same
    chunks render as plain single-line phrases. When timed words do
    not cover the cue text and highlighting is off, the cue passes
    through unchanged so no words are lost.
    """
    words = sorted(
        (w for w in cue.words if w[2].strip()), key=lambda w: w[0]
    )
    if not words:
        words = _estimated_word_timings(cue)
        if not words:
            return [cue]
    elif not highlight_words and not _words_cover_text(cue):
        return [cue]
    chunks: List[List[WordTiming]] = []
    current: List[WordTiming] = []
    current_chars = 0
    for word in words:
        word_chars = len(word[2].strip())
        added = word_chars if not current else current_chars + 1 + word_chars
        # A pause inside a cue starts a new phrase: the caption must
        # clear during silence, not hang with a stretched karaoke span.
        pause = bool(current) and word[0] - current[-1][1] > 1.0
        if current and (pause or len(current) >= _MAX_WORDS_PER_PHRASE
                        or added > _MAX_CHARS_PER_PHRASE):
            chunks.append(current)
            current, current_chars = [word], word_chars
        else:
            current.append(word)
            current_chars = added
    if current:
        chunks.append(current)
    phrases: List[Cue] = []
    for index, chunk in enumerate(chunks):
        start = cue.start if index == 0 else chunk[0][0]
        if index + 1 < len(chunks):
            end = chunks[index + 1][0][0]
        else:
            end = cue.end
        # A long pause after the phrase's last word must not keep the
        # caption (and its final karaoke span) hanging on screen:
        # clear it shortly after speech stops.
        end = min(end, chunk[-1][1] + _PHRASE_HOLD_SECONDS)
        # Degenerate/duplicate timestamps must not produce an empty event.
        end = max(end, chunk[-1][1], start + 0.01)
        phrases.append(Cue(
            start=start,
            end=end,
            text=" ".join(w.strip() for _s, _e, w in chunk),
            words=list(chunk),
            timings_estimated=cue.timings_estimated,
        ))
    return phrases


def _karaoke_text(cue: Cue) -> str:
    """Render a cue's words with \\k karaoke tags (durations in centiseconds).

    Each word's \\k span runs until the next word starts (or the cue ends), so
    the highlight never flickers off between words. Leading silence before the
    first word becomes an initial empty \\k span.
    """
    words = sorted(cue.words, key=lambda w: w[0])
    parts: List[str] = []
    first_start = words[0][0]
    if first_start > cue.start + 0.01:
        lead_cs = max(1, round((first_start - cue.start) * 100))
        parts.append(f"{{\\k{lead_cs}}}")
    for i, (w_start, _w_end, word) in enumerate(words):
        span_end = words[i + 1][0] if i + 1 < len(words) else cue.end
        duration_cs = max(1, round((span_end - w_start) * 100))
        separator = " " if i + 1 < len(words) else ""
        parts.append(f"{{\\k{duration_cs}}}{escape_ass_text(word.strip())}{separator}")
    return "".join(parts)


# --------------------------------------------------------------------------
# Optional transcription (faster-whisper, lazy import)
# --------------------------------------------------------------------------

_INSTALL_NOTE = (
    "faster-whisper is not installed, so speech cannot be transcribed. "
    "Install it with: pip install faster-whisper\n"
    "The Whisper model downloads automatically on first use and is cached "
    "afterwards (approximate download sizes: tiny ~75 MB, base ~145 MB, "
    "small ~465 MB, medium ~1.5 GB, large-v3 ~3 GB). Larger models are more "
    "accurate, especially for non-English speech, but slower and heavier. "
    "Until then, captions can still come from an existing SRT/VTT file via "
    "parse_srt()/parse_vtt()."
)


def _wav_samples(wav_path: Path):
    """16 kHz mono float32 samples from a WAV file (stdlib + numpy).

    Passing samples to faster-whisper instead of a file path avoids its
    PyAV decode path, which breaks when the installed av version drifts
    from what faster-whisper expects (metadata_errors kwarg). numpy is
    a faster-whisper dependency, so it is present whenever this runs.
    """
    import wave

    import numpy as np

    with wave.open(str(wav_path), "rb") as handle:
        frames = handle.readframes(handle.getnframes())
        channels = handle.getnchannels()
        width = handle.getsampwidth()
    if width != 2:
        raise CaptionsUnavailable(
            f"Expected 16-bit WAV samples, got {width * 8}-bit.")
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples / 32768.0


def _extract_wav(ffmpeg: str, source: Path, dest: Path,
                 start: Optional[float] = None,
                 duration: Optional[float] = None) -> None:
    import subprocess

    cmd = [ffmpeg, "-y", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.2f}"]
    cmd += ["-i", str(source)]
    if duration is not None:
        cmd += ["-t", f"{duration:.2f}"]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _cues_from_segments(segments, offset: float = 0.0) -> List[Cue]:
    cues: List[Cue] = []
    for segment in segments:  # generator: decoding happens as we iterate
        text = (segment.text or "").strip()
        if not text:
            continue
        words: List[WordTiming] = []
        for word in getattr(segment, "words", None) or []:
            cleaned = (word.word or "").strip()
            if cleaned:
                words.append((offset + float(word.start),
                              offset + float(word.end), cleaned))
        cues.append(Cue(start=offset + float(segment.start),
                        end=offset + float(segment.end),
                        text=text, words=words))
    return cues


def transcribe_audio(
    audio_or_video_path: Union[str, Path],
    model_size: str = "tiny",
    language: Optional[str] = None,
    device: str = "cpu",
    compute_type: str = "int8",
) -> List[Cue]:
    """Transcribe speech in an audio/video file into cues with word timings.

    Uses faster-whisper (CTranslate2 Whisper), imported lazily: if it is not
    installed, raises :class:`CaptionsUnavailable` with install instructions
    instead of failing at import time. The model (``model_size``: ``tiny``,
    ``base``, ``small``, ``medium``, ``large-v3``, ...) downloads on first use
    (~75 MB for tiny, approximate; see module docstring for the accuracy/size
    trade-off) and is cached by faster-whisper afterwards.

    ``language=None`` auto-detects the spoken language; pass an ISO code such
    as ``"en"`` or ``"hi"`` when known, which usually improves accuracy.
    Defaults (CPU + int8) run anywhere without a GPU; pass ``device="cuda"``
    and ``compute_type="float16"`` on a GPU machine. Voice-activity filtering
    is on to suppress hallucinated captions over music/silence.

    Returns cues in the source file's time base; use :func:`slice_cues` to cut
    them down to a clip window. Raises :class:`FileNotFoundError` for a missing
    input file and :class:`CaptionsUnavailable` for missing dependency, model
    download or decoding failures.
    """
    path = Path(audio_or_video_path)
    if not path.is_file():
        raise FileNotFoundError(f"No such audio/video file: {path}")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise CaptionsUnavailable(_INSTALL_NOTE) from exc

    import shutil
    import tempfile

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise CaptionsUnavailable(
            "ffmpeg is not on PATH, so audio cannot be extracted for "
            "transcription.")
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "audio.wav"
            _extract_wav(ffmpeg, path, wav_path)
            segments, _info = model.transcribe(
                _wav_samples(wav_path),
                language=language,
                word_timestamps=True,
                vad_filter=True,
            )
            cues = _cues_from_segments(segments)
    except CaptionsUnavailable:
        raise
    except Exception as exc:  # model download, decode errors, OOM, ...
        raise CaptionsUnavailable(
            f"Transcription failed for {path} with model {model_size!r}: {exc}"
        ) from exc
    cues.sort(key=lambda c: (c.start, c.end))
    return cues


def transcribe_windows(
    audio_or_video_path: Union[str, Path],
    windows: Sequence[Tuple[float, float]],
    model_size: str = "tiny",
    language: Optional[str] = None,
    device: str = "cpu",
    compute_type: str = "int8",
) -> List[Cue]:
    """Transcribe only candidate windows of a long VOD (model loaded once).

    A 3-4 hour Twitch VOD has no platform captions and full transcription
    is slow; retention scoring only needs speech around chat/volume
    candidate moments. Each ``(start, end)`` window is extracted with
    FFmpeg and transcribed, cues offset back into source-VOD time.
    Overlapping windows are merged first. Raises CaptionsUnavailable
    when faster-whisper or FFmpeg is missing.
    """
    import shutil
    import subprocess
    import tempfile

    path = Path(audio_or_video_path)
    if not path.is_file():
        raise FileNotFoundError(f"No such audio/video file: {path}")
    merged: List[Tuple[float, float]] = []
    for start, end in sorted((max(0.0, float(s)), float(e))
                              for s, e in windows if float(e) > float(s)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    if not merged:
        return []
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise CaptionsUnavailable(
            "ffmpeg is not on PATH, so candidate windows cannot be "
            "extracted for transcription.")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise CaptionsUnavailable(_INSTALL_NOTE) from exc
    try:
        model = WhisperModel(model_size, device=device,
                             compute_type=compute_type)
    except Exception as exc:
        raise CaptionsUnavailable(
            f"Whisper model {model_size!r} could not be loaded: {exc}"
        ) from exc
    cues: List[Cue] = []
    with tempfile.TemporaryDirectory() as tmp:
        for index, (start, end) in enumerate(merged):
            segment_path = Path(tmp) / f"window-{index}.wav"
            _extract_wav(ffmpeg, path, segment_path,
                         start=start, duration=end - start)
            segments, _info = model.transcribe(
                _wav_samples(segment_path), language=language,
                word_timestamps=True, vad_filter=True)
            cues.extend(_cues_from_segments(segments, offset=start))
    cues.sort(key=lambda c: (c.start, c.end))
    return cues


# --------------------------------------------------------------------------
# Real word timings (never estimate silently)
# --------------------------------------------------------------------------

ESTIMATED_TIMINGS_WARNING = (
    "Caption word timings were ESTIMATED, not measured from audio: "
    "karaoke highlighting may drift out of sync with speech.")


def cues_missing_word_timings(cues: Sequence[Cue]) -> List[Cue]:
    """Cues with text but no per-word timings (karaoke would estimate)."""
    return [c for c in cues if c.text.strip() and c.end > c.start
            and not c.words]


def ensure_word_timings(
    cues: Sequence[Cue],
    audio_or_video_path: Union[str, Path, None] = None,
    *,
    model_size: str = "base",
    language: Optional[str] = None,
    allow_estimated_fallback: bool = True,
) -> Tuple[List[Cue], dict]:
    """Guarantee every cue carries word timings measured from audio.

    Cues that already have word timings pass through unchanged. For
    cues without them (platform SRT/VTT, hand-built cues), the audio
    around those cues is transcribed with faster-whisper
    ``word_timestamps=True`` (:func:`transcribe_windows`) and the
    measured words are attached, re-anchoring each cue to its first/
    last spoken word so display and highlight track the speech --
    proportional estimation across a cue span drifts badly whenever
    the cue boundaries or speaking rate are uneven (the sample-v3
    out-of-sync captions).

    Estimation is only an explicit last resort: when no audio path is
    given, Whisper is unavailable/fails, or a cue gets no measured
    words, that cue is marked ``timings_estimated=True``, a
    ``UserWarning`` is emitted, and the report carries the warning
    for the queue/UI. With ``allow_estimated_fallback=False`` those
    cases raise :class:`CaptionsUnavailable` instead.

    Returns ``(cues, report)``; report keys: ``word_timings_source``
    (``real`` | ``whisper`` | ``mixed`` | ``estimated`` | ``none``),
    ``estimated_cue_count``, ``warning`` (str or None). Input cues are
    not mutated.
    """
    result = [Cue(c.start, c.end, c.text, list(c.words),
                  timings_estimated=c.timings_estimated) for c in cues]
    missing = cues_missing_word_timings(result)
    if not result:
        return result, {"word_timings_source": "none",
                        "estimated_cue_count": 0, "warning": None}
    if not missing:
        source = ("estimated" if any(c.timings_estimated for c in result)
                  else "real")
        return result, {"word_timings_source": source,
                        "estimated_cue_count": sum(
                            1 for c in result if c.timings_estimated),
                        "warning": (ESTIMATED_TIMINGS_WARNING
                                    if source == "estimated" else None)}

    measured: List[WordTiming] = []
    measured_cues: List[Cue] = []
    failure = None
    if audio_or_video_path is None:
        failure = "no audio/video path supplied"
    else:
        spans = [(max(0.0, c.start - 0.25), c.end + 0.25) for c in missing]
        try:
            measured_cues = [c for c in transcribe_windows(
                audio_or_video_path, spans, model_size=model_size,
                language=language) if c.words]
            for cue in measured_cues:
                measured.extend(cue.words)
        except Exception as exc:  # unavailable model/ffmpeg/decode
            failure = str(exc)
    measured.sort()

    # Platform cue boundaries can be seconds off the audio, so do not
    # graft measured words onto untimed cues by timestamp overlap:
    # replace covered untimed cues with the measured Whisper cues
    # themselves (text + timing both from the audio). A cue counts as
    # covered when measured speech exists near it; uncovered cues
    # (silence Whisper heard nothing in) fall back explicitly below.
    estimated = 0
    uncovered: List[Cue] = []
    for cue in missing:
        covered = any(cue.start - 2.5 <= w[0] < cue.end + 2.5
                      for w in measured)
        if covered:
            continue
        uncovered.append(cue)
        if allow_estimated_fallback:
            cue.words = _estimated_word_timings(cue)
            cue.timings_estimated = True
            estimated += 1
        else:
            raise CaptionsUnavailable(
                "Could not obtain real word timings for caption cue "
                f"{cue.text[:60]!r} ({failure or 'no speech measured'}); "
                "refusing to estimate karaoke timings.")
    if measured_cues:
        covered_ids = {id(c) for c in missing if c not in uncovered}
        result = [c for c in result if id(c) not in covered_ids]
        result.extend(measured_cues)
        result.sort(key=lambda c: (c.start, c.end))
    if estimated:
        warning = (f"{ESTIMATED_TIMINGS_WARNING} ({estimated} cue(s)"
                   + (f"; {failure}" if failure else "") + ")")
        warnings.warn(warning, UserWarning, stacklevel=2)
        source = "estimated" if estimated == len(missing) else "mixed"
    else:
        warning = None
        source = "whisper"
    return result, {"word_timings_source": source,
                    "estimated_cue_count": estimated, "warning": warning}
