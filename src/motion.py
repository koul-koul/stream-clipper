"""Tasteful motion graphics for vertical stream clips (ASS overlays + FFmpeg filters).

Tanishq asked for motion graphics "according to your will" alongside the spoken
subtitles, so this module keeps it deliberately uncluttered — three elements,
each optional, nothing that fights the captions in the bottom third:

1. **Hook/title card** (ASS): the spike label (e.g. "3.2x chat spike!") at the
   top of the frame for the first ~1.5 s, fading/scaling in with an ease-out
   pop (timing inspired by GSAP/transition-style easing, implemented directly
   in ASS override tags — no external assets, fonts or proprietary code).
   When ``hook_text`` is given (a truthful quote from the transcript, supplied
   by the coordinator), that exact text — case preserved, wrapped to at most
   two short lines, white on a subtle dark box — replaces the spike label on
   the card for ~2.2 s instead; the spike badge at the peak is unchanged.
2. **Spike badge** (ASS): a small boxed label in the top-right that pops in at
   the peak moment, so viewers feel where the hype lands.
3. **Progress bar** (FFmpeg ``drawbox``): a thin bar along the bottom edge that
   fills over the clip duration.
4. **Punch-in** (FFmpeg ``scale``/``crop``): a subtle zoom bump centred on the
   peak moment. See :func:`punch_in_filter` for why this implementation is safe
   and what it costs.

Combining with captions (coordinator integration):
    Build both ASS documents at the same width/height, then either merge and
    burn once::

        combined = merge_ass(captions_ass, motion_ass)
        # -vf "subtitles=combined.ass"

    or burn sequentially by chaining two libass filters::

        # -vf "subtitles=captions.ass,subtitles=motion.ass"

    Recommended filter order in ``cut_vertical_reel``'s chain: layout
    (blur/crop) -> punch-in zoom -> progress bar -> subtitles last, so text is
    never zoomed or covered by the bar. ASS burn-in needs FFmpeg built with
    libass (the ``subtitles``/``ass`` filters); check ``ffmpeg -filters``.

Intensity: ``"subtle"`` (default) is small, white, gentle; ``"bold"`` is
bigger, amber-accented and punchier. ``"off"``/``enabled=False`` disables
elements. Standard library only; the default font is a common sans (Arial,
mapped to Liberation Sans by fontconfig on Linux) and is configurable.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from typing import List, Optional

try:  # package import (normal path: from src.motion import ...)
    from .captions import DEFAULT_FONT, escape_ass_text, _ass_time
except ImportError:  # direct module import fallback
    from captions import DEFAULT_FONT, escape_ass_text, _ass_time  # type: ignore

__all__ = [
    "MotionSettings",
    "build_motion_ass",
    "progress_bar_filter",
    "punch_in_filter",
    "merge_ass",
]

_INTENSITIES = ("subtle", "bold")


@dataclass
class MotionSettings:
    """Knobs for motion graphics. ``enabled=False`` turns everything off."""

    enabled: bool = True
    intensity: str = "subtle"  # "subtle" | "bold"
    font_name: str = DEFAULT_FONT
    show_hook: bool = True
    show_badge: bool = True
    show_progress_bar: bool = True
    show_punch_in: bool = True

    def __post_init__(self) -> None:
        if self.intensity not in _INTENSITIES:
            raise ValueError(
                f"intensity must be one of {_INTENSITIES}, got {self.intensity!r}"
            )


def _validate_intensity(intensity: Optional[str]) -> Optional[str]:
    """Return the intensity, or None when motion is switched off."""
    if intensity is None or intensity == "off":
        return None
    if intensity not in _INTENSITIES:
        raise ValueError(
            f"intensity must be one of {_INTENSITIES} or 'off', got {intensity!r}"
        )
    return intensity


# Per-intensity look. Colours are ASS &HAABBGGRR (alpha, blue, green, red).
_LOOK = {
    "subtle": dict(
        hook_font_ratio=0.050,    # ~54px @1080 wide
        badge_font_ratio=0.033,   # ~36px
        hook_colour="&H00FFFFFF",          # white
        badge_colour="&H00FFFFFF",
        badge_box="&H80000000",            # semi-transparent black box
        outline_ratio=0.0037,              # ~4px
        hook_seconds=1.5,
        hook_from_scale=92,                # gentle ease-out settle
        badge_from_scale=85,
        fade_in_ms=180,
        fade_out_ms=300,
    ),
    "bold": dict(
        hook_font_ratio=0.065,    # ~70px
        badge_font_ratio=0.040,   # ~43px
        hook_colour="&H0000D7FF",          # amber, matches bold captions
        badge_colour="&H00000000",         # black text on amber box
        badge_box="&H2000D7FF",            # mostly-opaque amber box
        outline_ratio=0.0056,              # ~6px
        hook_seconds=2.0,
        hook_from_scale=78,                # bigger pop, slight overshoot feel
        badge_from_scale=60,
        fade_in_ms=120,
        fade_out_ms=250,
    ),
}


# Retention hook card (hook_text): long enough to read a short quote, short
# enough not to sit over the opening action. Wrapped to <=2 lines so it stays
# a card, not a paragraph, in the top safe zone.
_HOOK_TEXT_SECONDS = 2.2
_HOOK_TEXT_MAX_LINES = 2
_HOOK_TEXT_MAX_CHARS_PER_LINE = 42


def _wrap_hook_text(hook_text: str) -> List[str]:
    """Wrap a hook quote to at most 2 lines of ~42 chars, case preserved.

    Whitespace (including newlines) is collapsed; text that cannot fit is
    truncated with an ellipsis rather than overflowing the safe zone or
    shrinking to an unreadable size. The words themselves are never altered.
    """
    collapsed = " ".join(str(hook_text).split())
    if not collapsed:
        return []
    return textwrap.wrap(
        collapsed,
        width=_HOOK_TEXT_MAX_CHARS_PER_LINE,
        max_lines=_HOOK_TEXT_MAX_LINES,
        placeholder="…",
        break_long_words=True,
        break_on_hyphens=False,
    )


def build_motion_ass(
    peak_offset_seconds: float,
    duration: float,
    spike_label: str,
    intensity: str = "subtle",
    width: int = 1080,
    height: int = 1920,
    font_name: str = DEFAULT_FONT,
    spike_score: Optional[float] = None,
    settings: Optional[MotionSettings] = None,
    *,
    hook_text: str = "",
) -> str:
    """Build an ASS overlay document: hook card at the start, badge at the peak.

    ``peak_offset_seconds`` is the spike moment *relative to the clip start*
    (``window.peak_time - window.clip_start``); it is clamped into the clip.
    ``spike_label`` is the hook text, e.g. ``"3.2x chat spike!"`` or
    ``"Transcript moment"`` — keep it short; it is upper-cased for the hook card.
    ``spike_score`` (e.g. the window multiplier) makes the badge read
    ``"3.2x SPIKE"``; without it the badge reads ``"SPIKE"``.

    ``hook_text`` (keyword-only, default ``""``): when non-empty, the opening
    hook card shows this exact text instead of ``spike_label`` — intended for
    a truthful quote from the transcript, so case is preserved and nothing is
    added or reworded. It renders white on a subtle dark box in the top safe
    zone for ~2.2 s (clamped to ``duration``), wrapped to at most 2 lines of
    ~42 characters (longer text is ellipsis-truncated). The spike badge at
    the peak is unaffected. Empty/whitespace ``hook_text`` keeps the original
    spike-label hook card exactly as before.

    The hook sits top-center below the platform's top UI zone and never enters
    the bottom third where captions live; the badge sits top-right, lower than
    the hook so the two never overlap even if the peak is at the clip start.
    Pass ``settings`` to toggle hook/badge or set the font; its ``intensity``
    wins over the ``intensity`` argument. Returns a valid ASS document with no
    events when motion is disabled, so callers can burn/merge unconditionally.
    """
    if settings is not None:
        intensity = settings.intensity
        font_name = settings.font_name
        enabled = settings.enabled
        show_hook, show_badge = settings.show_hook, settings.show_badge
    else:
        enabled, show_hook, show_badge = True, True, True
    active = _validate_intensity(intensity) if enabled else None
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    look = _LOOK[active or "subtle"]
    hook_lines = _wrap_hook_text(hook_text or "")
    hook_font = max(14, round(width * look["hook_font_ratio"]))
    badge_font = max(12, round(width * look["badge_font_ratio"]))
    outline = max(1.0, width * look["outline_ratio"])
    margin_side = max(24, round(width * 0.056))          # ~60px @1080
    hook_margin_v = max(24, round(height * 0.073))       # ~140px @1920, below top UI
    badge_margin_v = max(24, round(height * 0.167))      # ~320px @1920, clear of hook
    badge_padding = max(4.0, width * 0.011)              # box padding via Outline
    # Quote hook: capped below the bold spike-label size (a sentence at 70px
    # is clutter), then shrunk just enough that the longest wrapped line fits
    # between the side margins. ~0.52em average glyph width for a bold sans.
    quote_font = max(14, round(width * 0.052))           # ~56px @1080 cap
    if hook_lines:
        longest = max(len(line) for line in hook_lines)
        fits = (width - 2 * margin_side) / (0.52 * max(1, longest))
        quote_font = max(14, min(quote_font, int(fits)))
    quote_padding = max(4.0, width * 0.013)              # ~14px @1080 box padding

    def style_line(name, font_size, primary, border_style, outline_w,
                   outline_colour, alignment, margin_v, bold=-1):
        return (
            f"Style: {name},{font_name},{font_size},{primary},{primary},"
            f"{outline_colour},&H64000000,{bold},0,0,0,100,100,0,0,"
            f"{border_style},{outline_w:.1f},2.0,{alignment},"
            f"{margin_side},{margin_side},{margin_v},1"
        )

    lines = [
        "[Script Info]",
        "Title: Stream clip motion graphics",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        # Alignment 8 = top-center (hook), 9 = top-right (badge).
        # Badge BorderStyle 3 = opaque box behind the text (Outline = padding,
        # OutlineColour = box colour), giving a pill/badge feel without assets.
        style_line("MotionHook", hook_font, look["hook_colour"], 1, outline,
                   "&H00000000", 8, hook_margin_v),
        style_line("MotionBadge", badge_font, look["badge_colour"], 3,
                   badge_padding, look["badge_box"], 9, badge_margin_v),
        # Quote hook (only when hook_text is given, so the empty-hook document
        # is byte-for-byte the old one): white text on a subtle dark box
        # (BorderStyle 3, Outline = padding, OutlineColour = box colour),
        # top-center in the same safe zone as the spike-label hook. No accent
        # colour — dark/minimal, the quote itself is the hook.
        *([style_line("MotionHookQuote", quote_font, "&H00FFFFFF", 3,
                      quote_padding, "&H60000000", 8, hook_margin_v)]
          if hook_lines else []),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text",
    ]

    if active is None:
        return "\n".join(lines) + "\n"

    fade_in, fade_out = look["fade_in_ms"], look["fade_out_ms"]
    label = (spike_label or "").strip() or "Hype moment"

    if show_hook:
        # Ease-out pop: start slightly small, settle to 100% over 280 ms.
        # \t(0,280,0.45,...) — accel < 1 front-loads the motion (ease-out).
        pop = (
            f"{{\\fad({fade_in},{fade_out})"
            f"\\fscx{look['hook_from_scale']}\\fscy{look['hook_from_scale']}"
            f"\\t(0,280,0.45,\\fscx100\\fscy100)}}"
        )
        if hook_lines:
            # Quote card: ~2.2 s to actually read it, exact text/case given
            # (escape_ass_text turns the line join into the ASS \N break).
            hook_end = min(_HOOK_TEXT_SECONDS, duration)
            lines.append(
                f"Dialogue: 1,{_ass_time(0)},{_ass_time(hook_end)},"
                f"MotionHookQuote,,0,0,0,,"
                f"{pop}{escape_ass_text(chr(10).join(hook_lines))}"  # \n -> \N
            )
        else:
            hook_end = min(look["hook_seconds"], duration)
            lines.append(
                f"Dialogue: 1,{_ass_time(0)},{_ass_time(hook_end)},MotionHook,,0,0,0,,"
                f"{pop}{escape_ass_text(label.upper())}"
            )

    if show_badge:
        peak = min(max(0.0, peak_offset_seconds), duration)
        badge_start = max(0.0, peak - 0.25)
        badge_end = min(duration, peak + 1.75)
        if badge_end > badge_start:
            badge_text = (
                f"{spike_score:g}x SPIKE" if spike_score is not None else "SPIKE"
            )
            pop = (
                f"{{\\fad({fade_in},{fade_out})"
                f"\\fscx{look['badge_from_scale']}\\fscy{look['badge_from_scale']}"
                f"\\t(0,220,0.4,\\fscx100\\fscy100)}}"
            )
            lines.append(
                f"Dialogue: 1,{_ass_time(badge_start)},{_ass_time(badge_end)},"
                f"MotionBadge,,0,0,0,,{pop}{escape_ass_text(badge_text)}"
            )

    return "\n".join(lines) + "\n"


def progress_bar_filter(
    duration: float,
    width: int = 1080,
    height: int = 1920,
    intensity: Optional[str] = "subtle",
    enabled: bool = True,
) -> str:
    """FFmpeg ``drawbox`` fragment: a bottom progress bar filling over the clip.

    Returns ``""`` when disabled (``enabled=False`` or ``intensity="off"``) so
    the coordinator can join non-empty filter fragments with commas. The bar
    width is a time expression (``iw*min(1,t/duration)``), evaluated per frame
    by drawbox; the expression is single-quoted so its comma does not split the
    filter chain. ``width``/``height`` only set the bar thickness (scaled to
    the frame height); the bar itself spans the frame via ``iw``/``ih``.
    """
    active = _validate_intensity(intensity) if enabled else None
    if active is None:
        return ""
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    if active == "bold":
        thickness = max(6, round(height * 0.0073))   # ~14px @1920
        colour = "0xFFD700@0.95"                     # amber, matches bold look
    else:
        thickness = max(4, round(height * 0.0042))   # ~8px @1920
        colour = "white@0.70"
    return (
        f"drawbox=x=0:y=ih-{thickness}:"
        f"w='iw*min(1,t/{duration:.3f})':h={thickness}:"
        f"color={colour}:t=fill"
    )


def punch_in_filter(
    peak_offset: float,
    duration: float,
    width: int = 1080,
    height: int = 1920,
    intensity: Optional[str] = "subtle",
    enabled: bool = True,
) -> Optional[str]:
    """FFmpeg fragment for a subtle zoom "punch-in" centred on the peak moment.

    Returns ``None`` when disabled. Implementation, chosen for safety over
    cleverness: ``scale`` with ``eval=frame`` grows the frame by a smooth
    Gaussian bump around the peak (subtle: +6% max, sigma 0.6 s; bold: +12%,
    sigma 0.8 s), dimensions are forced even for yuv420p, then a fixed-size
    centre ``crop`` brings it back to exactly ``width``x``height`` and
    ``setsar=1`` normalises the pixel aspect. Output dimensions therefore never
    change, which is what makes this safe to drop into the existing chain —
    unlike ``zoompan``, which is jittery and re-times frames.

    Costs/notes: per-frame scaling is the most CPU-hungry element here (still
    fine at ``veryfast`` for short clips) and can shimmer slightly on detailed
    gameplay; apply it *before* burning subtitles so captions do not zoom, and
    note that in blur layout mode it zooms the whole composite (background
    included), which reads as a gentle push-in rather than a crop change.
    """
    active = _validate_intensity(intensity) if enabled else None
    if active is None:
        return None
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    peak = min(max(0.0, peak_offset), duration)
    amplitude, sigma = (0.12, 0.8) if active == "bold" else (0.06, 0.6)
    # Gaussian bump: 1 at t=peak, decaying smoothly either side. No step
    # changes, so no visible jump cut in scale between frames.
    zoom = f"(1+{amplitude}*exp(-pow((t-{peak:.3f})/{sigma},2)))"
    return (
        f"scale=w='trunc(iw*{zoom}/2)*2':h='trunc(ih*{zoom}/2)*2':eval=frame,"
        f"crop={width}:{height}:(iw-{width})/2:(ih-{height})/2,setsar=1"
    )


_STYLE_NAME_RE = re.compile(r"^Style:\s*([^,]+),")


def merge_ass(*documents: str) -> str:
    """Merge ASS documents (e.g. captions + motion) into one burnable file.

    Styles are unioned by name (first definition wins, so pass captions first),
    all Dialogue events are kept in document order, and the Script Info /
    PlayRes come from the first document — so build every document at the same
    width/height. This is the one-burn alternative to chaining two
    ``subtitles=`` filters; both produce the same picture.
    """
    docs = [d for d in documents if d and d.strip()]
    if not docs:
        raise ValueError("merge_ass needs at least one ASS document")

    script_info: List[str] = []
    styles: List[str] = []
    seen_styles = set()
    events: List[str] = []

    for index, doc in enumerate(docs):
        section = ""
        for raw_line in doc.splitlines():
            line = raw_line.strip()
            if line.startswith("[") and line.endswith("]"):
                section = line.lower()
                continue
            if not line or line.startswith(";"):
                continue
            if section == "[script info]" and index == 0:
                script_info.append(line)
            elif section == "[v4+ styles]" and line.startswith("Style:"):
                match = _STYLE_NAME_RE.match(line)
                name = match.group(1).strip() if match else line
                if name not in seen_styles:
                    seen_styles.add(name)
                    styles.append(line)
            elif section == "[events]" and line.startswith("Dialogue:"):
                events.append(line)

    if not script_info:
        script_info = ["ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920"]

    lines = (
        ["[Script Info]"] + script_info + [
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
        ] + styles + [
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
            "MarginV, Effect, Text",
        ] + events
    )
    return "\n".join(lines) + "\n"
