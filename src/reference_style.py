"""Reference-reel output style (LosPollosTV clip forwarded 2026-12-23).

Measured from the reference (720x1280, 57.3s, 30fps), then flipped per
Tanishq's instruction: the reference stacks facecam over gameplay; ours
stacks gameplay/clip over facecam. Everything else mirrors it:

- Canvas 9:16. Two stacked panels meeting directly at the centre
  seam, each exactly half the canvas height (960px at 1080x1920).
  Tanishq removed the reference's black brand bar (platform wordmark
  + channel handle) and the bottom strip on 2026-12-23; the freed
  height is split evenly between the two panels, so the reel is a
  clean two-panel fill with no black bands.
- Captions: unchanged -- existing yellow word-by-word karaoke
  (Tanishq cancelled the subtitle restyle, 2026-12-23).
- Hook/title: the clip's topic line, horizontally centred just
  above the centre seam (bottom of the gameplay panel, never on the
  creator's face), shown for the first ~4 seconds. Vivid yellow bold
  display type -- a different face from the Arial karaoke subtitles
  but the same punchy feel -- with a heavy black outline/shadow so
  it reads over any gameplay (Tanishq, 2026-12-23; replaces the
  reference's white bubble).
- Cutting: hard jump cuts between beats, silences/pauses kept only
  where they are the reaction; no transitions, no progress bar, no
  spike badges. Occasional meme/brand sticker pop-ins are editorial,
  not automated here.
- Solo-facecam beats in the reference centre the facecam panel with
  heavily blurred fill above/below; the split layout here keeps the
  same panel geometry so clips do not change shape mid-reel.

Facecam source: stream VODs carry the facecam as a corner overlay.
``facecam`` accepts a corner preset ("bottom-left" default -- the
common Twitch layout and Zy0xxx's), "bottom-right", "top-left",
"top-right", an explicit fractional crop "x:y:w:h" (fractions of the
source frame), or "none".

Layout modes (Tanishq, 2026-12-24): ``auto`` (default) uses the split
ONLY when a corner facecam over gameplay actually exists. With no
facecam (``facecam="none"``) or a full-screen IRL / Just Chatting /
no-game source, auto resolves to a single full-screen 1080x1920
centre crop -- no partition, no blur bands. ``fullscreen`` is the
manual override for that; ``split``/``blur``/``crop`` remain manual
overrides too (manual ``split`` + ``facecam="none"`` keeps the old
blurred-fill bottom panel). :func:`decide_layout` is the heuristic;
there is no ML face detection dependency: explicit facecam setting +
category/title/source-kind hints are the honest, predictable version.
"""
from __future__ import annotations

import re
from typing import NamedTuple, Optional, Sequence, Tuple, Union

# Each panel is exactly half the canvas: the reference's brand bar
# and bottom strip were removed and their height given to the panels.
PANEL_RATIO = 0.5

# Hook/title styling: vivid yellow (#FFD700, ASS &HAABBGGRR) in a bold
# display face distinct from the subtitles' Arial, heavy black
# outline + shadow for readability over gameplay.
HOOK_FONT = "Noto Sans Display"
HOOK_COLOUR = "&H0000D7FF"        # #FFD700 vivid yellow
HOOK_OUTLINE_COLOUR = "&H00000000"  # black

# Corner facecam presets as fractional (x, y, w, h) of the source frame.
# Typical overlays are ~25% wide, 16:9-ish; height follows the panel
# crop below, so h is generous and centre-cropped to the panel ratio.
FACECAM_PRESETS = {
    "bottom-left": (0.0, 0.72, 0.25, 0.28),
    "bottom-right": (0.75, 0.72, 0.25, 0.28),
    "top-left": (0.0, 0.0, 0.25, 0.28),
    "top-right": (0.75, 0.0, 0.25, 0.28),
}
DEFAULT_FACECAM = "bottom-left"


def parse_facecam(value):
    """Return fractional (x,y,w,h) crop, or None for no facecam.

    Accepts a preset name, "none"/""/None, or "x:y:w:h" fractions.
    Invalid values fall back to the default preset rather than
    failing the render.
    """
    if value is None:
        return FACECAM_PRESETS[DEFAULT_FACECAM]
    text = str(value).strip().lower()
    if text in ("none", "off", "no", ""):
        return None
    if text in FACECAM_PRESETS:
        return FACECAM_PRESETS[text]
    parts = text.replace(",", ":").split(":")
    if len(parts) == 4:
        try:
            x, y, w, h = (float(p) for p in parts)
        except ValueError:
            return FACECAM_PRESETS[DEFAULT_FACECAM]
        if 0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 - x and 0 < h <= 1 - y:
            return (x, y, w, h)
    return FACECAM_PRESETS[DEFAULT_FACECAM]


def layout_heights(height: int):
    """(gameplay_h, face_h) for a canvas height: equal halves, even.

    The panels meet at the centre seam with no bar or strip between
    or below them, so the two heights always sum to ``height``.
    """
    top = (height // 2) // 2 * 2
    return top, height - top


def split_filter(width: int = 1080, height: int = 1920,
                 facecam=DEFAULT_FACECAM) -> str:
    """FFmpeg filtergraph: gameplay panel directly over facecam panel.

    Gameplay is the full source frame scaled to fill the top half
    (centre-crop, like the reference's content panel). The facecam
    corner crop fills the bottom half the same way. With no facecam
    the bottom panel is blurred darkened gameplay fill.
    """
    top, bottom = layout_heights(height)
    crop = parse_facecam(facecam)
    if crop is None:
        face = (f"[face_src]scale={width}:{bottom}:force_original_aspect_ratio=increase,"
                f"crop={width}:{bottom},gblur=sigma=28,eq=brightness=-0.18[face]")
    else:
        x, y, w, h = crop
        face = (f"[face_src]crop=iw*{w:.4f}:ih*{h:.4f}:iw*{x:.4f}:ih*{y:.4f},"
                f"scale={width}:{bottom}:force_original_aspect_ratio=increase,"
                f"crop={width}:{bottom}[face]")
    return (
        f"split=2[game_src][face_src];"
        f"[game_src]scale={width}:{top}:force_original_aspect_ratio=increase,"
        f"crop={width}:{top}[game];"
        f"{face};"
        f"[game][face]vstack=inputs=2,setsar=1"
    )


LAYOUT_MODES = ("auto", "fullscreen", "split", "blur", "crop")
_MODE_ALIASES = {"full-screen": "fullscreen", "full_screen": "fullscreen",
                 "full": "fullscreen"}

# Category / source-kind hints that mean there is no gameplay panel to
# stack a corner facecam over: the streamer already fills the frame.
_NO_GAME_HINTS = (
    "irl", "just chatting", "chatting", "travel & outdoors",
    "travel and outdoors", "travel & events", "people & blogs",
    "podcast", "talk show", "no game",
    "no-game", "non-gaming", "not gaming", "lifestyle", "vlog",
    "full screen", "fullscreen", "full-screen", "facecam only",
    "face cam only", "solo cam", "solo-cam",
)
_GAME_HINTS = ("gameplay", "gaming", "games", "game", "corner facecam",
               "corner-facecam", "facecam overlay")


class LayoutDecision(NamedTuple):
    """Resolved layout + why (recorded in queue/job metadata)."""

    layout: str          # fullscreen | split | blur | crop
    reason: str
    requested: str = "auto"

    @property
    def mode(self) -> str:  # alias: callers historically say "mode"
        return self.layout


def normalise_mode(mode) -> str:
    text = str(mode or "auto").strip().lower()
    return _MODE_ALIASES.get(text, text)


def _hint_text(*values) -> str:
    parts = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            parts.extend(str(v) for v in value)
        else:
            parts.append(str(value))
    return " | ".join(parts).strip().lower()


def decide_layout(mode: str = "auto", facecam=DEFAULT_FACECAM,
                  category: Optional[str] = None,
                  categories: Optional[Sequence[str]] = None,
                  title: Optional[str] = None,
                  source_kind: Optional[str] = None,
                  layout_hint: Optional[str] = None) -> LayoutDecision:
    """Resolve ``auto`` to split/fullscreen; manual modes pass through.

    Auto rules, in order: explicit ``facecam="none"`` -> fullscreen;
    IRL / Just Chatting / no-game category, source-kind or layout hint
    -> fullscreen; a corner facecam preset/crop (the default) over
    gameplay -> split. Title is only a weak hint: an explicit IRL /
    Just Chatting / no-game phrase in it counts, nothing else does.
    """
    requested = normalise_mode(mode)
    if requested not in LAYOUT_MODES:
        raise ValueError(
            f"layout mode must be one of {', '.join(LAYOUT_MODES)}; "
            f"got {mode!r}")
    if requested != "auto":
        return LayoutDecision(requested, f"manual override: {requested}",
                              requested)
    face_text = "" if facecam is None else str(facecam).strip().lower()
    if face_text in ("none", "off", "no", "") and facecam is not None:
        return LayoutDecision(
            "fullscreen",
            "auto: no facecam (facecam=none), single full-screen frame",
            requested)
    strong = _hint_text(category, categories, source_kind, layout_hint)
    for hint in _NO_GAME_HINTS:
        if re.search(r"(?<![a-z])" + re.escape(hint) + r"(?![a-z])", strong):
            return LayoutDecision(
                "fullscreen",
                f"auto: IRL/no-game source ({hint!r} hint), "
                "single full-screen frame", requested)
    title_text = _hint_text(title)
    for hint in ("irl", "just chatting", "no game", "no-game"):
        if re.search(r"(?<![a-z])" + re.escape(hint) + r"(?![a-z])",
                     title_text):
            return LayoutDecision(
                "fullscreen",
                f"auto: IRL/no-game title hint ({hint!r}), "
                "single full-screen frame", requested)
    if any(hint in strong for hint in _GAME_HINTS):
        return LayoutDecision(
            "split",
            "auto: corner facecam over gameplay (gameplay hint)",
            requested)
    return LayoutDecision(
        "split",
        "auto: corner facecam over gameplay "
        f"({face_text or DEFAULT_FACECAM})", requested)


def fullscreen_filter(width: int = 1080, height: int = 1920) -> str:
    """Single full-screen 9:16 frame: scale-to-fill + centre crop.

    Subject stays centred; no vstack partition and no blur bands --
    for IRL / no-facecam sources that already fill the frame.
    """
    return (f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1")



def hook_title_ass(hook_text: str, width: int = 1080, height: int = 1920,
                   show_seconds: float = 4.0, layout: str = "split") -> str:
    """Coloured hook/topic title, positioned for the resolved layout.

    Split: horizontally centred, bottom-anchored a small margin above
    the boundary between the gameplay (top) and face (bottom) panels,
    so it sits on the gameplay and never covers the creator's face.
    Fullscreen (and blur/crop): upper third of the single frame, well
    above the captions -- there is no seam to sit on.
    Bold display face (different from the subtitles' Arial, similar
    punchy feel) in vivid yellow with a heavy black outline and shadow.
    Shown for the first ``show_seconds`` only; wraps to at most two
    balanced lines.
    """
    text = " ".join(str(hook_text or "").split())
    if not text:
        return ""
    # Balanced wrap: one line if short, else split near the middle so
    # both lines are similar width (centred title, not a left rag).
    words = text.split()
    if len(text) <= 24 or len(words) == 1:
        rendered = text
    else:
        best, best_diff = 1, None
        for i in range(1, len(words)):
            diff = abs(len(" ".join(words[:i])) - len(" ".join(words[i:])))
            if best_diff is None or diff < best_diff:
                best, best_diff = i, diff
        rendered = " ".join(words[:best]) + "\\N" + " ".join(words[best:])
    font_size = max(28, round(width * 0.058))       # ~63px at 1080 wide
    outline = max(3.0, width * 0.0075)              # ~8px heavy outline
    shadow = max(2.0, width * 0.0037)               # ~4px
    if normalise_mode(layout) == "split":
        seam_y = layout_heights(height)[0]
        # Bottom-anchor just above the seam: clear of the face panel,
        # close enough to read as sitting on the boundary.
        pos_y = seam_y - max(16, round(height * 0.014))
    else:
        # Fullscreen: upper third, above the caption zone.
        pos_y = round(height * 0.30)
    return "\n".join([
        "[Script Info]", "Title: Hook title", "ScriptType: v4.00+",
        f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 2",
        "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Hook,{HOOK_FONT},{font_size},{HOOK_COLOUR},{HOOK_COLOUR},"
        f"{HOOK_OUTLINE_COLOUR},&H64000000,-1,0,0,0,100,100,0,0,1,"
        f"{outline:.1f},{shadow:.1f},2,48,48,0,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text",
        f"Dialogue: 0,0:00:00.00,{_ass_time(show_seconds)},Hook,,0,0,0,,"
        f"{{\\an2\\pos({width // 2},{pos_y})}}{rendered}",
    ]) + "\n"


def _ass_time(seconds: float) -> str:
    total_cs = int(round(max(0.0, seconds) * 100))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"
