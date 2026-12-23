"""Reference-reel output style (LosPollosTV clip forwarded 2026-12-23).

Measured from the reference (720x1280, 57.3s, 30fps), then flipped per
Tanishq's instruction: the reference stacks facecam over gameplay; ours
stacks gameplay/clip over facecam. Everything else mirrors it:

- Canvas 9:16. Two stacked panels, each ~44.9% of canvas height
  (575/1280), separated by a solid black brand bar ~4.3% (55/1280),
  with a ~5.5% black strip left at the very bottom (platform UI zone).
- Brand bar: platform wordmark left in the platform colour, channel
  URL centred in white bold uppercase (reference: green "KICK" +
  "KICK.COM/LOSPOLLOSTV").
- Captions: ONE word at a time, uppercase, extra-bold white sans,
  thick black outline, centred horizontally at the seam between the
  panels, inside the facecam panel's edge nearest the seam (reference:
  bottom edge of the top facecam panel; flipped: top edge of the
  bottom facecam panel). No highlight colour -- the word simply
  replaces the previous word, timed to speech, with a small pop-in.
- Hook/title: white rounded bubble, black sentence-case text, shown
  for the first seconds over the content panel (reference: just under
  the brand bar; flipped: top of the gameplay panel, clear of the
  caption seam).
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
source frame), or "none". With "none" (no facecam in source) the
bottom panel falls back to a blurred, darkened fill of the gameplay
so the geometry/captions stay identical; callers should surface that
fallback in their report. There is no ML face detection dependency:
corner presets + explicit crop are the honest, predictable version.
"""
from __future__ import annotations

# Fractions of canvas height, measured on the 720x1280 reference.
PANEL_RATIO = 575 / 1280      # each stacked panel
BAR_RATIO = 55 / 1280         # black brand bar between panels
# Remainder (~5.5%) is the bottom black strip.

PLATFORM_BRAND = {
    # platform -> (wordmark, ASS colour &HAABBGGRR, url template)
    "kick": ("KICK", "&H0000FF53", "KICK.COM/{handle}"),        # kick green
    "twitch": ("TWITCH", "&H00FF7D91", "TWITCH.TV/{handle}"),   # twitch purple
    "youtube": ("YOUTUBE", "&H000000FF", "YOUTUBE.COM/@{handle}"),
}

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
    """(panel_h, bar_h, bottom_strip_h) for a canvas height, even numbers."""
    panel = int(round(height * PANEL_RATIO)) // 2 * 2
    bar = int(round(height * BAR_RATIO)) // 2 * 2
    strip = height - 2 * panel - bar
    return panel, bar, strip


def split_filter(width: int = 1080, height: int = 1920,
                 facecam=DEFAULT_FACECAM) -> str:
    """FFmpeg filtergraph: gameplay panel / black bar / facecam panel.

    Gameplay is the full source frame scaled to fill the top panel
    (centre-crop, like the reference's content panel). The facecam
    corner crop fills the bottom panel the same way. With no facecam
    the bottom panel is blurred darkened gameplay fill.
    """
    panel, bar, strip = layout_heights(height)
    crop = parse_facecam(facecam)
    if crop is None:
        face = (f"[face_src]scale={width}:{panel}:force_original_aspect_ratio=increase,"
                f"crop={width}:{panel},gblur=sigma=28,eq=brightness=-0.18[face]")
    else:
        x, y, w, h = crop
        face = (f"[face_src]crop=iw*{w:.4f}:ih*{h:.4f}:iw*{x:.4f}:ih*{y:.4f},"
                f"scale={width}:{panel}:force_original_aspect_ratio=increase,"
                f"crop={width}:{panel}[face]")
    return (
        f"split=3[game_src][face_src][bar_src];"
        f"[game_src]scale={width}:{panel}:force_original_aspect_ratio=increase,"
        f"crop={width}:{panel}[game];"
        f"{face};"
        f"[bar_src]scale={width}:{bar + strip},"
        f"drawbox=x=0:y=0:w={width}:h={bar + strip}:color=black:t=fill,"
        f"split=2[bar_full][strip_full];"
        f"[bar_full]crop={width}:{bar}:0:0[bar];"
        f"[strip_full]crop={width}:{strip}:0:{bar}[strip];"
        f"[game][bar][face][strip]vstack=inputs=4,setsar=1"
    )


def brand_ass(platform: str = "", streamer: str = "",
              width: int = 1080, height: int = 1920,
              duration: float = 3600.0) -> str:
    """ASS overlay for the black brand bar (wordmark + channel URL)."""
    panel, bar, _strip = layout_heights(height)
    key = str(platform or "").strip().lower()
    wordmark, colour, url_tpl = PLATFORM_BRAND.get(
        key, ((key.upper() or "STREAM"), "&H00FFFFFF", "{handle}"))
    handle = str(streamer or "").strip().lstrip("@")
    url = url_tpl.format(handle=handle.upper()) if handle else ""
    bar_mid_y = panel + bar // 2
    word_size = max(20, round(bar * 0.72))
    url_size = max(16, round(bar * 0.42))
    lines = [
        "[Script Info]", "Title: Brand bar", "ScriptType: v4.00+",
        f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 2",
        "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Brand,Arial,{word_size},{colour},{colour},&H00000000,"
        f"&H00000000,-1,0,0,0,100,100,0,0,1,0,0,4,36,36,0,1",
        f"Style: BrandUrl,Arial,{url_size},&H00FFFFFF,&H00FFFFFF,"
        f"&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,5,36,36,0,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text",
        f"Dialogue: 0,0:00:00.00,{_ass_time(duration)},Brand,,0,0,0,,"
        f"{{\\an4\\pos({round(width*0.045)},{bar_mid_y})}}{wordmark}",
    ]
    if url:
        lines.append(
            f"Dialogue: 0,0:00:00.00,{_ass_time(duration)},BrandUrl,,0,0,0,,"
            f"{{\\an5\\pos({round(width*0.62)},{bar_mid_y})}}{url}")
    return "\n".join(lines) + "\n"


def hook_bubble_ass(hook_text: str, width: int = 1080, height: int = 1920,
                    show_seconds: float = 4.0) -> str:
    """White bubble hook title over the top of the gameplay panel.

    Reference: white rounded rectangle, black sentence-case text, two
    lines, first seconds only. ASS opaque-box (BorderStyle 3) is the
    closest burn-in equivalent; corners are square, not rounded.
    """
    text = " ".join(str(hook_text or "").split())
    if not text:
        return ""
    # Wrap to ~26 chars/line, max 2 lines, like the reference bubble.
    words, lines_out, cur = text.split(), [], ""
    for word in words:
        if len(cur) + len(word) + 1 > 26 and cur:
            lines_out.append(cur); cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines_out.append(cur)
    rendered = "\\N".join(lines_out[:2])
    font_size = max(24, round(width * 0.046))
    return "\n".join([
        "[Script Info]", "Title: Hook bubble", "ScriptType: v4.00+",
        f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 2",
        "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Hook,Arial,{font_size},&H00000000,&H00000000,&H00FFFFFF,"
        f"&H00FFFFFF,0,0,0,0,100,100,0,0,3,18,0,7,54,54,54,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text",
        f"Dialogue: 0,0:00:00.00,{_ass_time(show_seconds)},Hook,,0,0,0,,"
        f"{{\\an7\\pos({round(width*0.05)},{round(height*0.028)})}}{rendered}",
    ]) + "\n"


def _ass_time(seconds: float) -> str:
    total_cs = int(round(max(0.0, seconds) * 100))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"
