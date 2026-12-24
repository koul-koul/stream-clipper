from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import List, Dict, Any

from .detect_spikes import SpikeWindow
from .post_caption import generate_post_caption

from .reference_style import (
    decide_layout, fullscreen_filter, hook_title_ass, parse_facecam,
    split_filter,
)

try:
    from .captions import (
        DEFAULT_HIGHLIGHT_COLOUR, build_ass, ensure_word_timings,
        normalise_highlight_colour, slice_cues, write_srt, write_vtt,
    )
    from .motion import build_motion_ass, merge_ass, progress_bar_filter, punch_in_filter
except ImportError:  # captions/motion optional at import time
    build_ass = slice_cues = write_srt = write_vtt = None  # type: ignore
    ensure_word_timings = None  # type: ignore
    DEFAULT_HIGHLIGHT_COLOUR = "#FFD700"  # type: ignore
    normalise_highlight_colour = lambda v: DEFAULT_HIGHLIGHT_COLOUR  # type: ignore
    build_motion_ass = merge_ass = progress_bar_filter = punch_in_filter = None  # type: ignore


def require_binary(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"Required binary '{name}' not found on PATH.")
    return found


def get_video_duration(video_path: Path) -> float:
    ffprobe = require_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return float(res.stdout.strip())


def cut_vertical_reel(
    video_path: Path,
    output_path: Path,
    start: float,
    end: float,
    mode: str = "auto",
    facecam: str = "bottom-left",
    width: int = 1080,
    height: int = 1920,
    extra_filters: list | None = None,
    ass_path: Path | None = None,
    category: str | None = None,
    categories: list | None = None,
    source_title: str = "",
    source_kind: str | None = None,
    layout_hint: str | None = None,
) -> Path:
    """Cut [start, end] from video_path and encode a 9:16 H.264/AAC Reel.

    ``mode="auto"`` (default) resolves via
    :func:`src.reference_style.decide_layout`: split only for a corner
    facecam over gameplay, otherwise a single full-screen frame.
    ``fullscreen``/``split``/``blur``/``crop`` are manual overrides.
    """
    ffmpeg = require_binary("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, end - start)
    mode = decide_layout(mode, facecam, category=category,
                         categories=categories, title=source_title,
                         source_kind=source_kind,
                         layout_hint=layout_hint).layout

    if mode == "fullscreen":
        # Single full-screen frame, subject centred: no partition,
        # no blur bands (IRL / no-facecam sources).
        vf = fullscreen_filter(width, height)
    elif mode == "split":
        # Reference style, flipped: gameplay panel directly over the
        # facecam panel, equal halves, no brand bar (reference_style.py).
        vf = split_filter(width, height, facecam)
    elif mode == "crop":
        vf = fullscreen_filter(width, height)
    else:  # blur
        # Clean vertical layout: blurred full-frame background + sharp centered stream
        vf = (
            f"split=2[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},gblur=sigma=24,eq=brightness=-0.12[bg_blur];"
            f"[fg]scale={width}:-2:force_original_aspect_ratio=decrease[fg_scaled];"
            f"[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )

    # Motion/caption chain after layout: punch-in -> progress -> ASS burn-in.
    chain = [vf]
    for frag in (extra_filters or []):
        if frag:
            chain.append(frag)
    if ass_path is not None:
        escaped = str(ass_path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        chain.append(f"subtitles='{escaped}'")
    vf = ",".join(chain)

    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{start:.2f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.2f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return output_path


def build_review_queue(
    video_path: Path,
    windows: List[SpikeWindow],
    output_dir: Path,
    mode: str = "auto",
    facecam: str = "bottom-left",
    category: str | None = None,
    categories: list | None = None,
    source_kind: str | None = None,
    layout_hint: str | None = None,
    default_hashtags: str = "#clips #highlights",
    fused_by_id: Dict[str, Dict[str, Any]] | None = None,
    caption_cues: list | None = None,
    captions_status: str = "none",
    caption_style: str = "bold",
    caption_highlight: bool = True,
    caption_highlight_color: str = DEFAULT_HIGHLIGHT_COLOUR,
    motion: str = "off",
    source_title: str = "",
    streamer: str = "",
    platform: str = "",
    retention_by_id: Dict[str, Dict[str, Any]] | None = None,
    caption_word_timing_model: str = "base",
    allow_estimated_caption_timings: bool = True,
) -> Path:
    """Cut all detected spike windows into vertical Reels and write clips/queue.json.

    Optional integration (web UI): fused_by_id carries fusion tier/signals/
    scores per window id; caption_cues are full-VOD speech cues sliced per
    clip and burned in with word highlighting, plus .srt/.vtt sidecars;
    motion is off|subtle|bold (hook card, spike badge, progress bar,
    punch-in zoom). Word-by-word karaoke captions are on by default:
    the currently-spoken word is highlighted amber-yellow
    (``caption_highlight_color="#FFD700"``; hex or named preset,
    invalid values fall back to yellow) and
    ``caption_highlight=False`` turns the highlight off (plain
    phrases, no karaoke tags). Retention/topic fields in
    ``retention_by_id`` pass through to the queue unchanged, including
    additive fields added later. Layout: ``mode="auto"`` resolves
    split-vs-fullscreen via decide_layout (facecam/category/title
    hints); each queue entry records ``layout_mode`` /
    ``resolved_layout``, ``layout_requested`` and ``layout_reason``.
    """
    caption_highlight_color = normalise_highlight_colour(caption_highlight_color)
    # Karaoke sync guard: cues without word timings (platform SRT/VTT)
    # must get REAL Whisper word timestamps from the source audio --
    # proportional estimation drifts out of sync (sample v3). Only
    # cues overlapping a selected window are transcribed; estimation
    # remains an explicit, queue-reported last resort.
    timing_report: Dict[str, Any] = {"word_timings_source": "none",
                                     "estimated_cue_count": 0,
                                     "warning": None}
    if caption_cues and caption_highlight and ensure_word_timings is not None:
        overlapping = [c for c in caption_cues if any(
            c.end > w.clip_start and c.start < w.clip_end for w in windows)]
        if overlapping:
            ensured, timing_report = ensure_word_timings(
                overlapping, video_path,
                model_size=caption_word_timing_model,
                allow_estimated_fallback=allow_estimated_caption_timings)
            # ensure_word_timings may REPLACE untimed cues with measured
            # Whisper cues (different count/order): swap the whole
            # overlapping set, keep non-overlapping cues untouched.
            overlapping_ids = {id(c) for c in overlapping}
            caption_cues = ensured + [c for c in caption_cues
                                      if id(c) not in overlapping_ids]
    decision = decide_layout(mode, facecam, category=category,
                             categories=categories, title=source_title,
                             source_kind=source_kind,
                             layout_hint=layout_hint)
    resolved_mode = decision.layout
    output_dir.mkdir(parents=True, exist_ok=True)
    queue: List[Dict[str, Any]] = []

    for window in windows:
        out_file = output_dir / f"{window.id}.mp4"
        fused = (fused_by_id or {}).get(window.id, {})
        retention = (retention_by_id or {}).get(window.id, {})
        duration = max(1.0, window.clip_end - window.clip_start)
        peak_offset = max(0.0, window.peak_time - window.clip_start)
        extra_filters: list = []
        ass_docs: list = []
        clip_cues: list = []
        if caption_cues and slice_cues is not None:
            clip_cues = slice_cues(caption_cues, window.clip_start, window.clip_end)
            if clip_cues:
                ass_docs.append(build_ass(
                    clip_cues, style=caption_style,
                    highlight_words=bool(caption_highlight),
                    highlight_color=caption_highlight_color,
                    # Estimation only when ensure_word_timings already
                    # reported it as the explicit fallback above.
                    allow_estimated_timings=bool(
                        timing_report.get("estimated_cue_count"))))
        if resolved_mode in ("split", "fullscreen"):
            # Coloured hook/topic title: just above the seam when
            # split, upper third when fullscreen (no seam there).
            hook = str(retention.get("hook_text") or "").strip()
            if hook:
                ass_docs.append(hook_title_ass(hook, layout=resolved_mode))
        if motion in ("subtle", "bold") and build_motion_ass is not None:
            label = fused.get("priority_label") or (
                "Transcript moment"
                if getattr(window, "source", "chat") == "transcript"
                else "Chat spike")
            ass_docs.append(build_motion_ass(
                peak_offset, duration,
                spike_label=f"{window.multiplier}x {label.lower()}!",
                intensity=motion, spike_score=window.multiplier,
                hook_text=str(retention.get("hook_text") or "")))
            for frag in (punch_in_filter(peak_offset, duration, 1080, 1920, motion),
                         progress_bar_filter(duration, 1080, 1920, motion)):
                if frag:
                    extra_filters.append(frag)
        ass_path = None
        if ass_docs:
            ass_path = output_dir / f"{window.id}.ass"
            ass_path.write_text(merge_ass(*ass_docs), encoding="utf-8")
        cut_vertical_reel(
            video_path=video_path,
            output_path=out_file,
            start=window.clip_start,
            end=window.clip_end,
            mode=resolved_mode,
            facecam=facecam,
            extra_filters=extra_filters,
            ass_path=ass_path,
        )
        srt_name = vtt_name = None
        if clip_cues:
            srt_name = f"{window.id}.srt"; vtt_name = f"{window.id}.vtt"
            (output_dir / srt_name).write_text(write_srt(clip_cues), encoding="utf-8")
            (output_dir / vtt_name).write_text(write_vtt(clip_cues), encoding="utf-8")
        # Instagram post caption + ranked hooks (src/post_caption.py):
        # generated locally from transcript/chat/signals, humanized, draft
        # only. `caption` stays the ready-to-post text the publisher uses.
        post = generate_post_caption(
            transcript=" ".join(c.text for c in clip_cues),
            sample_messages=list(getattr(window, "sample_messages", []) or []),
            tier=fused.get("tier"),
            signals=fused.get("signals"),
            multiplier=window.multiplier,
            peak_time=window.peak_time,
            source_title=source_title,
            streamer=streamer,
            platform=platform,
            default_hashtags=default_hashtags,
            hook_text=str(retention.get("hook_text") or ""),
            topic_label=str(retention.get("topic_label") or ""),
        )
        caption = post["caption"]
        hook_text = str(retention.get("hook_text") or "").strip()
        if hook_text and hook_text not in post.get("hooks", []):
            post = {**post, "hooks": [hook_text] + list(post.get("hooks", []))[:2]}
        queue.append(
            {
                **window.to_dict(),
                "source_video": str(video_path),
                "clip_file": str(out_file),
                "filename": out_file.name,
                "caption": caption,
                "hooks": post["hooks"],
                "hashtags": post["hashtags"],
                "post_caption": post,
                "status": "pending_review",
                **{k: fused[k] for k in
                   ("signals", "tier", "priority_label", "chat_score",
                    "volume_score", "combined_score", "audio_peak_time")
                   if k in fused},
                "source": fused.get("source", getattr(window, "source", "chat")),
                "captions_status": captions_status if clip_cues else "none",
                "caption_word_timings_source": (
                    timing_report.get("word_timings_source")
                    if clip_cues else "none"),
                "caption_timing_warning": (
                    timing_report.get("warning") if clip_cues else None),
                "caption_highlight": bool(caption_highlight),
                "caption_highlight_color": caption_highlight_color,
                "srt_filename": srt_name,
                "vtt_filename": vtt_name,
                "motion": motion,
                "layout_mode": resolved_mode,
                "resolved_layout": resolved_mode,
                "layout_requested": decision.requested,
                "layout_reason": decision.reason,
                "facecam": (facecam if parse_facecam(facecam)
                            else "none (blurred fill fallback)"
                            if resolved_mode == "split" else "none"),
                "caption_style": caption_style,
                "duration": round(duration, 2),
                # All retention fields pass through unchanged, including
                # additive topic/context fields (topic_label,
                # context_reason, ...) -- no whitelist to fall behind.
                **retention,
                # Any extra fused fields likewise, without overwriting.
                **{k: v for k, v in fused.items()
                   if k not in ("id", "peak_time", "clip_start", "clip_end",
                                "source")},
                # Layout truth last: spreads above must not overwrite it.
                "layout_mode": resolved_mode,
                "resolved_layout": resolved_mode,
                "layout_requested": decision.requested,
                "layout_reason": decision.reason,
                "volume_score": 0.0,
            }
        )

    queue_path = output_dir / "queue.json"
    queue_path.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return queue_path
