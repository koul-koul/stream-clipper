from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import List, Dict, Any

from .detect_spikes import SpikeWindow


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
    mode: str = "blur",
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """Cut [start, end] from video_path and encode a 9:16 H.264/AAC Instagram Reel."""
    ffmpeg = require_binary("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, end - start)

    if mode == "crop":
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1"
        )
    else:
        # Clean vertical layout: blurred full-frame background + sharp centered stream
        vf = (
            f"split=2[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},gblur=sigma=24,eq=brightness=-0.12[bg_blur];"
            f"[fg]scale={width}:-2:force_original_aspect_ratio=decrease[fg_scaled];"
            f"[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )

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
    mode: str = "blur",
    default_hashtags: str = "#clips #highlights",
) -> Path:
    """Cut all detected spike windows into vertical Reels and write clips/queue.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    queue: List[Dict[str, Any]] = []

    for window in windows:
        out_file = output_dir / f"{window.id}.mp4"
        cut_vertical_reel(
            video_path=video_path,
            output_path=out_file,
            start=window.clip_start,
            end=window.clip_end,
            mode=mode,
        )
        caption = (
            f"Hype moment at {int(window.peak_time // 60)}:{int(window.peak_time % 60):02d} "
            f"({window.multiplier}x chat spike!) {default_hashtags}"
        ).strip()
        queue.append(
            {
                **window.to_dict(),
                "source_video": str(video_path),
                "clip_file": str(out_file),
                "filename": out_file.name,
                "caption": caption,
                "status": "pending_review",
            }
        )

    queue_path = output_dir / "queue.json"
    queue_path.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return queue_path
