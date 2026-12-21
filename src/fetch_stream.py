from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from .detect_spikes import ChatMessage, SpikeWindow


def _find_yt_dlp() -> List[str]:
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    return [sys.executable, "-m", "yt_dlp"]


def is_youtube_url(url: str) -> bool:
    return bool(re.search(r"(youtube\.com|youtu\.be)", url, re.IGNORECASE))


def is_twitch_url(url: str) -> bool:
    return bool(re.search(r"twitch\.tv", url, re.IGNORECASE))


def download_stream_and_chat(
    url: str,
    work_dir: Path,
    max_height: int = 720,
) -> Tuple[Path, Optional[Path]]:
    """Download a permitted YouTube/Twitch VOD and its chat replay when available.

    Returns (video_path, chat_path_or_none).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous downloads inside this job folder? Keep unique basename via yt-dlp id.
    output_template = str(work_dir / "%(id)s.%(ext)s")

    cmd = [
        *_find_yt_dlp(),
        "-f",
        f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/b[height<={max_height}][ext=mp4]/b[height<={max_height}]/b",
        "--merge-output-format",
        "mp4",
        "--no-playlist",
        "--output",
        output_template,
    ]

    if is_youtube_url(url):
        cmd.extend(["--write-subs", "--sub-langs", "live_chat", "--sub-format", "json"])

    cmd.append(url)
    subprocess.run(cmd, check=True)

    videos = sorted(
        [p for p in work_dir.glob("*.mp4")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not videos:
        raise RuntimeError(f"yt-dlp did not produce an MP4 file in {work_dir}")
    video_path = videos[0]

    chat_candidates = sorted(
        [p for p in work_dir.glob(f"{video_path.stem}*.live_chat.json")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if chat_candidates:
        return video_path, chat_candidates[0]

    # Optional Twitch chat fetch via chat-downloader if installed
    if is_twitch_url(url):
        chat_out = work_dir / f"{video_path.stem}.twitch_chat.json"
        if shutil.which("chat_downloader"):
            try:
                subprocess.run(
                    ["chat_downloader", url, "--output", str(chat_out)],
                    check=True,
                )
                if chat_out.exists():
                    return video_path, chat_out
            except subprocess.CalledProcessError:
                pass

    return video_path, None


def parse_youtube_live_chat(path: Path) -> List[ChatMessage]:
    """Parse yt-dlp's YouTube live_chat.json (newline-delimited JSON)."""
    messages: List[ChatMessage] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            action = obj.get("replayChatItemAction") or {}
            offset_ms_raw = action.get("videoOffsetTimeMsec")
            if offset_ms_raw is None:
                continue
            try:
                offset_sec = float(offset_ms_raw) / 1000.0
            except (TypeError, ValueError):
                continue

            if offset_sec < 0:
                continue

            for sub_action in action.get("actions") or []:
                item = (
                    (sub_action.get("addChatItemAction") or {})
                    .get("item", {})
                    .get("liveChatTextMessageRenderer")
                )
                if not item:
                    continue
                author = str((item.get("authorName") or {}).get("simpleText", "viewer"))
                runs = (item.get("message") or {}).get("runs") or []
                text = "".join(
                    str(r.get("text", "")) if "text" in r else str((r.get("emoji") or {}).get("shortcuts", [""])[0])
                    for r in runs
                    if isinstance(r, dict)
                ).strip()
                if text:
                    messages.append(ChatMessage(time=offset_sec, user=author, message=text))

    messages.sort(key=lambda m: m.time)
    return messages


def detect_audio_energy_spikes(
    video_path: Path,
    before_seconds: float = 10.0,
    after_seconds: float = 10.0,
    bucket_seconds: float = 2.0,
    top_n: int = 5,
    cooldown_seconds: float = 25.0,
    video_duration: Optional[float] = None,
) -> List[SpikeWindow]:
    """Fallback hype detector when a VOD has no chat replay.

    Uses FFmpeg astats per short window to pick the loudest audio energy bursts
    (cheering, yelling, big moments).
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Required binary 'ffmpeg' not found on PATH.")

    # Extract 1-second RMS levels via FFmpeg metadata filter
    cmd = [
        ffmpeg,
        "-i",
        str(video_path),
        "-af",
        "astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    combined = proc.stdout + "\n" + proc.stderr

    pts_times: List[Tuple[float, float]] = []
    current_t: Optional[float] = None
    for line in combined.splitlines():
        m_pts = re.search(r"pts_time:([0-9.]+)", line)
        if m_pts:
            current_t = float(m_pts.group(1))
            continue
        m_rms = re.search(r"RMS_level=(-?[0-9.]+)", line)
        if m_rms and current_t is not None:
            rms_db = float(m_rms.group(1))
            if rms_db > -90.0:
                pts_times.append((current_t, rms_db))
            current_t = None

    if not pts_times:
        return []

    # Bucket RMS dB values into bucket_seconds windows (max dB per bucket)
    buckets: dict[int, float] = {}
    for t, db in pts_times:
        b = int(t // bucket_seconds)
        if b not in buckets or db > buckets[b]:
            buckets[b] = db

    sorted_db = sorted(buckets.values())
    baseline_db = sorted_db[len(sorted_db) // 2]

    ranked = sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)
    chosen: List[Tuple[int, float]] = []
    for b_idx, db in ranked:
        t_center = b_idx * bucket_seconds + bucket_seconds / 2.0
        if any(abs(t_center - (cb * bucket_seconds + bucket_seconds / 2.0)) < cooldown_seconds for cb, _ in chosen):
            continue
        chosen.append((b_idx, db))
        if len(chosen) >= top_n:
            break

    windows: List[SpikeWindow] = []
    for n, (b_idx, db) in enumerate(chosen, start=1):
        peak_time = b_idx * bucket_seconds + bucket_seconds / 2.0
        clip_start = max(0.0, peak_time - before_seconds)
        clip_end = peak_time + after_seconds
        if video_duration is not None:
            clip_end = min(video_duration, clip_end)
        # Convert dB delta above median into a positive relative intensity ratio
        delta_db = max(0.0, db - baseline_db)
        multiplier = round(10 ** (delta_db / 20.0), 2)
        windows.append(
            SpikeWindow(
                id=f"audio-{n:03d}-{int(peak_time)}s",
                peak_time=round(peak_time, 2),
                clip_start=round(clip_start, 2),
                clip_end=round(clip_end, 2),
                peak_rate_per_sec=round(db, 2),
                baseline_rate_per_sec=round(baseline_db, 2),
                multiplier=multiplier,
                message_count=0,
                sample_messages=[f"Audio peak ({db:.1f} dB vs {baseline_db:.1f} dB median)"],
            )
        )

    return windows
