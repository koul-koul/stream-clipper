from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any


@dataclass
class ChatMessage:
    time: float
    user: str
    message: str


@dataclass
class SpikeWindow:
    id: str
    peak_time: float
    clip_start: float
    clip_end: float
    peak_rate_per_sec: float
    baseline_rate_per_sec: float
    multiplier: float
    message_count: int
    sample_messages: List[str]
    # What evidence produced this window: "chat" (chat-velocity spike) or
    # "audio" (audio-energy peak fallback). Audio windows must never be
    # presented as chat spikes.
    source: str = "chat"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_chat_log(path: Path) -> List[ChatMessage]:
    """Load timestamped chat messages from JSON or CSV.

    Supported JSON formats:
    - [{"time": 12.4, "user": "alice", "message": "OMG!"}, ...]
    - {"comments": [{"content_offset_seconds": 12.4, "commenter": {"display_name": "..."}, "message": {"body": "..."}}]}
      (TwitchDownloader-compatible VOD chat export)
    Supported CSV columns: time,user,message
    """
    suffix = path.suffix.lower()
    messages: List[ChatMessage] = []

    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("comments"), list):
            for entry in raw["comments"]:
                t = float(entry.get("content_offset_seconds", 0.0))
                user = str((entry.get("commenter") or {}).get("display_name", "viewer"))
                body = str((entry.get("message") or {}).get("body", "")).strip()
                if body:
                    messages.append(ChatMessage(time=t, user=user, message=body))
        elif isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                t = float(entry.get("time", entry.get("time_in_seconds", entry.get("timestamp", 0.0))))
                author_obj = entry.get("author")
                user = str(
                    entry.get("user")
                    or (author_obj.get("name") if isinstance(author_obj, dict) else None)
                    or "viewer"
                )
                body = str(entry.get("message", entry.get("text", ""))).strip()
                if body:
                    messages.append(ChatMessage(time=t, user=user, message=body))
        else:
            raise ValueError(f"Unsupported JSON chat format in {path}")
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                t = float(row.get("time", 0.0))
                user = str(row.get("user", "viewer"))
                body = str(row.get("message", "")).strip()
                if body:
                    messages.append(ChatMessage(time=t, user=user, message=body))
    else:
        raise ValueError(f"Unsupported chat log file type: {suffix} (use .json or .csv)")

    messages.sort(key=lambda m: m.time)
    return messages


def detect_chat_spikes(
    messages: List[ChatMessage],
    bucket_seconds: float = 2.0,
    before_seconds: float = 10.0,
    after_seconds: float = 10.0,
    multiplier_threshold: float = 2.8,
    min_bucket_messages: int = 5,
    cooldown_seconds: float = 15.0,
    video_duration: float | None = None,
) -> List[SpikeWindow]:
    """Find hype windows where chat velocity spikes well above the stream median."""
    if not messages:
        return []

    max_time = max(m.time for m in messages)
    if video_duration is not None:
        max_time = max(max_time, video_duration)

    num_buckets = max(1, int(math.ceil((max_time + 0.001) / bucket_seconds)))
    counts = [0] * num_buckets
    bucket_msgs: List[List[ChatMessage]] = [[] for _ in range(num_buckets)]

    for msg in messages:
        idx = min(num_buckets - 1, max(0, int(msg.time // bucket_seconds)))
        counts[idx] += 1
        bucket_msgs[idx].append(msg)

    rates = [c / bucket_seconds for c in counts]
    # Use median over all buckets (floor at 0.5 msg/s to avoid divide-by-zero on quiet streams)
    median_rate = max(0.5, float(statistics.median(rates)))

    candidates: List[int] = [
        i
        for i, count in enumerate(counts)
        if count >= min_bucket_messages and rates[i] >= median_rate * multiplier_threshold
    ]

    if not candidates:
        return []

    # Group contiguous/nearby spike buckets separated by <= cooldown_seconds
    groups: List[List[int]] = []
    for idx in candidates:
        if not groups or (idx - groups[-1][-1]) * bucket_seconds > cooldown_seconds:
            groups.append([idx])
        else:
            groups[-1].append(idx)

    windows: List[SpikeWindow] = []
    for n, group in enumerate(groups, start=1):
        peak_idx = max(group, key=lambda i: counts[i])
        peak_time = peak_idx * bucket_seconds + bucket_seconds / 2.0
        group_start = group[0] * bucket_seconds
        group_end = (group[-1] + 1) * bucket_seconds

        clip_start = max(0.0, group_start - before_seconds)
        clip_end = group_end + after_seconds
        if video_duration is not None:
            clip_end = min(video_duration, clip_end)

        window_msgs = [m for m in messages if clip_start <= m.time <= clip_end]
        peak_sample = [m.message for m in bucket_msgs[peak_idx][:5]]
        peak_rate = round(rates[peak_idx], 2)
        baseline = round(median_rate, 2)

        windows.append(
            SpikeWindow(
                id=f"clip-{n:03d}-{int(peak_time)}s",
                peak_time=round(peak_time, 2),
                clip_start=round(clip_start, 2),
                clip_end=round(clip_end, 2),
                peak_rate_per_sec=peak_rate,
                baseline_rate_per_sec=baseline,
                multiplier=round(peak_rate / baseline, 2),
                message_count=len(window_msgs),
                sample_messages=peak_sample,
            )
        )

    windows.sort(key=lambda w: w.multiplier, reverse=True)
    return windows
