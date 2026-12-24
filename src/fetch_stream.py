from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .detect_spikes import ChatMessage, SpikeWindow
from .platforms import CHAT_TWITCH_OPTIONAL, detect_platform


def _find_yt_dlp() -> List[str]:
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    return [sys.executable, "-m", "yt_dlp"]


def is_youtube_url(url: str) -> bool:
    """Hostname-based check (not substring): query strings and lookalike
    hosts such as youtube.com.evil.example must not fool this."""
    return detect_platform(url).platform == "youtube"


def is_twitch_url(url: str) -> bool:
    return detect_platform(url).platform == "twitch"


def _find_caption_file(work_dir: Path, video_stem: str) -> Optional[Path]:
    """Pick the best platform caption sidecar yt-dlp wrote, if any.

    Preference: English .srt, English .vtt, any .srt, any .vtt.
    The YouTube live_chat JSON is chat replay, not captions, and is excluded.
    """
    candidates = [
        p for p in list(work_dir.glob(f"{video_stem}*.srt"))
        + list(work_dir.glob(f"{video_stem}*.vtt"))
        if "live_chat" not in p.name
    ]
    if not candidates:
        return None

    def rank(p: Path) -> tuple:
        name = p.name.lower()
        is_en = ".en" in name or name.startswith("en.")
        return (0 if is_en else 1, 0 if p.suffix.lower() == ".srt" else 1,
                -p.stat().st_mtime)

    return sorted(candidates, key=rank)[0]


def download_stream_and_chat(
    url: str,
    work_dir: Path,
    max_height: int = 720,
) -> Tuple[Path, Optional[Path]]:
    """Download a permitted VOD and its chat replay when available.

    Returns (video_path, chat_path_or_none). Kept for existing CLI callers;
    use download_stream_chat_and_captions() to also get platform captions.
    """
    video_path, chat_path, _caption_path = download_stream_chat_and_captions(
        url=url, work_dir=work_dir, max_height=max_height
    )
    return video_path, chat_path


def download_stream_chat_and_captions(
    url: str,
    work_dir: Path,
    max_height: int = 720,
) -> Tuple[Path, Optional[Path], Optional[Path]]:
    """Download a permitted VOD, chat replay, and platform captions.

    Returns (video_path, chat_path_or_none, caption_path_or_none) where the
    caption path is an .srt/.vtt sidecar from the platform's own caption
    tracks (manual or auto-generated, English preferred) when available.
    Speech-to-text fallback for videos without platform captions is handled
    elsewhere (src/captions.py); this function never fabricates captions.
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
        "--write-info-json",
        "--no-playlist",
        "--output",
        output_template,
    ]

    info = detect_platform(url)
    # Platform caption tracks (manual + auto-generated, English preferred,
    # srt/vtt) for YouTube and generic sites where available. On YouTube the
    # live_chat replay rides along as an extra "language"; --sub-format is a
    # preference list, and live_chat only exists as json so it still lands.
    if info.platform == "youtube":
        cmd.extend([
            "--write-subs", "--write-auto-subs",
            "--sub-langs", "live_chat,en.*,en",
            "--sub-format", "srt/vtt/json/best",
        ])
    else:
        cmd.extend([
            "--write-subs", "--write-auto-subs",
            "--sub-langs", "en.*,en",
            "--sub-format", "srt/vtt/best",
        ])

    # "--" stops a crafted URL (e.g. starting with "-") being parsed as a
    # yt-dlp option; URLs now arrive from a web form, so treat as untrusted.
    cmd.extend(["--", url])
    try:
        # stdout (progress) still streams; stderr is captured so callers can
        # map failures (private/unsupported/live) to clear messages.
        subprocess.run(cmd, check=True, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as exc:
        tail = (exc.stderr or "").strip()[-2000:]
        raise RuntimeError(f"yt-dlp failed: {tail}" if tail else "yt-dlp failed.") from None

    videos = sorted(
        [p for p in work_dir.glob("*.mp4")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not videos:
        raise RuntimeError(f"yt-dlp did not produce an MP4 file in {work_dir}")
    video_path = videos[0]

    caption_path = _find_caption_file(work_dir, video_path.stem)

    chat_candidates = sorted(
        [p for p in work_dir.glob(f"{video_path.stem}*.live_chat.json")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if chat_candidates:
        return video_path, chat_candidates[0], caption_path

    # Twitch VOD chat replay: built-in GraphQL fetch first (no extra
    # install), chat_downloader binary as fallback if present.
    if info.platform == "twitch" and info.chat_support == CHAT_TWITCH_OPTIONAL:
        chat_out = work_dir / f"{video_path.stem}.twitch_chat.json"
        vod_id = twitch_vod_id(url)
        if vod_id:
            try:
                messages = fetch_twitch_chat_messages(vod_id)
            except Exception:
                messages = []
            if messages:
                chat_out.write_text(json.dumps(
                    [{"time": m.time, "user": m.user, "message": m.message}
                     for m in messages]), encoding="utf-8")
                return video_path, chat_out, caption_path
        downloader = _find_chat_downloader()
        if downloader:
            try:
                subprocess.run(
                    [*downloader, "--output", str(chat_out),
                     "--overwrite", "--quiet", "--", url],
                    check=True, stdin=subprocess.DEVNULL,
                )
                if chat_out.exists() and chat_out.stat().st_size > 2:
                    return video_path, chat_out, caption_path
            except (subprocess.CalledProcessError, OSError):
                pass

    return video_path, None, caption_path


# ---------------------------------------------------------------------------
# Twitch VOD chat replay (built in, no chat-downloader dependency)
#
# chat-downloader 0.2.8 breaks against current Twitch: its VideoMetadata
# persisted-query hash is stale, so it dies before fetching any comments,
# and its retry path crashes without a TTY. The comments query itself
# still works, so we call Twitch's public GraphQL endpoint directly with
# the public web client id and the VideoCommentsByOffsetOrCursor
# persisted query, paginating by cursor. Stdlib only.
# ---------------------------------------------------------------------------

_TWITCH_GQL_URL = "https://gql.twitch.tv/gql"
_TWITCH_CLIENT_ID = "kd1unb4b3q4t58fwlpcbzcbnm76a8fp"  # public web client id
_TWITCH_COMMENTS_HASH = (
    "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a")


def twitch_vod_id(url: str) -> Optional[str]:
    match = re.search(r"twitch\.tv/videos/(\d+)", url or "")
    return match.group(1) if match else None


def _twitch_gql_page(vod_id: str, cursor: Optional[str],
                     opener=None) -> dict:
    variables: Dict[str, Any] = {"videoID": str(vod_id)}
    if cursor:
        variables["cursor"] = cursor
    else:
        variables["contentOffsetSeconds"] = 0
    payload = json.dumps([{
        "operationName": "VideoCommentsByOffsetOrCursor",
        "variables": variables,
        "extensions": {"persistedQuery": {
            "version": 1, "sha256Hash": _TWITCH_COMMENTS_HASH}},
    }]).encode("utf-8")
    request = urllib.request.Request(
        _TWITCH_GQL_URL, data=payload, method="POST",
        headers={"Client-ID": _TWITCH_CLIENT_ID,
                 "Content-Type": "text/plain;charset=UTF-8"})
    open_fn = opener or urllib.request.urlopen
    with open_fn(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_twitch_chat_messages(vod_id: str, max_messages: int = 200_000,
                               opener=None) -> List[ChatMessage]:
    """All chat replay messages for a Twitch VOD, timestamped in seconds.

    Raises RuntimeError with a plain message when Twitch returns an
    error shape instead of comments (stale persisted hash, private VOD).
    """
    messages: List[ChatMessage] = []
    cursor: Optional[str] = None
    while len(messages) < max_messages:
        data = _twitch_gql_page(vod_id, cursor, opener=opener)
        try:
            comments = data[0]["data"]["video"]["comments"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(
                "Twitch chat replay could not be retrieved for this VOD."
            ) from None
        if not comments:
            break
        edges = comments.get("edges") or []
        if not edges:
            break
        for edge in edges:
            cursor = edge.get("cursor") or cursor
            node = edge.get("node") or {}
            fragments = ((node.get("message") or {}).get("fragments") or [])
            text = "".join(str(f.get("text", "")) for f in fragments
                           if isinstance(f, dict)).strip()
            if not text:
                continue
            commenter = node.get("commenter") or {}
            messages.append(ChatMessage(
                time=float(node.get("contentOffsetSeconds") or 0),
                user=str(commenter.get("displayName")
                         or commenter.get("login") or "viewer"),
                message=text))
            if len(messages) >= max_messages:
                break
        if not (comments.get("pageInfo") or {}).get("hasNextPage"):
            break
    messages.sort(key=lambda m: m.time)
    return messages


def _find_chat_downloader() -> Optional[List[str]]:
    exe = shutil.which("chat_downloader")
    if exe:
        return [exe]
    sibling = Path(sys.executable).with_name("chat_downloader")
    if sibling.is_file():
        return [str(sibling)]
    return None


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


def _audio_rms_buckets(video_path: Path, bucket_seconds: float = 2.0) -> dict:
    """Max RMS level (dB) per time bucket, via one FFmpeg astats pass.

    Returns {bucket_index: db}. Empty dict when the video has no usable
    audio. Raises RuntimeError only when ffmpeg itself is missing.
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

    buckets: dict[int, float] = {}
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
                b = int(current_t // bucket_seconds)
                if b not in buckets or rms_db > buckets[b]:
                    buckets[b] = rms_db
            current_t = None
    return buckets


def _timeline_from_buckets(buckets: dict, bucket_seconds: float,
                           max_points: int = 240) -> List[dict]:
    """[{t, db}] series from RMS buckets, grouped down to <= max_points."""
    if not buckets:
        return []
    items = sorted(buckets.items())
    group = max(1, -(-len(items) // max_points))  # ceil
    timeline = []
    for i in range(0, len(items), group):
        chunk = items[i:i + group]
        timeline.append({
            "t": round(chunk[0][0] * bucket_seconds, 2),
            "db": round(max(db for _b, db in chunk), 2),
        })
    return timeline


def audio_rms_timeline(video_path: Path, bucket_seconds: float = 2.0) -> List[dict]:
    """Deprecated RMS series helper; the chart is chat-only now."""
    return _timeline_from_buckets(
        _audio_rms_buckets(video_path, bucket_seconds), bucket_seconds)


def _windows_from_buckets(buckets: dict, before_seconds: float,
                          after_seconds: float, bucket_seconds: float,
                          top_n: int, cooldown_seconds: float,
                          video_duration: Optional[float]) -> List[SpikeWindow]:
    if not buckets:
        return []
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
                source="audio",
            )
        )
    return windows


def detect_audio_energy_spikes(
    video_path: Path,
    before_seconds: float = 10.0,
    after_seconds: float = 10.0,
    bucket_seconds: float = 2.0,
    top_n: int = 5,
    cooldown_seconds: float = 25.0,
    video_duration: Optional[float] = None,
) -> List[SpikeWindow]:
    """Deprecated: loudness detection, no longer used for clipping.

    Volume spikes were removed from candidate detection and ranking
    (Tanishq, 2026-12-24): the pipeline never calls this. Kept only
    so older external callers do not break; do not wire it back in.
    """
    windows, _timeline = detect_audio_energy_spikes_with_timeline(
        video_path=video_path, before_seconds=before_seconds,
        after_seconds=after_seconds, bucket_seconds=bucket_seconds,
        top_n=top_n, cooldown_seconds=cooldown_seconds,
        video_duration=video_duration,
    )
    return windows


def detect_audio_energy_spikes_with_timeline(
    video_path: Path,
    before_seconds: float = 10.0,
    after_seconds: float = 10.0,
    bucket_seconds: float = 2.0,
    top_n: int = 5,
    cooldown_seconds: float = 25.0,
    video_duration: Optional[float] = None,
) -> Tuple[List[SpikeWindow], List[dict]]:
    """Deprecated: see detect_audio_energy_spikes. Not used by the
    pipeline or the chart (chat-only since 2026-12-24)."""
    buckets = _audio_rms_buckets(video_path, bucket_seconds)
    windows = _windows_from_buckets(
        buckets, before_seconds, after_seconds, bucket_seconds,
        top_n, cooldown_seconds, video_duration,
    )
    return windows, _timeline_from_buckets(buckets, bucket_seconds)


def load_source_metadata(video_path: Path) -> dict:
    """Title/streamer/platform/category from yt-dlp's .info.json sidecar.

    ``category``/``categories`` feed the auto-layout heuristic
    (IRL / Just Chatting / no-game -> full-screen; see
    src/reference_style.decide_layout). Best-effort and honest:
    missing/corrupt sidecar returns {} so callers fall back instead
    of inventing metadata.
    """
    info_path = video_path.with_suffix(".info.json")
    try:
        data = json.loads(info_path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    categories = [str(c).strip() for c in (data.get("categories") or [])
                  if str(c).strip()]
    category = str(data.get("category") or data.get("game") or
                   data.get("genre") or "").strip()
    if not category and categories:
        category = categories[0]
    if category and category not in categories:
        categories = [category] + categories
    return {
        "source_title": str(data.get("title") or "").strip(),
        "streamer": str(data.get("channel") or data.get("uploader") or "").strip(),
        "platform": str(data.get("extractor_key") or data.get("extractor") or "").strip(),
        "category": category,
        "categories": categories,
    }
