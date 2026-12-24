from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

from .clipper import build_review_queue, get_video_duration, require_binary
from .detect_spikes import detect_chat_spikes, load_chat_log
from .captions import CaptionsUnavailable, parse_srt, parse_vtt, transcribe_windows
from .fetch_stream import (
    download_stream_and_chat,
    download_stream_chat_and_captions,
    load_source_metadata,
    parse_youtube_live_chat,
)
from .fusion import fuse_spikes
from .retention import DEFAULT_THRESHOLD
from .selection import allocate_candidate_pool, evaluate_candidates
from .instagram_publisher import publish_reel_from_queue


def create_synthetic_demo_assets(demo_dir: Path) -> tuple[Path, Path]:
    """Generate a 65-second 1280x720 test stream video + chat log with two hype spikes."""
    ffmpeg = require_binary("ffmpeg")
    demo_dir.mkdir(parents=True, exist_ok=True)
    video_path = demo_dir / "sample_stream.mp4"
    chat_path = demo_dir / "sample_chat.json"

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=65:size=1280x720:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=65",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(video_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

    rng = random.Random(42)
    messages = []
    # Steady baseline chat (~1 message every 2 seconds)
    for t in range(0, 65, 2):
        messages.append(
            {
                "time": round(t + rng.uniform(0.0, 1.5), 2),
                "user": f"viewer_{t % 9}",
                "message": rng.choice(["nice play", "gg", "lol", "clean", "lets go"]),
            }
        )

    # Spike 1 around 18s (clutch moment)
    for i in range(18):
        messages.append(
            {
                "time": round(17.5 + rng.uniform(0.0, 2.2), 2),
                "user": f"hype_{i}",
                "message": rng.choice(["NO WAY!!", "CLIP IT!", "INSANE!!", "W PLAY", "OMG"]),
            }
        )

    # Spike 2 around 46s (final win)
    for i in range(24):
        messages.append(
            {
                "time": round(45.5 + rng.uniform(0.0, 2.4), 2),
                "user": f"fan_{i}",
                "message": rng.choice(["GGGGGG", "WHAT A SHOT", "GOATED", "CLIP THAT!!", "WHOA"]),
            }
        )

    messages.sort(key=lambda m: m["time"])
    chat_path.write_text(json.dumps(messages, indent=2), encoding="utf-8")
    return video_path, chat_path


def _load_cues(caption_path):
    if not caption_path:
        return [], "none"
    path = Path(caption_path)
    if not path.is_file():
        return [], "none"
    text = path.read_text(encoding="utf-8", errors="ignore")
    cues = parse_vtt(text) if path.suffix.lower() == ".vtt" else parse_srt(text)
    return cues, ("platform" if cues else "none")


def _select_and_cut(video_path, chat_windows, cues,
                    captions_status, source, duration, out_dir, mode,
                    top, threshold, meta, facecam="bottom-left",
                    category=None, source_kind=None):
    """Rank chat spikes, retention-score, cut passing clips, explain rest.

    No volume/loudness anywhere (2026-12-24). With no chat spikes the
    only candidates are transcript/semantic moments proposed during
    selection from ``cues``; with neither, nothing is cut.
    """
    fused = fuse_spikes(chat_windows, max_clips=None)
    fused_by_id = {f.window.id: f.to_dict() for f in fused}
    pool = allocate_candidate_pool(
        [f.window for f in fused], fused_by_id, max(top * 4, 20))
    pool_ids = {w.id for w in pool}
    fused = [f for f in fused if f.window.id in pool_ids]
    fused_by_id = {f.window.id: f.to_dict() for f in fused}
    coverage = None
    if not cues and fused:
        # No platform captions (typical Twitch VOD): transcribe the
        # whole allocated candidate pool locally if faster-whisper is
        # installed, and report the exact coverage so any candidate
        # outside it is retention-unverified, not vetoed for low speech.
        spans = [(max(0.0, w.clip_start - 25.0), w.clip_end + 25.0)
                 for w in pool]
        try:
            cues = transcribe_windows(video_path, spans)
            coverage = spans
            if cues:
                captions_status = "whisper"
                print(f"Transcribed {len(cues)} caption cue(s) around "
                      "candidate moments with local Whisper.")
        except CaptionsUnavailable as exc:
            print(f"No transcript available: {exc}")
    selected, retention_by_id, rejected, quality_note = evaluate_candidates(
        pool, fused_by_id, cues, source, duration,
        top=top, threshold=threshold, transcript_coverage=coverage)
    for item in rejected:
        print(f"Rejected {item['id']} at {item['peak_time']:.0f}s "
              f"(retention {item.get('retention_score')}): "
              + "; ".join(item.get("rejection_reasons") or []))
    if quality_note:
        print(quality_note)
    if not selected:
        print("No clips cut: no moment passed the retention bar.")
        return None
    queue_path = build_review_queue(
        video_path=video_path, windows=selected, output_dir=out_dir,
        mode=mode, facecam=facecam,
        category=category or meta.get("category") or None,
        categories=meta.get("categories") or None,
        source_kind=source_kind,
        fused_by_id=fused_by_id, caption_cues=cues,
        captions_status=captions_status,
        source_title=meta.get("source_title", ""),
        streamer=meta.get("streamer", ""),
        platform=meta.get("platform", ""),
        retention_by_id=retention_by_id)
    print(f"Cut {len(selected)} vertical Reel(s) that passed the "
          f"retention bar. Review queue: {queue_path}")
    for win in selected:
        data = retention_by_id.get(win.id, {})
        print(f"  {win.id} retention={data.get('retention_score')} "
              f"hook={data.get('hook_text')!r} "
              f"window={win.clip_start:.1f}-{win.clip_end:.1f}s")
    return queue_path



def _add_layout_args(parser) -> None:
    parser.add_argument(
        "--mode", "--layout", dest="mode",
        choices=["auto", "fullscreen", "split", "blur", "crop"],
        default="auto",
        help="Vertical layout: auto (default; split only for a corner "
             "facecam over gameplay, else full-screen), fullscreen, "
             "split, blur or crop")
    parser.add_argument(
        "--facecam", default="bottom-left",
        help="Corner facecam preset (bottom-left/right, top-left/right), "
             "explicit x:y:w:h crop, or 'none' for no facecam "
             "(auto then goes full-screen)")
    parser.add_argument("--category", default="",
                        help="Stream category hint for auto layout "
                             "(e.g. 'Just Chatting', 'IRL', a game name)")
    parser.add_argument("--source-kind", default="",
                        help="Source kind hint for auto layout "
                             "(e.g. irl, gameplay, no-game)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream chat-spike clipper & Instagram Graph API Reels uploader"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run an end-to-end synthetic demo using FFmpeg")
    demo_p.add_argument("--out", default="demo_output", help="Output folder")
    _add_layout_args(demo_p)

    url_p = sub.add_parser(
        "url",
        help="Paste a YouTube or Twitch VOD link to auto-download, detect spikes, and cut Reels",
    )
    url_p.add_argument("url", help="YouTube or Twitch VOD URL (permitted streams only)")
    url_p.add_argument("--work-dir", default="downloads", help="Folder for downloaded VOD & chat")
    url_p.add_argument("--out", default="clips", help="Output folder for Reels + queue.json")
    url_p.add_argument("--before", type=float, default=10.0, help="Seconds before spike")
    url_p.add_argument("--after", type=float, default=10.0, help="Seconds after spike")
    url_p.add_argument("--multiplier", type=float, default=2.8, help="Spike vs median threshold")
    url_p.add_argument("--min-msgs", type=int, default=5, help="Min messages in peak bucket")
    url_p.add_argument("--top", type=int, default=5, help="Max clips to cut")
    url_p.add_argument("--max-height", type=int, default=720, help="Max source download height")
    _add_layout_args(url_p)
    url_p.add_argument("--retention-threshold", type=float,
                       default=DEFAULT_THRESHOLD,
                       help="Retention bar 0-100; moments below it are rejected")

    clip_p = sub.add_parser("clip", help="Detect chat spikes and cut vertical 9:16 Reels")
    clip_p.add_argument("--video", required=True, help="Path to source video (.mp4/.mkv)")
    clip_p.add_argument("--chat", required=True, help="Path to chat log (.json or .csv)")
    clip_p.add_argument("--out", default="clips", help="Output folder for Reels + queue.json")
    clip_p.add_argument("--before", type=float, default=10.0, help="Seconds before spike")
    clip_p.add_argument("--after", type=float, default=10.0, help="Seconds after spike")
    clip_p.add_argument("--multiplier", type=float, default=2.8, help="Spike vs median threshold")
    clip_p.add_argument("--min-msgs", type=int, default=5, help="Min messages in peak bucket")
    _add_layout_args(clip_p)
    clip_p.add_argument("--captions", default="",
                        help="Optional .srt/.vtt transcript for retention scoring")
    clip_p.add_argument("--top", type=int, default=5, help="Max clips to cut")
    clip_p.add_argument("--retention-threshold", type=float,
                        default=DEFAULT_THRESHOLD,
                        help="Retention bar 0-100; moments below it are rejected")

    pub_p = sub.add_parser("publish", help="Publish a queued clip to Instagram Reels")
    pub_p.add_argument("--queue", default="clips/queue.json", help="Path to queue.json")
    pub_p.add_argument("--clip", required=True, help="Clip ID from queue.json")
    pub_p.add_argument(
        "--live",
        action="store_true",
        help="Actually publish via Instagram Graph API (omit for safe dry-run)",
    )

    args = parser.parse_args()

    if args.command == "demo":
        out_dir = Path(args.out)
        video_path, chat_path = create_synthetic_demo_assets(out_dir / "source")
        duration = get_video_duration(video_path)
        messages = load_chat_log(chat_path)
        windows = detect_chat_spikes(messages, video_duration=duration)
        queue_path = build_review_queue(
            video_path=video_path,
            windows=windows,
            output_dir=out_dir / "clips",
            mode=args.mode, facecam=args.facecam,
            category=args.category or None,
            source_kind=args.source_kind or None,
        )
        print(f"Detected {len(windows)} hype spike(s). Queue written to: {queue_path}")
        print(json.dumps([w.to_dict() for w in windows], indent=2))
        return

    if args.command == "url":
        print(f"Downloading permitted VOD and chat replay from: {args.url}")
        video_path, chat_path, caption_path = download_stream_chat_and_captions(
            url=args.url,
            work_dir=Path(args.work_dir),
            max_height=args.max_height,
        )
        duration = get_video_duration(video_path)
        print(f"Downloaded video: {video_path} ({duration:.1f}s)")
        cues, captions_status = _load_cues(caption_path)

        chat_windows = []
        source = "transcript"
        if chat_path is not None:
            print(f"Parsing chat log: {chat_path}")
            if chat_path.name.endswith(".live_chat.json"):
                messages = parse_youtube_live_chat(chat_path)
            else:
                messages = load_chat_log(chat_path)
            print(f"Loaded {len(messages)} chat message(s). Detecting hype spikes...")
            chat_windows = detect_chat_spikes(
                messages,
                before_seconds=args.before,
                after_seconds=args.after,
                multiplier_threshold=args.multiplier,
                min_bucket_messages=args.min_msgs,
                video_duration=duration,
            )
            if messages:
                source = "chat"
        if not chat_windows and not cues:
            # No chat replay and no transcript: loudness is not a
            # fallback (2026-12-24), so there is nothing honest to cut.
            print("No chat spikes and no transcript available, so no "
                  "clips were cut. Volume/loudness is not used to find "
                  "moments; use a VOD with chat replay or captions.")
            return
        meta = load_source_metadata(Path(video_path))
        _select_and_cut(
            Path(video_path), chat_windows, cues,
            captions_status, source, duration, Path(args.out), args.mode,
            args.top, args.retention_threshold, meta,
            facecam=args.facecam, category=args.category or None,
            source_kind=args.source_kind or None)
        return

    if args.command == "clip":
        video_path = Path(args.video)
        chat_path = Path(args.chat)
        duration = get_video_duration(video_path)
        messages = load_chat_log(chat_path)
        windows = detect_chat_spikes(
            messages,
            before_seconds=args.before,
            after_seconds=args.after,
            multiplier_threshold=args.multiplier,
            min_bucket_messages=args.min_msgs,
            video_duration=duration,
        )
        cues, captions_status = _load_cues(args.captions or None)
        if not windows and not cues:
            print("No chat spikes met the threshold and no transcript "
                  "was given. Try lowering --multiplier or --min-msgs, "
                  "or pass --captions for transcript moments.")
            return
        meta = load_source_metadata(Path(video_path))
        _select_and_cut(
            video_path, windows, cues, captions_status,
            "chat" if windows else "transcript",
            duration, Path(args.out), args.mode, args.top,
            args.retention_threshold, meta,
            facecam=args.facecam, category=args.category or None,
            source_kind=args.source_kind or None)
        return

    if args.command == "publish":
        result = publish_reel_from_queue(
            queue_path=Path(args.queue),
            clip_id=args.clip,
            dry_run=not args.live,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
