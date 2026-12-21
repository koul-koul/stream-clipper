from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

from .clipper import build_review_queue, get_video_duration, require_binary
from .detect_spikes import detect_chat_spikes, load_chat_log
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream chat-spike clipper & Instagram Graph API Reels uploader"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run an end-to-end synthetic demo using FFmpeg")
    demo_p.add_argument("--out", default="demo_output", help="Output folder")
    demo_p.add_argument("--mode", choices=["blur", "crop"], default="blur")

    clip_p = sub.add_parser("clip", help="Detect chat spikes and cut vertical 9:16 Reels")
    clip_p.add_argument("--video", required=True, help="Path to source video (.mp4/.mkv)")
    clip_p.add_argument("--chat", required=True, help="Path to chat log (.json or .csv)")
    clip_p.add_argument("--out", default="clips", help="Output folder for Reels + queue.json")
    clip_p.add_argument("--before", type=float, default=10.0, help="Seconds before spike")
    clip_p.add_argument("--after", type=float, default=10.0, help="Seconds after spike")
    clip_p.add_argument("--multiplier", type=float, default=2.8, help="Spike vs median threshold")
    clip_p.add_argument("--min-msgs", type=int, default=5, help="Min messages in peak bucket")
    clip_p.add_argument("--mode", choices=["blur", "crop"], default="blur")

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
            mode=args.mode,
        )
        print(f"Detected {len(windows)} hype spike(s). Queue written to: {queue_path}")
        print(json.dumps([w.to_dict() for w in windows], indent=2))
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
        if not windows:
            print("No chat spikes met the threshold. Try lowering --multiplier or --min-msgs.")
            return
        queue_path = build_review_queue(
            video_path=video_path,
            windows=windows,
            output_dir=Path(args.out),
            mode=args.mode,
        )
        print(f"Cut {len(windows)} vertical Reel(s). Review queue: {queue_path}")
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
