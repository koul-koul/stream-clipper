from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> bool:  # type: ignore[misc]
        return False

try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]


class InstagramConfigError(RuntimeError):
    pass


def load_ig_config() -> Dict[str, str]:
    load_dotenv()
    ig_user_id = os.getenv("IG_USER_ID", "").strip()
    access_token = os.getenv("IG_ACCESS_TOKEN", "").strip()
    api_version = os.getenv("GRAPH_API_VERSION", "v21.0").strip() or "v21.0"
    public_base_url = os.getenv("PUBLIC_BASE_URL", "").strip()

    missing = []
    if not ig_user_id:
        missing.append("IG_USER_ID")
    if not access_token:
        missing.append("IG_ACCESS_TOKEN")
    if not public_base_url:
        missing.append("PUBLIC_BASE_URL")

    if missing:
        raise InstagramConfigError(
            "Missing required .env setting(s): "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill them in (never commit .env)."
        )

    if not public_base_url.startswith("https://"):
        raise InstagramConfigError(
            "PUBLIC_BASE_URL must start with https:// because Meta's Reels API "
            "fetches videos from a publicly reachable HTTPS URL."
        )

    return {
        "ig_user_id": ig_user_id,
        "access_token": access_token,
        "api_version": api_version,
        "public_base_url": public_base_url.rstrip("/") + "/",
    }


def publish_reel_from_queue(
    queue_path: Path,
    clip_id: str,
    dry_run: bool = True,
    poll_timeout_seconds: int = 120,
) -> Dict[str, Any]:
    """Publish a single clip from clips/queue.json using the official Instagram Graph API.

    Defaults to dry_run=True so nothing is posted publicly until you explicitly pass --live.
    """
    items = json.loads(queue_path.read_text(encoding="utf-8"))
    target = next((item for item in items if item.get("id") == clip_id), None)
    if not target:
        raise ValueError(f"Clip ID '{clip_id}' not found in {queue_path}")

    if dry_run:
        return {
            "dry_run": True,
            "clip_id": clip_id,
            "filename": target["filename"],
            "caption": target["caption"],
            "note": (
                "Dry run succeeded. To post live: fill in .env, upload the MP4 to your "
                "PUBLIC_BASE_URL HTTPS host, and re-run with --live."
            ),
        }

    if requests is None:
        raise RuntimeError("Install dependencies first: pip install -r requirements.txt")

    cfg = load_ig_config()
    video_url = cfg["public_base_url"] + target["filename"]
    base = f"https://graph.facebook.com/{cfg['api_version']}/{cfg['ig_user_id']}"

    # Step 1: Create Reels media container
    create_resp = requests.post(
        f"{base}/media",
        data={
            "media_type": "REELS",
            "video_url": video_url,
            "caption": target["caption"],
            "share_to_feed": "true",
            "access_token": cfg["access_token"],
        },
        timeout=30,
    )
    create_resp.raise_for_status()
    creation_id = create_resp.json()["id"]

    # Step 2: Poll processing status until FINISHED
    deadline = time.time() + poll_timeout_seconds
    status_url = f"https://graph.facebook.com/{cfg['api_version']}/{creation_id}"
    while time.time() < deadline:
        status_resp = requests.get(
            status_url,
            params={"fields": "status_code,status", "access_token": cfg["access_token"]},
            timeout=20,
        )
        status_resp.raise_for_status()
        status_data = status_resp.json()
        code = status_data.get("status_code")
        if code == "FINISHED":
            break
        if code in {"ERROR", "EXPIRED"}:
            raise RuntimeError(f"Instagram processing failed: {status_data}")
        time.sleep(5)
    else:
        raise TimeoutError(f"Timed out waiting for Instagram container {creation_id}")

    # Step 3: Publish container
    pub_resp = requests.post(
        f"{base}/media_publish",
        data={"creation_id": creation_id, "access_token": cfg["access_token"]},
        timeout=30,
    )
    pub_resp.raise_for_status()
    result = pub_resp.json()

    target["status"] = "published"
    target["instagram_media_id"] = result.get("id")
    queue_path.write_text(json.dumps(items, indent=2), encoding="utf-8")

    return {"dry_run": False, "clip_id": clip_id, "published": result}
