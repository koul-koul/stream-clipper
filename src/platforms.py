"""URL validation and platform detection for stream-clipper.

Pure stdlib and side-effect free, so it is trivially unit-testable.

Honest-coverage rules encoded here:
- YouTube VODs / completed livestreams: chat replay may be available via
  yt-dlp's ``live_chat`` subtitles -> ``chat_support="youtube_replay"``.
- Twitch VODs: chat replay via the built-in GraphQL fetcher in
  fetch_stream.py -> ``chat_support="twitch_optional"`` (kept name).
- Everything else (including Twitch clips, which carry no chat replay):
  no chat replay -> ``chat_support="none_transcript_fallback"``.
  Candidates then come from transcript/semantic moments when captions
  exist; loudness/volume is never used (2026-12-24), so with neither
  chat nor a transcript no clips are cut.
- A live channel page (e.g. ``twitch.tv/<channel>``) is not a VOD: it is
  rejected with a clear "wait for the VOD" error.

Only clip streams you own or have permission to clip.
"""

from __future__ import annotations

import ipaddress
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional
from urllib.parse import urlparse

CHAT_YOUTUBE_REPLAY = "youtube_replay"
CHAT_TWITCH_OPTIONAL = "twitch_optional"
CHAT_NONE_TRANSCRIPT_FALLBACK = "none_transcript_fallback"
# Legacy alias (value updated: there is no audio fallback any more).
CHAT_NONE_AUDIO_FALLBACK = CHAT_NONE_TRANSCRIPT_FALLBACK

_AUDIO_NOTE = (
    "No chat replay is available for this platform, so clips can only "
    "come from transcript moments when captions exist; loudness is "
    "not used, so without a transcript no clips will be cut."
)


@dataclass
class PlatformInfo:
    platform: str  # e.g. "youtube", "twitch", "other", "invalid"
    display_name: str
    chat_support: str  # youtube_replay | twitch_optional | none_transcript_fallback
    is_live_channel: bool = False
    error: Optional[str] = None
    note: str = ""
    host: str = ""

    @property
    def is_valid(self) -> bool:
        return self.error is None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["is_valid"] = self.is_valid
        return data


def _invalid(error: str, host: str = "", is_live_channel: bool = False,
             platform: str = "invalid", display_name: str = "Invalid link",
             chat_support: str = CHAT_NONE_AUDIO_FALLBACK,
             note: str = "") -> PlatformInfo:
    return PlatformInfo(
        platform=platform,
        display_name=display_name,
        chat_support=chat_support,
        is_live_channel=is_live_channel,
        error=error,
        note=note,
        host=host,
    )


def _host_matches(host: str, domain: str) -> bool:
    """True only for the domain itself or a real subdomain of it.

    Prevents lookalikes such as ``youtube.com.evil.example`` matching.
    """
    return host == domain or host.endswith("." + domain)


def _segments(path: str) -> list[str]:
    return [seg for seg in path.split("/") if seg]


def detect_platform(url: Any) -> PlatformInfo:
    """Validate ``url`` and describe what clip detection can honestly do.

    Never raises for bad input; check ``.error`` / ``.is_valid``.
    """
    if not isinstance(url, str) or not url.strip():
        return _invalid("Paste a stream link first.")
    url = url.strip()
    if any(ch.isspace() for ch in url) or any(ord(ch) < 0x20 for ch in url):
        return _invalid("That link contains spaces or control characters; paste the full URL.")

    try:
        parsed = urlparse(url)
    except ValueError:
        return _invalid("That doesn't look like a valid URL.")

    if parsed.scheme.lower() not in ("http", "https"):
        return _invalid("Only http:// or https:// links are supported.")

    if parsed.username or parsed.password:
        return _invalid("Links with embedded credentials (user:password@) are not accepted.")

    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return _invalid("That link is missing a host name (e.g. https://www.youtube.com/...).")

    try:
        _ = parsed.port  # raises ValueError for an out-of-range/invalid port
    except ValueError:
        return _invalid("That link has an invalid port number.", host=host)

    # Reject local / private / loopback destinations (SSRF hygiene: the
    # downloader must never be pointed at the user's own network).
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        return _invalid("Local addresses are not accepted; paste a public stream link.", host=host)
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            return _invalid(
                "Private/local IP addresses are not accepted; paste a public stream link.",
                host=host,
            )
    elif "." not in host:
        return _invalid(
            "That host name doesn't look like a public website; paste a full stream link.",
            host=host,
        )

    path = parsed.path or "/"
    segs = _segments(path)

    # ------------------------------------------------------------------ YouTube
    if _host_matches(host, "youtube.com") or _host_matches(host, "youtube-nocookie.com"):
        if segs and segs[0] in ("watch", "shorts", "live", "clip", "embed", "v"):
            if segs[0] in ("shorts", "live", "clip", "embed", "v") and len(segs) < 2:
                return _invalid(
                    "That YouTube link is missing the video ID; paste a link to a specific video or completed livestream.",
                    host=host, platform="youtube", display_name="YouTube",
                    chat_support=CHAT_YOUTUBE_REPLAY,
                )
            note = ("Chat replay will be used if this video has one (completed livestreams usually do); "
                    "otherwise only transcript moments can be clipped (loudness is not used).")
            if segs[0] == "live":
                note += " If the stream is still live, wait until it ends and use the VOD link."
            return PlatformInfo("youtube", "YouTube", CHAT_YOUTUBE_REPLAY, note=note, host=host)
        return _invalid(
            "That looks like a YouTube channel or browse page, not a video. "
            "Paste a link to a specific video or completed livestream (youtube.com/watch?v=... or youtube.com/live/...).",
            host=host, platform="youtube", display_name="YouTube",
            chat_support=CHAT_YOUTUBE_REPLAY,
            is_live_channel=bool(segs and segs[0].startswith("@")),
        )
    if _host_matches(host, "youtu.be"):
        if segs:
            return PlatformInfo(
                "youtube", "YouTube", CHAT_YOUTUBE_REPLAY, host=host,
                note=("Chat replay will be used if this video has one; otherwise only "
                      "transcript moments can be clipped (loudness is not used)."),
            )
        return _invalid("That youtu.be link is missing the video ID.", host=host,
                        platform="youtube", display_name="YouTube",
                        chat_support=CHAT_YOUTUBE_REPLAY)

    # ------------------------------------------------------------------- Twitch
    if _host_matches(host, "clips.twitch.tv"):
        if segs:
            return PlatformInfo(
                "twitch", "Twitch clip", CHAT_NONE_AUDIO_FALLBACK, host=host,
                note="Twitch clips don't carry chat replay. " + _AUDIO_NOTE,
            )
        return _invalid("That Twitch clip link is missing the clip ID.", host=host,
                        platform="twitch", display_name="Twitch")
    if _host_matches(host, "twitch.tv"):
        if len(segs) >= 2 and segs[0] == "videos" and segs[1].isdigit():
            return PlatformInfo(
                "twitch", "Twitch VOD", CHAT_TWITCH_OPTIONAL, host=host,
                note=("Twitch chat replay is fetched automatically for VODs; if it "
                      "cannot be retrieved, only transcript moments can be clipped "
                      "(loudness is not used)."),
            )
        if len(segs) >= 3 and segs[1] == "clip":
            return PlatformInfo(
                "twitch", "Twitch clip", CHAT_NONE_AUDIO_FALLBACK, host=host,
                note="Twitch clips don't carry chat replay. " + _AUDIO_NOTE,
            )
        reserved = {"videos", "directory", "settings", "subscriptions", "wallet",
                    "drops", "search", "following", "u", "p", "jobs", "turbo"}
        if len(segs) == 1 and segs[0].lower() not in reserved:
            return _invalid(
                "That's a live Twitch channel page, not a VOD. If the stream is live, "
                "wait for it to end, then paste the VOD link (twitch.tv/videos/<id>) "
                "from the channel's Videos tab.",
                host=host, platform="twitch", display_name="Twitch",
                chat_support=CHAT_TWITCH_OPTIONAL, is_live_channel=True,
            )
        return _invalid(
            "Paste a specific Twitch VOD link (twitch.tv/videos/<id>) or clip link, "
            "not a channel or browse page.",
            host=host, platform="twitch", display_name="Twitch",
            chat_support=CHAT_TWITCH_OPTIONAL,
            is_live_channel=bool(segs and segs[0].lower() not in reserved),
        )

    # --------------------------------------------------------------------- Kick
    if _host_matches(host, "kick.com"):
        if len(segs) >= 3 and segs[1] in ("videos", "clips", "clip"):
            return PlatformInfo("kick", "Kick", CHAT_NONE_AUDIO_FALLBACK,
                                note=_AUDIO_NOTE, host=host)
        if len(segs) == 1:
            return _invalid(
                "That's a Kick channel page, not a VOD. If the stream is live, wait for "
                "it to end, then paste the VOD link (kick.com/<channel>/videos/<id>).",
                host=host, platform="kick", display_name="Kick", is_live_channel=True,
            )
        return PlatformInfo("kick", "Kick", CHAT_NONE_AUDIO_FALLBACK,
                            note=_AUDIO_NOTE, host=host)

    # -------------------------------------------------------------------- Vimeo
    if _host_matches(host, "vimeo.com"):
        if segs:
            return PlatformInfo("vimeo", "Vimeo", CHAT_NONE_AUDIO_FALLBACK,
                                note=_AUDIO_NOTE, host=host)
        return _invalid("Paste a link to a specific Vimeo video, not the home page.",
                        host=host, platform="vimeo", display_name="Vimeo")

    # ----------------------------------------------------------------- Facebook
    if (_host_matches(host, "facebook.com") or _host_matches(host, "fb.watch")
            or _host_matches(host, "fb.com")):
        if segs:
            return PlatformInfo("facebook", "Facebook", CHAT_NONE_AUDIO_FALLBACK,
                                note=_AUDIO_NOTE, host=host)
        return _invalid("Paste a link to a specific Facebook video or reel.",
                        host=host, platform="facebook", display_name="Facebook")

    # ---------------------------------------------------------------- Instagram
    if _host_matches(host, "instagram.com"):
        if len(segs) >= 2 and segs[0] in ("reel", "reels", "p", "tv"):
            return PlatformInfo("instagram", "Instagram", CHAT_NONE_AUDIO_FALLBACK,
                                note=_AUDIO_NOTE, host=host)
        return _invalid(
            "Paste a link to a specific Instagram reel or post (instagram.com/reel/...), "
            "not a profile page.",
            host=host, platform="instagram", display_name="Instagram",
        )

    # ------------------------------------------------------------------ X/Twitter
    if _host_matches(host, "x.com") or _host_matches(host, "twitter.com"):
        if (len(segs) >= 3 and segs[1] == "status") or (len(segs) >= 3 and segs[:2] == ["i", "broadcasts"]):
            return PlatformInfo("x", "X (Twitter)", CHAT_NONE_AUDIO_FALLBACK,
                                note=_AUDIO_NOTE, host=host)
        return _invalid(
            "Paste a link to a specific X post with video (x.com/<user>/status/<id>), "
            "not a profile page.",
            host=host, platform="x", display_name="X (Twitter)",
        )

    # ------------------------------------------------------------------- TikTok
    if _host_matches(host, "tiktok.com"):
        if _host_matches(host, "vm.tiktok.com") or _host_matches(host, "vt.tiktok.com"):
            if segs:
                return PlatformInfo("tiktok", "TikTok", CHAT_NONE_AUDIO_FALLBACK,
                                    note=_AUDIO_NOTE, host=host)
        if len(segs) >= 3 and segs[0].startswith("@") and segs[1] == "video":
            return PlatformInfo("tiktok", "TikTok", CHAT_NONE_AUDIO_FALLBACK,
                                note=_AUDIO_NOTE, host=host)
        return _invalid(
            "Paste a link to a specific TikTok video (tiktok.com/@user/video/<id>), "
            "not a profile page.",
            host=host, platform="tiktok", display_name="TikTok",
        )

    # -------------------------------------------------------------------- Other
    if not segs and not parsed.query:
        return _invalid(
            "That link points at a site's home page, not a video. Paste a link to a specific stream/VOD.",
            host=host,
        )
    return PlatformInfo(
        "other", "Other (yt-dlp may support it)", CHAT_NONE_AUDIO_FALLBACK, host=host,
        note=("This platform isn't recognised specifically; the download is attempted with "
              "yt-dlp, which supports many sites but not all. " + _AUDIO_NOTE),
    )


# Backwards-friendly alias.
validate_url = detect_platform

__all__ = [
    "PlatformInfo",
    "detect_platform",
    "validate_url",
    "CHAT_YOUTUBE_REPLAY",
    "CHAT_TWITCH_OPTIONAL",
    "CHAT_NONE_AUDIO_FALLBACK",
    "CHAT_NONE_TRANSCRIPT_FALLBACK",
]
