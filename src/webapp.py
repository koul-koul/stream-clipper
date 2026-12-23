"""Local web UI/API for stream-clipper (stdlib only, no web framework).

Run from the repo root:

    python -m src.webapp [--port 8765] [--host 127.0.0.1]

Binds to 127.0.0.1 by default: this is a single-user local tool, not a
public service. It serves the static frontend in ``frontend/`` and a small
JSON API:

    GET  /api/health
    GET  /api/platform?url=<encoded>
    POST /api/jobs                          {type: "url"|"demo", url?, settings?}
    GET  /api/jobs/<id>
    GET  /api/jobs/<id>/clips/<filename>    (Range supported for seeking)
    POST /api/jobs/<id>/publish-dry-run     {clip_id}   (dry-run ONLY)

There is deliberately no live-publish endpoint. Only clip streams you own
or have permission to clip.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import mimetypes
import re
import secrets
import shutil
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

try:  # normal package import: python -m src.webapp
    from .clipper import build_review_queue, get_video_duration
    from .detect_spikes import ChatMessage, SpikeWindow, detect_chat_spikes, load_chat_log
    from .fetch_stream import (
        detect_audio_energy_spikes,
        detect_audio_energy_spikes_with_timeline,
        download_stream_and_chat,
        download_stream_chat_and_captions,
        load_source_metadata,
        parse_youtube_live_chat,
    )
    from .captions import (
        DEFAULT_HIGHLIGHT_COLOUR, CaptionsUnavailable, normalise_highlight_colour,
        parse_srt, parse_vtt, transcribe_audio, transcribe_windows,
    )
    from .fusion import fuse_spikes
    from .retention import DEFAULT_THRESHOLD
    from .selection import RETENTION_FIELDS as _RETENTION_FIELDS, allocate_candidate_pool, evaluate_candidates as _evaluate_candidates_impl
    from .instagram_publisher import publish_reel_from_queue
    from .main import create_synthetic_demo_assets
    from .platforms import PlatformInfo, detect_platform
except ImportError:  # pragma: no cover - direct `python src/webapp.py` fallback
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.clipper import build_review_queue, get_video_duration
    from src.detect_spikes import ChatMessage, SpikeWindow, detect_chat_spikes, load_chat_log
    from src.fetch_stream import (
        detect_audio_energy_spikes,
        detect_audio_energy_spikes_with_timeline,
        download_stream_and_chat,
        download_stream_chat_and_captions,
        load_source_metadata,
        parse_youtube_live_chat,
    )
    from src.captions import (
        DEFAULT_HIGHLIGHT_COLOUR, CaptionsUnavailable, normalise_highlight_colour,
        parse_srt, parse_vtt, transcribe_audio, transcribe_windows,
    )
    from src.fusion import fuse_spikes
    from src.retention import DEFAULT_THRESHOLD
    from src.selection import RETENTION_FIELDS as _RETENTION_FIELDS, allocate_candidate_pool, evaluate_candidates as _evaluate_candidates_impl
    from src.instagram_publisher import publish_reel_from_queue
    from src.main import create_synthetic_demo_assets
    from src.platforms import PlatformInfo, detect_platform

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
WEB_OUTPUT_DIR = BASE_DIR / "web_output"

MAX_BODY_BYTES = 64 * 1024
MAX_JOBS_KEPT = 50

STAGE_LABELS = {
    "queued": "Queued",
    "downloading": "Downloading",
    "detecting_chat": "Detecting chat spikes",
    "detecting_audio": "Detecting audio peaks",
    "captioning": "Adding captions",
    "cutting": "Cutting clips",
    "done": "Done",
    "error": "Error",
}

DEFAULT_SETTINGS: Dict[str, Any] = {
    "before": 10.0,
    "after": 10.0,
    "multiplier": 2.8,
    "min_msgs": 5,
    "mode": "split",
    "top": 5,
    "max_height": 720,
    # Captions/motion are implemented in src/captions.py + src/motion.py
    # (integrated by the coordinator); the API validates and carries these
    # settings so the frontend contract is stable.
    "captions": "auto",        # off | auto (platform, else whisper) | whisper
    "caption_style": "reference",   # reference | bold | minimal
    # Word-by-word karaoke captions are built in and on by default: the
    # currently-spoken word is highlighted amber-yellow. Colour accepts
    # #RRGGBB hex or a named preset; invalid values fall back to yellow.
    "caption_highlight": True,
    "caption_highlight_color": DEFAULT_HIGHLIGHT_COLOUR,  # "#FFD700"
    "caption_highlight_colour": DEFAULT_HIGHLIGHT_COLOUR,  # alias, kept in sync
    "motion": "off",        # off | subtle | bold (reference style: off)
    # Signal fusion tiers (src/fusion.py, coordinator-integrated):
    # 1) volume+chat, 2) chat-only, 3) volume-only filling remaining slots.
    # require_both_signals=True is the strict mode: volume must correspond
    # to a chat spike (no tier-3 clips when chat data exists, and no clips
    # at all in the audio fallback, where there is no chat to match).
    # Coordinator mapping to fuse_spikes(): require_both_signals ->
    # require_correspondence, volume_sensitivity -> min_volume_multiplier.
    "require_both_signals": False,
    "volume_sensitivity": 1.5,  # min audio multiplier to count as a volume spike
    # Retention-first v2: when a transcript is available, candidates scoring
    # below this (0-100) are rejected even if they are the loudest/
    # chat-spikiest moments. Without a transcript (subtitles off, or no
    # platform captions and no faster-whisper) the bar cannot reject
    # anything: clips are cut on chat/volume signals and the job/clips are
    # labelled retention_unverified. The UI hint says exactly this.
    "retention_threshold": DEFAULT_THRESHOLD,
}

# ---------------------------------------------------------------------------
# Job registry (in-memory; jobs do not survive a server restart)
# ---------------------------------------------------------------------------

_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_job(job_type: str, settings: Dict[str, Any],
             platform: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    job = {
        "id": secrets.token_hex(6),
        "type": job_type,
        "status": "queued",
        "stage": "queued",
        "stage_label": STAGE_LABELS["queued"],
        "message": "Queued.",
        "platform": platform,
        "source": None,
        "is_demo": job_type == "demo",
        "error": None,
        "created_at": _now_iso(),
        "settings": settings,
        "spikes": [],
        "clips": [],
        "rejected_candidates": [],
        "quality_note": None,
        # Per-job retention honesty flags (additive): True when the
        # retention bar could not be applied to (some) selected clips
        # because no/partial transcript was available. Per-clip copies
        # live on spikes/clips/rejected_candidates.
        "retention_unverified": False,
        "retention_unverified_reason": None,
        # Strict "volume must match chat" echo + explanation when it
        # excluded volume-only moments (incl. the audio fallback).
        "strict_volume_match": bool(settings.get("require_both_signals")),
        "strict_volume_match_note": None,
        # Additive retention contract (see _retention_outcome): True when
        # no transcript was available so the retention bar could not reject
        # anything; retention_outcome distinguishes no_candidates /
        # all_rejected / unverified / selected / selected_with_overflow /
        # strict_no_chat so the UI never mislabels an empty result.
        "retention_outcome": None,
        "timeline": [],        # chat buckets [{t, count}]
        "audio_timeline": [],  # audio RMS buckets [{t, db}] when available
        # True when the platform provided caption tracks for this download.
        "platform_captions": False,
        "_queue_path": None,
        "_clips_dir": None,
        "_caption_path": None,
    }
    with _JOBS_LOCK:
        _JOBS[job["id"]] = job
        # Prune oldest finished jobs so the registry can't grow forever.
        finished = [j for j in _JOBS.values() if j["status"] in ("done", "error")]
        while len(_JOBS) > MAX_JOBS_KEPT and finished:
            _JOBS.pop(finished.pop(0)["id"], None)
    return job


def _get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _JOBS_LOCK:
        return _JOBS.get(job_id)


def _update_job(job: Dict[str, Any], **fields: Any) -> None:
    with _JOBS_LOCK:
        job.update(fields)
        if "stage" in fields:
            job["status"] = fields["stage"]
            if "stage_label" not in fields:
                job["stage_label"] = STAGE_LABELS.get(fields["stage"], fields["stage"])


def _public_job(job: Dict[str, Any]) -> Dict[str, Any]:
    with _JOBS_LOCK:
        return {k: v for k, v in job.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Settings validation
# ---------------------------------------------------------------------------

class ValidationError(ValueError):
    pass


def _check_number(name: str, value: Any, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"settings.{name} must be a number.")
    value = float(value)
    if not math.isfinite(value) or not (lo <= value <= hi):
        raise ValidationError(f"settings.{name} must be between {lo:g} and {hi:g}.")
    return value


def _check_int(name: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        # Accept integral floats (JSON clients sometimes send 5.0).
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise ValidationError(f"settings.{name} must be a whole number.")
    if not (lo <= value <= hi):
        raise ValidationError(f"settings.{name} must be between {lo} and {hi}.")
    return value


def validate_settings(raw: Any) -> Dict[str, Any]:
    """Merge user settings over defaults, rejecting out-of-range values."""
    settings = dict(DEFAULT_SETTINGS)
    if raw is None:
        return settings
    if not isinstance(raw, dict):
        raise ValidationError("settings must be an object.")
    if "before" in raw:
        settings["before"] = _check_number("before", raw["before"], 0, 120)
    if "after" in raw:
        settings["after"] = _check_number("after", raw["after"], 0, 120)
    if settings["before"] + settings["after"] < 1:
        raise ValidationError("settings.before + settings.after must be at least 1 second.")
    if "multiplier" in raw:
        settings["multiplier"] = _check_number("multiplier", raw["multiplier"], 1.0, 20.0)
    if "min_msgs" in raw:
        settings["min_msgs"] = _check_int("min_msgs", raw["min_msgs"], 1, 1000)
    if "top" in raw:
        settings["top"] = _check_int("top", raw["top"], 1, 20)
    if "max_height" in raw:
        settings["max_height"] = _check_int("max_height", raw["max_height"], 144, 2160)
    if "mode" in raw:
        if raw["mode"] not in ("split", "blur", "crop"):
            raise ValidationError('settings.mode must be "split", "blur" or "crop".')
        settings["mode"] = raw["mode"]
    for key, allowed in (
        ("captions", ("off", "auto", "whisper")),
        ("caption_style", ("reference", "bold", "minimal")),
        ("motion", ("off", "subtle", "bold")),
    ):
        if key in raw:
            if raw[key] not in allowed:
                raise ValidationError(
                    f"settings.{key} must be one of: {', '.join(allowed)}."
                )
            settings[key] = raw[key]
    if "caption_highlight" in raw:
        if not isinstance(raw["caption_highlight"], bool):
            raise ValidationError("settings.caption_highlight must be true or false.")
        settings["caption_highlight"] = raw["caption_highlight"]
    # Accept both spellings; invalid colours fall back to yellow rather
    # than failing the job (normalise_highlight_colour).
    for key in ("caption_highlight_color", "caption_highlight_colour"):
        if key in raw:
            colour = normalise_highlight_colour(raw[key])
            settings["caption_highlight_color"] = colour
            settings["caption_highlight_colour"] = colour
    if "require_both_signals" in raw:
        if not isinstance(raw["require_both_signals"], bool):
            raise ValidationError("settings.require_both_signals must be true or false.")
        settings["require_both_signals"] = raw["require_both_signals"]
    if "volume_sensitivity" in raw:
        settings["volume_sensitivity"] = _check_number(
            "volume_sensitivity", raw["volume_sensitivity"], 1.0, 10.0)
    if "retention_threshold" in raw:
        settings["retention_threshold"] = _check_number(
            "retention_threshold", raw["retention_threshold"], 0.0, 100.0)
    return settings


# ---------------------------------------------------------------------------
# Pipeline (module-level functions so tests can monkeypatch them)
# ---------------------------------------------------------------------------

def _signal_fields(source: str, multiplier: Any,
                   carrier: Any = None) -> Dict[str, Any]:
    """signals/chat_score/volume_score/combined_score for a spike or clip.

    Pre-fusion defaults are honest about what was measured: a chat window is
    signals=["chat"] with chat_score=its multiplier; an audio window is
    signals=["volume"] with volume_score=its multiplier; combined_score is
    null until src/fusion.py (fuse_spikes) is wired in by the coordinator,
    at which point fused windows/queue entries may carry all fields and
    they are passed through via ``carrier`` (window object or queue dict).
    """
    def _get(name):
        if carrier is None:
            return None
        if isinstance(carrier, dict):
            return carrier.get(name)
        return getattr(carrier, name, None)

    signals = _get("signals")
    if signals not in (["chat"], ["chat", "volume"], ["volume"], []):
        signals = ["volume"] if source == "audio" else ["chat"]
    chat_score = _get("chat_score")
    if chat_score is None and source == "chat":
        chat_score = multiplier
    volume_score = _get("volume_score")
    if volume_score is None and source == "audio":
        volume_score = multiplier
    tier = _get("tier")
    if tier not in (1, 2, 3):
        # Pre-fusion defaults: chat windows are tier 2, audio-only tier 3.
        # Tier 1 (volume+chat) only comes from fuse_spikes.
        tier = 3 if source == "audio" else 2
    priority_label = _get("priority_label") or (
        "Transcript moment" if source == "transcript" else {
            # Same strings as src/fusion.py _PRIORITY_LABELS.
            1: "Chat + volume", 2: "Chat only", 3: "Volume only",
        }[tier])
    return {
        "signals": signals,
        "chat_score": chat_score,
        "volume_score": volume_score,
        "combined_score": _get("combined_score"),
        "tier": tier,
        "priority_label": priority_label,
    }


def _sort_windows(windows: List[SpikeWindow]) -> List[SpikeWindow]:
    """Queue order: tier ascending, then combined score descending
    (multiplier stands in until fusion supplies combined_score)."""
    def key(w: SpikeWindow):
        fields = _signal_fields(getattr(w, "source", "chat"), w.multiplier, w)
        score = fields["combined_score"]
        return (fields["tier"], -(score if score is not None else w.multiplier))
    return sorted(windows, key=key)


def _spike_dict(window: SpikeWindow) -> Dict[str, Any]:
    source = getattr(window, "source", "chat")
    return {
        "id": window.id,
        "peak_time": window.peak_time,
        "clip_start": window.clip_start,
        "clip_end": window.clip_end,
        "multiplier": window.multiplier,
        "message_count": window.message_count,
        "sample_messages": list(window.sample_messages),
        "source": source,
        **_signal_fields(source, window.multiplier, window),
    }


def _chat_timeline(messages: List[ChatMessage], duration: Optional[float]) -> List[Dict[str, Any]]:
    """Chat messages per time bucket (<= ~160 points)."""
    if not messages:
        return []
    span = max(duration or 0.0, max(m.time for m in messages), 1.0)
    bucket = max(2.0, math.ceil(span / 160.0))
    num = int(math.ceil(span / bucket))
    counts = [0] * num
    for m in messages:
        idx = min(num - 1, max(0, int(m.time // bucket)))
        counts[idx] += 1
    return [{"t": round(i * bucket, 2), "count": c} for i, c in enumerate(counts)]


def _audio_timeline(windows: List[SpikeWindow]) -> List[Dict[str, Any]]:
    """Approximate timeline from audio spikes (count = volume multiplier).

    This is NOT chat activity; the job's source="audio" labels it as such.
    """
    return [
        {"t": w.peak_time, "count": w.multiplier}
        for w in sorted(windows, key=lambda w: w.peak_time)
    ]


# Upper bound on candidate windows sent to Whisper. The candidate pool
# itself is capped at max(top*4, 20) <= 80 by fusion, so in practice
# every pooled candidate is transcribed; the bound only guards direct
# callers with a larger list (stride-sampled, see below).
MAX_TRANSCRIBE_WINDOWS = 80


def _resolve_captions(job: Dict[str, Any], video_path: Path,
                      windows: Optional[List[SpikeWindow]] = None):
    """Return (cues, status, note, transcript_coverage).

    ``transcript_coverage`` is None when cues cover the whole video
    (platform captions / full transcription) or when no transcription
    happened at all; otherwise it is the list of (start, end) spans
    actually transcribed, so selection can mark candidates outside
    them retention-unverified instead of vetoing them as low-speech.

    Platform captions first in auto mode. Without them (typical Twitch
    VOD), transcribe only candidate windows with optional faster-whisper
    when installed, so retention scoring has real speech without
    transcribing a multi-hour VOD. Explicit whisper mode with no
    candidate windows falls back to full transcription. Never fails the
    job: unavailable captions degrade to a labelled 'none' and clips are
    marked retention-unverified.
    """
    mode = job["settings"].get("captions", "auto")
    if mode == "off":
        return [], "none", "Captions off.", None
    caption_path = job.get("_caption_path")
    if mode == "auto" and caption_path and Path(caption_path).is_file():
        text = Path(caption_path).read_text(encoding="utf-8", errors="ignore")
        cues = parse_vtt(text) if str(caption_path).lower().endswith(".vtt") else parse_srt(text)
        if cues:
            return cues, "platform", f"Burning in {len(cues)} platform caption cue(s).", None
    if windows and not job.get("is_demo"):
        # Transcribe the WHOLE candidate pool (bounded by the pool cap,
        # <=80), not just the first 20: candidates beyond an arbitrary
        # transcription cut used to be scored as 'low speech' without
        # ever being heard. If a caller hands us more than the bound,
        # stride-sample across the tier-ranked pool so tail tiers
        # (volume-only) still get transcribed, and report the exact
        # coverage spans so the rest are flagged unverified, not vetoed.
        ranked = list(windows)
        if len(ranked) > MAX_TRANSCRIBE_WINDOWS:
            step = (len(ranked) - 1) / (MAX_TRANSCRIBE_WINDOWS - 1)
            ranked = [ranked[round(i * step)]
                      for i in range(MAX_TRANSCRIBE_WINDOWS)]
        spans = [(max(0.0, w.clip_start - 25.0), w.clip_end + 25.0)
                 for w in ranked]
        _update_job(job, stage="captioning",
                    message="Transcribing speech around candidate moments "
                            "locally (first run downloads the model)…")
        try:
            cues = transcribe_windows(video_path, spans)
        except CaptionsUnavailable as exc:
            return [], "none", f"No captions: {exc}", None
        except Exception:
            return [], "none", "Candidate transcription failed; clips cut without captions.", None
        if cues:
            return cues, "whisper", (
                f"Transcribed {len(cues)} caption cue(s) around candidate "
                "moments with local Whisper."), spans
        # Transcribed and heard no speech: that IS evidence, so return
        # the coverage -- covered candidates are scored (and vetoed as
        # low-speech) rather than labelled unverified.
        return [], "whisper", (
            "No speech detected around candidate moments; "
            "no captions burned in."), spans
    if mode == "whisper":
        _update_job(job, stage="captioning",
                    message="Transcribing speech locally (first run downloads the model)…")
        try:
            cues = transcribe_audio(video_path)
        except CaptionsUnavailable as exc:
            return [], "none", f"No captions: {exc}", None
        except Exception:
            return [], "none", "Transcription failed; clips cut without captions.", None
        if cues:
            return cues, "whisper", f"Burning in {len(cues)} transcribed caption cue(s).", None
        # Full transcription heard no speech anywhere: covered, scored.
        return [], "whisper", "No speech detected; no captions burned in.", [(0.0, 1e18)]
    return [], "none", ("No platform captions available for this video; "
                         "install faster-whisper for local candidate transcription."), None


def _selection_status(item: Dict[str, Any]) -> str:
    """Additive per-candidate label for rejected_candidates entries.

    A moment that passed the retention bar but ranked below the clip limit
    is overflow, not a bar failure, and must not be presented as one.
    """
    if item.get("selection_status") in (
            "passed_overflow", "below_bar", "unverified", "near_duplicate"):
        return str(item["selection_status"])
    if item.get("retention_unverified"):
        return "unverified"
    if any("near-duplicate" in str(r).lower()
           for r in item.get("rejection_reasons") or []):
        return "near_duplicate"
    return "passed_overflow" if item.get("retention_passed") is True else "below_bar"


def _retention_outcome(selected_count: int, rejected: List[Dict[str, Any]],
                       unverified: bool) -> str:
    """One-word summary of how retention selection ended, for the UI.

    no_candidates (nothing crossed the spike threshold) is deliberately
    distinct from all_rejected (candidates existed, none cleared the bar)
    and from selected_with_overflow (some passed but were not cut).
    """
    if selected_count:
        if unverified:
            return "unverified"
        if any(_selection_status(item) == "passed_overflow" for item in rejected):
            return "selected_with_overflow"
        return "selected"
    if rejected:
        if all(_selection_status(item) == "passed_overflow" for item in rejected):
            return "passed_overflow"
        return "all_rejected"
    return "no_candidates"


def _finish_without_clips(job: Dict[str, Any], source: str,
                          timeline: List[Dict[str, Any]],
                          audio_timeline: Optional[List[Dict[str, Any]]],
                          outcome: str, note: str) -> None:
    """Finish a job with no clips for a stated reason (strict mode)."""
    _update_job(job, stage="done", source=source, spikes=[], clips=[],
                rejected_candidates=[], quality_note=note,
                retention_unverified=False, retention_unverified_reason=None,
                retention_outcome=outcome,
                strict_volume_match=True, strict_volume_match_note=note,
                timeline=timeline, audio_timeline=audio_timeline or [],
                message=note)


def _finish_with_windows(job: Dict[str, Any], video_path: Path,
                         windows: List[SpikeWindow], source: str,
                         timeline: List[Dict[str, Any]],
                         audio_timeline: Optional[List[Dict[str, Any]]] = None,
                         fused: Optional[List[Any]] = None,
                         duration: Optional[float] = None,
                         allow_transcript: bool = True,
                         strict_note: Optional[str] = None) -> None:
    """Retention-score candidates, cut only those that pass, explain rest."""
    settings = job["settings"]
    fused_by_id = {f.window.id: f.to_dict() for f in (fused or [])}
    if fused:
        windows = [f.window for f in fused]
    cues, captions_status, caption_note, coverage = _resolve_captions(
        job, video_path, windows)
    _update_job(job, stage="detecting_chat" if source == "chat" else "detecting_audio",
                message=("Scoring candidate moments for retention "
                         "(speech, hook, story, chat, volume)…" if cues else
                         "No transcript available, so retention cannot be "
                         "verified; ranking candidates by chat/volume only…"))
    selected, retention_by_id, rejected, quality_note = _evaluate_candidates_impl(
        windows, fused_by_id, cues, source, duration,
        top=settings["top"],
        threshold=float(settings.get("retention_threshold", DEFAULT_THRESHOLD)),
        allow_transcript=allow_transcript,
        transcript_coverage=coverage)
    # Honest retention state: without a transcript (or for candidates
    # outside the transcribed spans) the bar rejected nothing, whatever
    # the threshold setting says. Selection flags those candidates
    # explicitly; transcribed silence is scored, not unverified.
    # The per-job flag describes the clips actually cut (or, when none
    # were, the candidates): unverified overflow behind verified
    # selections is reported in quality_note, not by mislabelling
    # verified clips as unverified.
    _flag_pool = list(retention_by_id.values()) or list(rejected)
    unverified_reason = next(
        (data.get("retention_unverified_reason") or quality_note
         for data in _flag_pool
         if data.get("retention_unverified")), None)
    unverified = unverified_reason is not None
    rejected = [{**item, "selection_status": _selection_status(item)}
                for item in rejected]
    outcome = _retention_outcome(len(selected), rejected, unverified)
    if outcome == "no_candidates":
        # Selection's generic note ("no moment passed the bar" / the
        # unverified explanation) would mislabel a job where nothing even
        # crossed the spike threshold; the empty-state message says so.
        quality_note = None
    spikes = []
    for win in selected:
        d = _spike_dict(win)
        fused_d = fused_by_id.get(win.id, {})
        for key in ("signals", "tier", "priority_label", "chat_score",
                    "volume_score", "combined_score", "audio_peak_time",
                    "source"):
            if key in fused_d:
                d[key] = fused_d[key]
        # Additive fused fields (e.g. topic/context) pass through too.
        for key, value in fused_d.items():
            d.setdefault(key, value)
        # All retention fields pass through unchanged, including
        # topic_label/context_reason and future additive fields.
        d.update(retention_by_id.get(win.id, {}))
        d.setdefault("retention_unverified", False)
        d.setdefault("retention_unverified_reason", None)
        d.setdefault("topic_label", None)
        d.setdefault("context_reason", None)
        spikes.append(d)
    _update_job(job, source=source, spikes=spikes,
                timeline=timeline, audio_timeline=audio_timeline or [],
                rejected_candidates=rejected, quality_note=quality_note,
                retention_unverified=bool(unverified),
                retention_unverified_reason=unverified_reason,
                retention_outcome=outcome,
                strict_volume_match=bool(settings.get("require_both_signals")),
                strict_volume_match_note=strict_note)
    if not selected:
        if rejected and quality_note:
            # Candidates existed and the bar (not the spike threshold)
            # is why nothing was cut.
            message = quality_note
        elif source == "chat":
            message = (
                "Chat replay was loaded, but no chat spikes passed the threshold, "
                "so no clips were cut. Try lowering the multiplier or min messages "
                "and run it again."
            )
        else:
            message = (
                "No audio-energy peaks were found, so no clips were cut. "
                "The video may have no audio track, or be uniformly quiet/loud."
            )
        _update_job(job, stage="done", message=message, clips=[])
        return

    clips_dir = WEB_OUTPUT_DIR / job["id"] / "clips"
    kind = "chat spike" if source == "chat" else "audio peak"
    _update_job(job, stage="cutting",
                message=(f"Cutting {len(selected)} vertical clip(s) — retention "
                         f"unverified (no transcript, so the bar did not apply)… "
                         f"{caption_note}" if unverified else
                         f"Cutting {len(selected)} vertical clip(s) that passed "
                         f"the retention bar… {caption_note}"))
    queue_path = build_review_queue(
        video_path=video_path, windows=selected,
        output_dir=clips_dir, mode=settings["mode"],
        fused_by_id=fused_by_id, caption_cues=cues,
        captions_status=captions_status,
        caption_style=settings.get("caption_style", "reference"),
        caption_highlight=settings.get("caption_highlight", True),
        caption_highlight_color=settings.get(
            "caption_highlight_color", DEFAULT_HIGHLIGHT_COLOUR),
        motion=settings.get("motion", "off"),
        source_title=job.get("_source_title", ""),
        streamer=job.get("_streamer", ""),
        platform=job.get("_platform_name", ""),
        retention_by_id=retention_by_id,
    )
    queue = json.loads(Path(queue_path).read_text(encoding="utf-8"))
    clips = []
    for item in queue:
        filename = Path(str(item.get("filename", ""))).name
        stem = Path(filename).stem

        def _sidecar_url(ext: str, queue_key: str) -> Optional[str]:
            named = Path(str(item.get(queue_key, ""))).name
            candidate = named if named.endswith(ext) else f"{stem}{ext}"
            if candidate and (clips_dir / candidate).is_file():
                return f"/api/jobs/{job['id']}/clips/{quote(candidate)}"
            return None

        captions_status_item = item.get("captions_status")
        if captions_status_item not in ("platform", "whisper", "none"):
            captions_status_item = "none"
        clip = {
            "id": item.get("id"),
            "filename": filename,
            "peak_time": item.get("peak_time"),
            "clip_start": item.get("clip_start"),
            "clip_end": item.get("clip_end"),
            "duration": item.get("duration"),
            "multiplier": item.get("multiplier"),
            "message_count": item.get("message_count"),
            "caption": item.get("caption"),
            "hooks": item.get("hooks") or [],
            "hashtags": item.get("hashtags") or [],
            "post_caption": item.get("post_caption"),
            "status": item.get("status", "pending_review"),
            "source": item.get("source", source),
            "video_url": f"/api/jobs/{job['id']}/clips/{quote(filename)}",
            **_signal_fields(item.get("source", source), item.get("multiplier"), item),
            **{k: item.get(k) for k in _RETENTION_FIELDS if k in item},
            "captions_status": captions_status_item,
            "srt_url": _sidecar_url(".srt", "srt_filename"),
            "vtt_url": _sidecar_url(".vtt", "vtt_filename"),
        }
        # Additive queue fields (topic_label, context_reason, caption
        # highlight config, future retention fields) pass through
        # unchanged; only server-side paths stay behind.
        for key, value in item.items():
            if key not in clip and key not in (
                    "source_video", "clip_file", "srt_filename",
                    "vtt_filename"):
                clip[key] = value
        clip.setdefault("retention_unverified", False)
        clip.setdefault("retention_unverified_reason", None)
        clip.setdefault("topic_label", None)
        clip.setdefault("context_reason", None)
        clips.append(clip)
    if unverified:
        done_message = (
            f"Done — {len(clips)} clip(s) were cut. Retention unverified: "
            "the retention bar did not reject any moment for the "
            "unverified clip(s) because speech/hook quality could not "
            f"be checked. {caption_note} Review before publishing.")
    else:
        done_message = (
            f"Done — {len(clips)} clip(s) passed the retention bar and were cut, "
            "ranked by retention score (chat+volume, chat-only and volume-only "
            f"tiers feed that score). {caption_note} Review before publishing.")
        if quality_note:
            done_message += f" {quality_note}"
    if strict_note:
        done_message += f" {strict_note}"
    _update_job(
        job, stage="done", clips=clips, message=done_message,
        _queue_path=str(queue_path), _clips_dir=str(clips_dir),
    )


def _detect_from_chat(job: Dict[str, Any], video_path: Path,
                      messages: List[ChatMessage], duration: float) -> None:
    """Chat present: detect chat spikes only. No silent audio relabelling —
    if nothing passes the threshold we say so (source stays "chat")."""
    settings = job["settings"]
    _update_job(job, stage="detecting_chat",
                message=f"Loaded {len(messages)} chat message(s). "
                        "Detecting chat spikes and volume peaks…")
    windows = detect_chat_spikes(
        messages,
        before_seconds=settings["before"],
        after_seconds=settings["after"],
        multiplier_threshold=settings["multiplier"],
        min_bucket_messages=settings["min_msgs"],
        video_duration=duration,
    )
    # Volume is measured too (audio_timeline + fusion input), but when chat
    # data exists volume spikes only boost corresponding chat spikes — they
    # never create audio-only clips. fuse_spikes (src/fusion.py) is wired in
    # by the coordinator at exactly this point; until then chat windows pass
    # through with signals=["chat"] and combined_score=null. A failure to
    # read audio must not sink an otherwise good chat job.
    audio_timeline: List[Dict[str, Any]] = []
    audio_windows: List[SpikeWindow] = []
    try:
        audio_windows, audio_timeline = detect_audio_energy_spikes_with_timeline(
            video_path=video_path,
            before_seconds=settings["before"],
            after_seconds=settings["after"],
            top_n=max(settings["top"] * 4, 20),
            video_duration=duration,
        )
        _update_job(job, _audio_windows=[_spike_dict(w) for w in audio_windows])
    except Exception:
        audio_timeline = []
    if not windows and settings.get("require_both_signals"):
        # Strict mode: volume-only moments are never cut, and there is no
        # chat spike for a volume peak to match. Say that plainly instead
        # of a generic "no spikes" (volume peaks may well exist).
        note = (
            "No chat spikes crossed the threshold, and strict mode "
            "(\"volume must match chat\") excludes volume-only clips, so "
            "nothing was cut"
            + (" even though volume peaks were found. " if audio_windows
               else ". ")
            + "Lower the spike multiplier, or turn strict mode off to let "
              "volume-only clips fill the slots.")
        _finish_without_clips(job, "chat", _chat_timeline(messages, duration),
                              audio_timeline, "strict_no_chat", note)
        return
    # Priority tiers: 1 chat+volume, 2 chat-only, 3 volume-only filling
    # remaining slots (strict toggle excludes tier 3). Pool is capped at
    # max(top*4, 20): a busy VOD can have 100+ chat spikes, and every
    # pooled candidate needs transcript coverage to be scored fairly.
    # Fuse uncapped, then allocate per tier so chat spikes cannot fill
    # the pool and starve tier-3 volume-only moments before scoring.
    fused = fuse_spikes(
        windows, audio_windows,
        min_volume_multiplier=settings.get("volume_sensitivity", 1.5),
        require_correspondence=bool(settings.get("require_both_signals")),
        max_clips=None,
    )
    _pool = allocate_candidate_pool(
        [f.window for f in fused],
        {f.window.id: f.to_dict() for f in fused},
        max(settings["top"] * 4, 20))
    _pool_ids = {w.id for w in _pool}
    fused = [f for f in fused if f.window.id in _pool_ids]
    _finish_with_windows(
        job, video_path, [f.window for f in fused], "chat",
        _chat_timeline(messages, duration),
        audio_timeline=audio_timeline, fused=fused, duration=duration,
        allow_transcript=not settings.get("require_both_signals"),
        strict_note=(
            'Strict mode ("volume must match chat") is on: volume-only '
            "(tier 3) moments were excluded; volume only boosts a "
            "matching chat spike."
            if settings.get("require_both_signals") else None))


def _detect_from_audio(job: Dict[str, Any], video_path: Path, duration: float,
                       reason: str) -> None:
    """Audio-energy fallback, used only when chat is unavailable/empty."""
    settings = job["settings"]
    _update_job(
        job, stage="detecting_audio",
        message=(f"{reason} Falling back to audio-energy peak detection — "
                 "clips will be labelled audio-based, not chat-based."),
    )
    windows, audio_timeline = detect_audio_energy_spikes_with_timeline(
        video_path=video_path,
        before_seconds=settings["before"],
        after_seconds=settings["after"],
        top_n=max(settings["top"] * 4, 20),
        video_duration=duration,
    )
    if settings.get("require_both_signals"):
        # Strict mode honoured in the fallback too: with no chat replay
        # there is nothing for a volume spike to match, so no volume-only
        # clips are cut. The timeline still shows the peaks that were
        # excluded, and the note explains how to get clips anyway.
        note = (
            f"{reason} Strict mode (\"volume must match chat\") is on, and "
            "without chat replay no volume spike can match a chat spike, "
            "so no clips were cut"
            + (" even though audio peaks were found. " if windows else ". ")
            + "Turn strict mode off in clip settings to cut volume-only "
              "clips, or use a VOD with chat replay.")
        _finish_without_clips(job, "audio", _audio_timeline(windows),
                              audio_timeline, "strict_no_chat", note)
        return
    fused = fuse_spikes([], windows,
                        min_volume_multiplier=settings.get("volume_sensitivity", 1.5),
                        max_clips=max(settings["top"] * 4, 20))
    _finish_with_windows(job, video_path, [f.window for f in fused], "audio",
                         _audio_timeline(windows), audio_timeline=audio_timeline,
                         fused=fused, duration=duration)


def friendly_download_error(exc: Exception, info: Optional[PlatformInfo]) -> str:
    """Map a downloader failure to a clear message.

    Never returns raw exception text: yt-dlp output can contain the full URL
    (including any token in its query string).
    """
    text = str(exc).lower()
    platform = info.display_name if info else "that site"
    if "private" in text:
        return f"That {platform} video is private, so it can't be downloaded."
    if "sign in" in text or "login" in text or "log in" in text or "age" in text \
            or "cookies" in text or "members-only" in text or "join this channel" in text:
        return (f"That {platform} video requires sign-in (age-restricted, members-only, "
                "or login-walled), so it can't be downloaded here.")
    if "is live" in text or "live event" in text or "currently live" in text \
            or "premieres in" in text or "will begin" in text:
        return ("That stream appears to still be live (or not started yet). "
                "Wait for it to finish, then paste the VOD link.")
    if "unsupported url" in text or "no suitable extractor" in text \
            or "unable to extract" in text:
        return (f"yt-dlp doesn't support that link. Try a direct VOD/video link "
                f"from {platform}, or another platform.")
    if "unavailable" in text or "removed" in text or "not found" in text \
            or "404" in text or "deleted" in text:
        return f"That {platform} video is unavailable, removed, or the link is wrong."
    if "ffmpeg" in text or "ffprobe" in text:
        return "ffmpeg/ffprobe is not available on this machine; install ffmpeg and retry."
    return (f"Download from {platform} failed. Check the link is a public VOD/video "
            "you own or have permission to clip, then try again.")


def run_url_pipeline(job: Dict[str, Any], url: str, info: PlatformInfo) -> None:
    settings = job["settings"]
    job_dir = WEB_OUTPUT_DIR / job["id"]
    _update_job(job, stage="downloading",
                message=f"Downloading from {info.display_name}… "
                        "(only clip streams you own or have permission for)")
    try:
        video_path, chat_path, caption_path = download_stream_chat_and_captions(
            url=url, work_dir=job_dir / "source", max_height=settings["max_height"],
        )
    except Exception as exc:  # mapped below; raw text never reaches the client
        raise RuntimeError(friendly_download_error(exc, info)) from None
    # Platform caption sidecar (if any) for the captions integration; the
    # local path stays server-side, only availability is exposed.
    _update_job(job, platform_captions=caption_path is not None,
                _caption_path=str(caption_path) if caption_path else None)
    # Source title/streamer for per-clip Instagram captions (info.json
    # sidecar; empty when unavailable, never invented).
    meta = load_source_metadata(Path(video_path))
    _update_job(job, _source_title=meta.get("source_title", ""),
                _streamer=meta.get("streamer", ""),
                _platform_name=meta.get("platform") or info.display_name)

    try:
        duration = get_video_duration(video_path)
    except Exception:
        raise RuntimeError(
            "Downloaded a file but couldn't read it with ffprobe. "
            "Check ffmpeg is installed, or try a lower max height."
        ) from None

    messages: List[ChatMessage] = []
    if chat_path is not None:
        chat_path = Path(chat_path)
        if chat_path.name.endswith(".live_chat.json"):
            messages = parse_youtube_live_chat(chat_path)
        else:
            messages = load_chat_log(chat_path)

    if messages:
        _detect_from_chat(job, Path(video_path), messages, duration)
    elif chat_path is not None:
        _detect_from_audio(job, Path(video_path), duration,
                           "A chat replay file was downloaded but it was empty.")
    elif info.chat_support == "twitch_optional":
        _detect_from_audio(
            job, Path(video_path), duration,
            "Twitch chat replay could not be retrieved for this VOD.",
        )
    elif info.chat_support == "youtube_replay":
        _detect_from_audio(job, Path(video_path), duration,
                           "This YouTube video has no chat replay available.")
    else:
        _detect_from_audio(job, Path(video_path), duration,
                           f"{info.display_name} doesn't provide chat replay here.")


def run_demo_pipeline(job: Dict[str, Any]) -> None:
    job_dir = WEB_OUTPUT_DIR / job["id"]
    _update_job(job, stage="downloading", stage_label="Preparing demo",
                message="Generating the synthetic demo stream and chat (no download)…")
    video_path, chat_path = create_synthetic_demo_assets(job_dir / "source")
    duration = get_video_duration(video_path)
    messages = load_chat_log(chat_path)
    _detect_from_chat(job, Path(video_path), messages, duration)


def _run_job(job_id: str, url: Optional[str], info: Optional[PlatformInfo]) -> None:
    job = _get_job(job_id)
    if job is None:
        return
    try:
        if job["type"] == "demo":
            run_demo_pipeline(job)
        else:
            run_url_pipeline(job, url or "", info)  # type: ignore[arg-type]
    except Exception as exc:
        # Pipeline stages raise already-friendly RuntimeErrors; anything else
        # gets a generic message so internals/URLs never leak to the client.
        message = str(exc) if isinstance(exc, RuntimeError) and str(exc) else \
            "Something went wrong while processing this job. Check the server log."
        print(f"[webapp] job {job_id} failed: {type(exc).__name__}")
        _update_job(job, stage="error", error=message, message=message)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "ffmpeg": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
        "yt_dlp": bool(shutil.which("yt-dlp") or importlib.util.find_spec("yt_dlp")),
        # Twitch chat is built in (GraphQL); key kept for the frontend.
        "chat_downloader": True,
        "twitch_chat": True,
    }


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

_JOB_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)$")
_CLIP_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)/clips/(.+)$")
_PUBLISH_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)/publish-dry-run$")


class Handler(BaseHTTPRequestHandler):
    server_version = "StreamClipper/1.0"
    protocol_version = "HTTP/1.1"

    # -- plumbing -----------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:
        # Log method + path only: query strings can contain pasted URLs with
        # tokens, and must never land in the server log.
        path = urlparse(self.path).path
        print(f"[webapp] {self.command} {path}")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        length_raw = self.headers.get("Content-Length")
        if length_raw is None:
            self._error(400, "Request body required (JSON).")
            return None
        try:
            length = int(length_raw)
        except ValueError:
            self._error(400, "Invalid Content-Length.")
            return None
        if length < 0 or length > MAX_BODY_BYTES:
            self.close_connection = True  # body left unread; don't reuse socket
            self._error(413, f"Request body too large (max {MAX_BODY_BYTES} bytes).")
            return None
        raw = self.rfile.read(length) if length else b""
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            self._error(400, "Request body must be valid JSON.")
            return None
        if not isinstance(data, dict):
            self._error(400, "Request body must be a JSON object.")
            return None
        return data

    # -- static frontend ------------------------------------------------------
    def _serve_static(self, rel_path: str) -> None:
        rel = unquote(rel_path).lstrip("/")
        if rel in ("", "index.html"):
            rel = "index.html"
        root = FRONTEND_DIR.resolve()
        target = (root / rel).resolve()
        if root != target and root not in target.parents:
            self._error(404, "Not found.")
            return
        if not target.is_file():
            if rel == "index.html":
                self._error(404, "Frontend not found (frontend/index.html is missing). "
                                 "The API is still available under /api/.")
            else:
                self._error(404, "Not found.")
            return
        data = target.read_bytes()
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    # -- clip files (with Range support for browser seeking) -----------------
    def _serve_clip(self, job_id: str, filename_raw: str) -> None:
        job = _get_job(job_id)
        if job is None:
            self._error(404, "Job not found.")
            return
        filename = Path(unquote(filename_raw)).name  # basename only, no traversal
        known = set()
        for clip in job.get("clips", []):
            known.add(clip.get("filename"))
            for key in ("srt_url", "vtt_url"):
                if clip.get(key):
                    known.add(Path(unquote(clip[key])).name)
        clips_dir = job.get("_clips_dir")
        if (Path(filename).suffix.lower() not in (".mp4", ".srt", ".vtt")
                or filename not in known or not clips_dir):
            self._error(404, "Clip not found for this job.")
            return
        root = Path(clips_dir).resolve()
        target = (root / filename).resolve()
        if root not in target.parents or not target.is_file():
            self._error(404, "Clip not found for this job.")
            return

        size = target.stat().st_size
        start, end, status = 0, size - 1, 200
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match or (not match.group(1) and not match.group(2)):
                self._send_range_error(size)
                return
            if match.group(1) == "":  # suffix range: last N bytes
                start = max(0, size - int(match.group(2)))
            else:
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else size - 1
            end = min(end, size - 1)
            if start > end or start >= size:
                self._send_range_error(size)
                return
            status = 206

        length = end - start + 1
        content_types = {".mp4": "video/mp4", ".srt": "application/x-subrip",
                         ".vtt": "text/vtt"}
        self.send_response(status)
        self.send_header("Content-Type",
                         content_types.get(Path(filename).suffix.lower(),
                                           "application/octet-stream"))
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command == "HEAD":
            return
        with target.open("rb") as fh:
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _send_range_error(self, size: int) -> None:
        body = json.dumps({"error": "Invalid Range header."}).encode("utf-8")
        self.send_response(416)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Range", f"bytes */{size}")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    # -- API ------------------------------------------------------------------
    def _api_platform(self, query: str) -> None:
        params = parse_qs(query)
        url = (params.get("url") or [""])[0]
        info = detect_platform(url)
        if info.error:
            payload = info.to_dict()
            payload["error"] = info.error
            self._send_json(400, payload)
            return
        self._send_json(200, info.to_dict())

    def _api_create_job(self) -> None:
        data = self._read_json_body()
        if data is None:
            return
        job_type = data.get("type")
        if job_type not in ("url", "demo"):
            self._error(400, 'type must be "url" or "demo".')
            return
        try:
            settings = validate_settings(data.get("settings"))
        except ValidationError as exc:
            self._error(400, str(exc))
            return

        info: Optional[PlatformInfo] = None
        url: Optional[str] = None
        if job_type == "url":
            url = data.get("url")
            if not isinstance(url, str) or not url.strip():
                self._error(400, "url is required for type \"url\".")
                return
            url = url.strip()
            info = detect_platform(url)
            if info.error:
                payload = info.to_dict()
                self._send_json(400, payload)
                return
            platform = info.to_dict()
        else:
            platform = {
                "platform": "demo",
                "display_name": "Synthetic demo",
                "chat_support": "demo_chat",
                "is_live_channel": False,
                "error": None,
                "note": "Synthetic stream + chat generated locally; clips are chat-based.",
                "host": "",
                "is_valid": True,
            }

        job = _new_job(job_type, settings, platform)
        thread = threading.Thread(
            target=_run_job, args=(job["id"], url, info), daemon=True,
            name=f"clip-job-{job['id']}",
        )
        thread.start()
        self._send_json(201, {"id": job["id"], "status": "queued"})

    def _api_publish_dry_run(self, job_id: str) -> None:
        job = _get_job(job_id)
        if job is None:
            self._error(404, "Job not found.")
            return
        data = self._read_json_body()
        if data is None:
            return
        clip_id = data.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id:
            self._error(400, "clip_id is required.")
            return
        if job["status"] != "done" or not job.get("_queue_path"):
            self._error(409, "Job has no finished clips to publish (dry-run).")
            return
        if clip_id not in {c.get("id") for c in job.get("clips", [])}:
            self._error(404, "Clip not found for this job.")
            return
        try:
            # Dry-run ONLY. There is intentionally no live publish path here.
            result = publish_reel_from_queue(
                queue_path=Path(job["_queue_path"]), clip_id=clip_id, dry_run=True,
            )
        except Exception:
            self._error(400, "Dry-run publish failed for that clip.")
            return
        self._send_json(200, result)

    # -- routing ----------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/health":
            self._send_json(200, health())
        elif path == "/api/platform":
            self._api_platform(parsed.query)
        elif (m := _JOB_RE.match(path)):
            job = _get_job(m.group(1))
            if job is None:
                self._error(404, "Job not found.")
            else:
                self._send_json(200, _public_job(job))
        elif (m := _CLIP_RE.match(path)):
            self._serve_clip(m.group(1), m.group(2))
        elif path == "/" or path == "/index.html":
            self._serve_static("index.html")
        elif path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
        elif path.startswith("/api/"):
            self._error(404, "Unknown API route.")
        else:
            self._error(404, "Not found.")

    do_HEAD = do_GET

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/jobs":
            self._api_create_job()
        elif (m := _PUBLISH_RE.match(path)):
            self._api_publish_dry_run(m.group(1))
        elif path.startswith("/api/"):
            self.close_connection = True  # request body (if any) left unread
            self._error(404, "Unknown API route.")
        else:
            self.close_connection = True
            self._error(404, "Not found.")

    def _method_not_allowed(self) -> None:
        self.close_connection = True
        self._error(405, "Method not allowed.")

    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="stream-clipper local web UI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address (default 127.0.0.1, local only)")
    args = parser.parse_args(argv)

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"WARNING: binding to {args.host} exposes this tool beyond your "
              "machine. It has no authentication; only do this on a trusted network.")
    server = create_server(args.host, args.port)
    print(f"stream-clipper web UI: http://{args.host}:{args.port}/  (Ctrl+C to stop)")
    print(f"health: {health()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
