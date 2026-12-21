"""Retention-first candidate selection shared by the web UI and CLI.

Tier priority (1 chat+volume > 2 chat > 3 volume) remains a signal
inside the retention score, but the quality threshold vetoes every
tier: a loud, speechless or production-talk moment is rejected even if
it is the biggest spike in the stream. When no transcript is available
speech/hook quality cannot be verified, so candidates keep tier order
and are honestly labelled retention_unverified.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .detect_spikes import SpikeWindow
from .retention import DEFAULT_THRESHOLD, propose_transcript_windows, refine_window, score_candidate

_RETENTION_FIELDS = (
    "retention_score", "retention_breakdown", "retention_passed",
    "retention_threshold", "retention_reasons", "rejection_reasons",
    "hook_text", "transcript_excerpt", "word_count", "words_per_second",
    "unique_ratio", "retention_unverified", "window_refinement",
)


RETENTION_FIELDS = _RETENTION_FIELDS


def evaluate_candidates(windows: List[SpikeWindow],
                        fused_by_id: Dict[str, Dict[str, Any]],
                        cues: list, source: str,
                        duration: Optional[float],
                        top: int = 5,
                        threshold: float = DEFAULT_THRESHOLD,
                        allow_transcript: bool = True
                        ) -> Tuple[List[SpikeWindow], Dict[str, Dict[str, Any]], list, Optional[str]]:
    """Return (selected_windows, retention_by_id, rejected, quality_note)."""
    threshold = float(threshold)
    pool: List[SpikeWindow] = list(windows)
    if cues and allow_transcript:
        for n, prop in enumerate(
                propose_transcript_windows(cues, duration=duration), start=1):
            peak = float(prop["peak_time"])
            if any(abs(peak - w.peak_time) <= 15.0 for w in pool):
                continue  # spike candidate already covers this moment
            win = SpikeWindow(
                id=f"transcript-{n:03d}-{int(peak)}s",
                peak_time=round(peak, 2),
                clip_start=round(float(prop["start"]), 2),
                clip_end=round(float(prop["end"]), 2),
                peak_rate_per_sec=0.0, baseline_rate_per_sec=0.0,
                multiplier=1.0, message_count=0,
                sample_messages=[str(prop.get("transcript", ""))[:120]],
                source="transcript",
            )
            pool.append(win)
            fused_by_id[win.id] = {
                "signals": [], "tier": 3,
                "priority_label": "Transcript moment",
                "chat_score": 0.0, "volume_score": 0.0,
                "combined_score": 0.0, "audio_peak_time": None,
                "source": "transcript",
            }

    if not cues:
        note = ("Speech and hook quality were not verified because no "
                "transcript was available for this video. Clips are ranked "
                "by chat/volume signals only; enable platform captions or "
                "Whisper captions for retention scoring.")
        retention_by_id = {
            w.id: {
                "retention_score": None, "retention_breakdown": None,
                "retention_passed": None,
                "retention_threshold": threshold,
                "retention_reasons": [note], "rejection_reasons": [],
                "hook_text": "", "transcript_excerpt": "",
                "retention_unverified": True,
            } for w in pool
        }
        return pool[: top], retention_by_id, [], note

    scored = []
    for win in pool:
        fused = fused_by_id.get(win.id, {})
        tier = fused.get("tier") if fused.get("tier") in (1, 2, 3) else (
            3 if getattr(win, "source", "chat") in ("audio", "transcript") else 2)
        new_start, new_end, refinement = refine_window(
            win.clip_start, win.clip_end, win.peak_time, cues,
            duration=duration)
        win.clip_start, win.clip_end = round(new_start, 2), round(new_end, 2)
        signals = fused.get("signals") or []
        if "chat" in signals:
            chat_multiplier: Optional[float] = float(
                fused.get("chat_score") or win.multiplier)
        elif source == "chat":
            chat_multiplier = 0.0  # chat existed and did not spike here
        else:
            chat_multiplier = None  # no chat replay: signal unavailable
        if "volume" in signals:
            volume_multiplier: Optional[float] = float(
                fused.get("volume_score") or win.multiplier)
        elif getattr(win, "source", "") == "transcript":
            volume_multiplier = None
        else:
            volume_multiplier = 0.0
        result = score_candidate(
            start=win.clip_start, end=win.clip_end, peak_time=win.peak_time,
            cues=cues, tier=tier, chat_multiplier=chat_multiplier,
            volume_multiplier=volume_multiplier,
            sample_messages=list(getattr(win, "sample_messages", []) or []),
            threshold=threshold)
        data = result.to_dict()
        data["window_refinement"] = refinement
        data["retention_unverified"] = False
        scored.append((win, tier, data))

    passed = [item for item in scored if item[2]["retention_passed"]]
    # Retention first; tier (already a bonus inside the score) breaks ties.
    passed.sort(key=lambda item: (-(item[2]["retention_score"] or 0),
                                  item[1], item[0].peak_time))
    selected = passed[: top]
    overflow = passed[top:]
    rejected_items = [item for item in scored
                      if not item[2]["retention_passed"]] + overflow
    rejected = []
    for win, tier, data in sorted(
            rejected_items,
            key=lambda item: -(item[2]["retention_score"] or 0))[:10]:
        fused = fused_by_id.get(win.id, {})
        reasons = list(data.get("rejection_reasons") or [])
        if (win, tier, data) in overflow and not reasons:
            reasons = [f"Passed the retention bar but ranked below the "
                       f"top {top} clips."]
        rejected.append({
            "id": win.id, "peak_time": win.peak_time,
            "clip_start": win.clip_start, "clip_end": win.clip_end,
            "tier": tier,
            "priority_label": fused.get("priority_label") or {
                1: "Chat + volume", 2: "Chat only", 3: "Volume only"}[tier],
            "source": fused.get("source", getattr(win, "source", "chat")),
            **{k: data.get(k) for k in _RETENTION_FIELDS},
            "rejection_reasons": reasons,
        })
    retention_by_id = {win.id: data for win, _tier, data in selected}
    if selected:
        note = None
        if rejected:
            failed = sum(1 for item in rejected_items
                         if not item[2]["retention_passed"])
            parts = []
            if failed:
                parts.append(
                    f"{failed} candidate moment(s) were rejected by the "
                    f"retention bar (score below {threshold:g}/100 or not "
                    "enough real speech/hook)")
            if overflow:
                parts.append(
                    f"{len(overflow)} passed the bar but ranked below "
                    f"the top {top}")
            note = "; ".join(parts) + ". See rejected moments for why."
    else:
        note = (
            "No moment in this stream passed the retention bar "
            f"(score {threshold:g}/100 with real speech and a hook), so no "
            "clips were cut rather than outputting weak ones. This usually "
            "means the loud/chat-spiky moments were music, shouting with no "
            "setup or payoff, or production talk. Try a VOD with chat "
            "replay and more talking/story moments, or lower the retention "
            "threshold in settings if you want the best available anyway.")
    return [win for win, _tier, _data in selected], retention_by_id, rejected, note


