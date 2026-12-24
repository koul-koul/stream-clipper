"""Retention-first candidate selection shared by the web UI and CLI.

Candidates are chat spikes (tier 1, "Chat spike") plus, when a
transcript exists, transcript/semantic moments (tier 2, "Transcript
moment") -- the latter are also the only candidates when there is no
chat replay. Volume/loudness is never a candidate source or a
ranking signal (Tanishq, 2026-12-24). The retention quality
threshold vetoes every tier: a speechless or production-talk moment
is rejected however big its chat spike was.

Pool fairness: :func:`allocate_candidate_pool` reserves slots for
transcript moments so a busy chat cannot fill the whole pool and
starve them before they are ever scored.

Transcript coverage: when speech was only transcribed around some
candidate windows (Whisper candidate transcription), pass
``transcript_coverage`` spans to :func:`evaluate_candidates`. A
candidate outside the transcribed spans is *not* vetoed for low speech
-- it was never transcribed -- it is marked ``retention_unverified``
(with ``retention_unverified_reason="not_transcribed"``), ranked by
tier, and only fills slots left after verified passing clips. The same
unverified fallback applies when there is no transcript at all, or the
transcript contains no spoken words at all (e.g. ``[music]``-only
platform captions): speech quality cannot be verified, so nothing is
vetoed on speech grounds. A window that *was* covered and contains
only music/silence is still vetoed -- that is evidence, not absence.

Signal fairness: chat that was available for the job but did not
spike at a candidate scores 0 there, transcript proposals included;
chat unavailable for the whole job is imputed neutrally inside the
retention score (see ``src.retention``). ``volume_available`` is a
deprecated no-op kept for API compatibility.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .detect_spikes import SpikeWindow
from .retention import (
    DEFAULT_THRESHOLD,
    prepare_cues,
    propose_transcript_windows,
    refine_window,
    score_candidate,
)

_RETENTION_FIELDS = (
    "retention_score", "retention_breakdown", "retention_passed",
    "retention_threshold", "retention_reasons", "rejection_reasons",
    "hook_text", "transcript_excerpt", "word_count", "words_per_second",
    "unique_ratio", "retention_unverified", "retention_unverified_reason",
    "retention_unverified_code", "missing_signals", "window_refinement",
    # Topic/context (additive): canonical names, always present on
    # selected/rejected candidates (None when retention omits them).
    "topic_label", "context_reason",
    "topic", "context_summary", "topic_context", "context_completeness",
    "context_score",
)


RETENTION_FIELDS = _RETENTION_FIELDS

_PRIORITY_LABELS = {1: "Chat spike", 2: "Transcript moment"}


def _tier_of(win: SpikeWindow, fused: Dict[str, Any]) -> int:
    """1 = chat spike, 2 = transcript/semantic moment.

    Legacy fused dicts (tier 3 / volume signals / audio source, from
    before 2026-12-24) normalise to tier 2: such a window, if a caller
    still hands one in, is scored on its transcript alone -- its
    loudness earns nothing.
    """
    signals = fused.get("signals") or []
    if "chat" in signals:
        return 1
    if signals or fused.get("tier") in (2, 3):
        return 2
    if fused.get("tier") == 1:
        return 1
    return 2 if getattr(win, "source", "chat") in ("audio", "transcript") else 1


def allocate_candidate_pool(
        windows: Sequence[SpikeWindow],
        fused_by_id: Dict[str, Dict[str, Any]],
        pool_size: int) -> List[SpikeWindow]:
    """Cap ``windows`` to ``pool_size`` with per-tier reserved slots.

    Input order is the within-tier ranking (fusion order). Transcript
    moments (tier 2) reserve a quarter of the pool when present, chat
    spikes (tier 1) take the rest of the first pass, and unused slots
    fill in tier order. So 20 chat spikes plus transcript moments in
    a pool of 20 yield 15 chat + 5 transcript instead of starving the
    semantic candidates entirely.
    """
    pool_size = int(pool_size)
    windows = list(windows or [])
    if pool_size <= 0:
        return []
    if len(windows) <= pool_size:
        return windows
    by_tier: Dict[int, List[SpikeWindow]] = {1: [], 2: []}
    for win in windows:
        by_tier[_tier_of(win, fused_by_id.get(win.id, {}))].append(win)
    reserve = max(1, pool_size // 4)
    quotas = {
        1: max(0, pool_size - (reserve if by_tier[2] else 0)),
        2: reserve if by_tier[2] else 0,
    }
    selected_ids = set()
    selected: List[SpikeWindow] = []
    for tier in (1, 2):
        for win in by_tier[tier][:quotas[tier]]:
            selected.append(win)
            selected_ids.add(win.id)
    # Fill unused slots in tier-priority order.
    for tier in (1, 2):
        for win in by_tier[tier]:
            if len(selected) >= pool_size:
                break
            if win.id not in selected_ids:
                selected.append(win)
                selected_ids.add(win.id)
    # Present tier-first, preserving within-tier input order.
    order = {win.id: index for index, win in enumerate(windows)}
    selected.sort(key=lambda w: (
        _tier_of(w, fused_by_id.get(w.id, {})), order[w.id]))
    return selected


_UNVERIFIED_REASONS = {
    "not_transcribed": (
        "This moment was outside the windows transcribed for speech, "
        "so the retention bar did not reject it; speech and hook "
        "quality are unverified."),
    "no_transcript": (
        "No transcript was available, so the retention bar did not "
        "reject this clip; speech and hook quality are unverified."),
    "no_speech_in_transcript": (
        "The available captions contain no spoken words (only markers "
        "such as [music]), so the retention bar did not reject this "
        "clip; speech and hook quality are unverified."),
}


def _unverified_data(threshold: float, code: str,
                     note: str) -> Dict[str, Any]:
    return {
        "retention_score": None, "retention_breakdown": None,
        "retention_passed": None,
        "retention_threshold": threshold,
        "retention_reasons": [note], "rejection_reasons": [],
        "hook_text": "", "transcript_excerpt": "",
        "word_count": None, "words_per_second": None,
        "unique_ratio": None, "missing_signals": [],
        "window_refinement": None,
        "retention_unverified": True,
        "retention_unverified_reason": _UNVERIFIED_REASONS[code],
        "retention_unverified_code": code,
        "topic_label": None, "context_reason": None,
    }


def _covered(win: SpikeWindow,
             coverage: Sequence[Tuple[float, float]]) -> bool:
    """True when the candidate window was actually transcribed.

    The peak must lie inside a transcribed span and most of the
    original window must overlap coverage; a candidate merely touching
    a neighbouring span's edge does not count as transcribed.
    """
    start, end = float(win.clip_start), float(win.clip_end)
    length = max(0.001, end - start)
    overlap = 0.0
    peak_covered = False
    for span_start, span_end in coverage:
        overlap += max(0.0, min(end, span_end) - max(start, span_start))
        if span_start - 0.5 <= win.peak_time <= span_end + 0.5:
            peak_covered = True
    return peak_covered and overlap / length >= 0.7


def _overlap_fraction(a: SpikeWindow, b: SpikeWindow) -> float:
    overlap = max(0.0, min(a.clip_end, b.clip_end)
                  - max(a.clip_start, b.clip_start))
    shorter = min(a.clip_end - a.clip_start, b.clip_end - b.clip_start)
    return overlap / shorter if shorter > 0 else 0.0


def evaluate_candidates(windows: List[SpikeWindow],
                        fused_by_id: Dict[str, Dict[str, Any]],
                        cues: Any, source: str,
                        duration: Optional[float],
                        top: int = 5,
                        threshold: float = DEFAULT_THRESHOLD,
                        allow_transcript: bool = True,
                        transcript_coverage: Optional[
                            Iterable[Tuple[float, float]]] = None,
                        volume_available: Optional[bool] = None,
                        pool_size: Optional[int] = None
                        ) -> Tuple[List[SpikeWindow], Dict[str, Dict[str, Any]], list, Optional[str]]:
    """Return (selected_windows, retention_by_id, rejected, quality_note).

    ``transcript_coverage``: spans actually transcribed, when the
    transcript only covers candidate windows; ``None`` means the
    transcript covers the whole VOD (platform captions). Candidates
    outside coverage are retention-unverified, never low-speech vetoed.
    ``pool_size``: cap the incoming candidate pool with per-tier allocation
    (see :func:`allocate_candidate_pool`); pass uncapped fusion output
    with this set, or allocate before calling.
    """
    threshold = float(threshold)
    top = max(0, int(top))
    pool: List[SpikeWindow] = list(windows or [])
    if pool_size is not None:
        pool = allocate_candidate_pool(pool, fused_by_id, pool_size)
    prepared = prepare_cues(cues)
    coverage: Optional[List[Tuple[float, float]]] = None
    if transcript_coverage is not None:
        coverage = [(float(s), float(e)) for s, e in transcript_coverage
                    if float(e) > float(s)]

    if prepared and allow_transcript and prepared.has_speech:
        proposals = propose_transcript_windows(
            prepared, duration=duration,
            max_candidates=max(top * 2, 10))
        for n, prop in enumerate(proposals, start=1):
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
                # Not chat: never present the transcript as sample chat
                # messages (that earned a chat bonus from its own words).
                sample_messages=[],
                source="transcript",
            )
            pool.append(win)
            fused_by_id[win.id] = {
                "signals": [], "tier": 2,
                "priority_label": "Transcript moment",
                "chat_score": 0.0, "volume_score": 0.0,
                "combined_score": 0.0, "audio_peak_time": None,
                "source": "transcript",
            }

    # Whole-transcript unverified fallback: no transcript at all, or a
    # full caption track with no spoken words anywhere ([music]-only
    # platform captions over the whole VOD). Speech cannot be verified,
    # so rank by tier and label honestly instead of vetoing every
    # candidate for low speech. This does NOT apply when coverage spans
    # are given (transcribed silence is evidence and is scored), nor to
    # a short marker-only section in an otherwise short transcript
    # (a genuinely musical moment is scored and vetoed).
    marker_only_track = False
    if prepared and not prepared.has_speech and coverage is None:
        span = (max(prepared.ends) - min(prepared.starts)) if prepared else 0.0
        covered = sum(e - s for s, e in zip(prepared.starts, prepared.ends))
        total = float(duration) if duration else span
        marker_only_track = total >= 600.0 and (
            covered / max(1.0, total) >= 0.4
            or (span >= 0.8 * total and len(prepared) >= 20))
    if coverage is None and (not prepared or marker_only_track):
        if not prepared:
            reason = "no_transcript"
            note = ("Speech and hook quality were not verified because no "
                    "transcript was available for this video, so the "
                    "retention bar did not reject these clips. They are "
                    "ranked by chat signal only; enable platform "
                    "captions or Whisper captions for retention scoring.")
        else:
            reason = "no_speech_in_transcript"
            note = ("Speech and hook quality were not verified because "
                    "the available captions contain no spoken words "
                    "(only markers such as [music]), so the retention "
                    "bar did not reject these clips. They are ranked by "
                    "chat signal only; Whisper captions would "
                    "enable retention scoring.")
        pool_order = {win.id: index for index, win in enumerate(pool)}
        ranked = sorted(
            pool,
            key=lambda w: (_tier_of(w, fused_by_id.get(w.id, {})),
                           pool_order[w.id]))
        selected = []
        rejected = []
        duplicates = 0
        for win in ranked:
            tier = _tier_of(win, fused_by_id.get(win.id, {}))
            kept = next((s for s in selected
                         if _overlap_fraction(win, s) >= 0.5), None)
            if kept is not None:
                duplicates += 1
                rejected.append({
                    "id": win.id, "peak_time": win.peak_time,
                    "clip_start": win.clip_start, "clip_end": win.clip_end,
                    "tier": tier,
                    "priority_label": _PRIORITY_LABELS[tier],
                    "source": ("chat" if tier == 1 else "transcript"),
                    **_unverified_data(threshold, reason, note),
                    "selection_status": "near_duplicate",
                    "rejection_reasons": [
                        f"Near-duplicate of selected clip {kept.id} — "
                        "the same moment, kept once."],
                })
            elif len(selected) < top:
                selected.append(win)
        if duplicates:
            note += (f" {duplicates} near-duplicate moment(s) overlapped "
                     "a selected clip and were kept once.")
        retention_by_id = {
            w.id: _unverified_data(threshold, reason, note)
            for w in selected
        }
        return selected, retention_by_id, rejected, note

    # volume_available: deprecated no-op (loudness is not a signal).
    chat_available = source == "chat"

    scored = []       # (win, tier, data) verified
    unverified = []   # (win, tier, data) not transcribed
    for win in pool:
        fused = fused_by_id.get(win.id, {})
        tier = _tier_of(win, fused)
        if coverage is not None and not _covered(win, coverage):
            unverified.append((win, tier, _unverified_data(
                threshold, "not_transcribed",
                "Speech was not transcribed around this moment, so "
                "retention could not be verified; it was not rejected "
                "for low speech.")))
            continue
        new_start, new_end, refinement = refine_window(
            win.clip_start, win.clip_end, win.peak_time, prepared,
            duration=duration)
        if not (new_start <= win.peak_time <= new_end):
            # Refinement must stay on this moment: a silent candidate
            # must not be teleported onto distant speech (stealing /
            # duplicating another candidate's clip). Score the
            # original window -- transcribed silence is a veto.
            refinement = {**(refinement or {}),
                          "rejected_refinement": (
                              "Refined window no longer contained the "
                              "candidate peak; original window kept.")}
            new_start, new_end = win.clip_start, win.clip_end
        win.clip_start, win.clip_end = round(new_start, 2), round(new_end, 2)
        signals = fused.get("signals") or []
        if "chat" in signals:
            chat_multiplier: Optional[float] = float(
                fused.get("chat_score") or win.multiplier)
        elif chat_available:
            chat_multiplier = 0.0  # chat existed and did not spike here
        else:
            chat_multiplier = None  # no chat replay: signal unavailable
        result = score_candidate(
            start=win.clip_start, end=win.clip_end, peak_time=win.peak_time,
            cues=prepared, tier=tier, chat_multiplier=chat_multiplier,
            # Sample chat only corroborates an actual chat spike.
            sample_messages=(list(getattr(win, "sample_messages", []) or [])
                             if "chat" in signals else []),
            threshold=threshold)
        data = result.to_dict()
        data["window_refinement"] = refinement
        if getattr(result, "retention_unverified", False):
            # [music]-only caption fallback from score_candidate: not a
            # verified pass. Route to the unverified list with no score,
            # ranked by tier, honestly labelled.
            note = (data.get("context_reason")
                    or _UNVERIFIED_REASONS["no_speech_in_transcript"])
            unverified.append((win, tier, {
                **_unverified_data(
                    threshold, "no_speech_in_transcript", note),
                "window_refinement": refinement,
                "context_reason": note,
                "missing_signals": data.get("missing_signals", []),
            }))
            continue
        data["retention_unverified"] = False
        data["retention_unverified_reason"] = None
        data["retention_unverified_code"] = None
        # Topic/context passthrough: canonical keys always present,
        # alias spellings mirrored, originals (and any future additive
        # retention fields in to_dict) preserved unchanged.
        if not data.get("topic_label"):
            data["topic_label"] = next(
                (data[k] for k in ("topic", "topic_name", "context_label",
                                   "context_topic")
                 if isinstance(data.get(k), str) and data[k].strip()), None)
        if not data.get("context_reason"):
            data["context_reason"] = next(
                (data[k] for k in ("context_summary", "topic_context",
                                   "context_explanation", "topic_reason",
                                   "context")
                 if isinstance(data.get(k), str) and data[k].strip()), None)
        scored.append((win, tier, data))

    passed = [item for item in scored if item[2]["retention_passed"]]
    # Retention first; tier (already a bonus inside the score) breaks ties.
    passed.sort(key=lambda item: (-(item[2]["retention_score"] or 0),
                                  item[1], item[0].peak_time))
    # Near-duplicate dedup: two passing windows that mostly overlap are
    # the same moment; keep the higher-ranked one only.
    selected_items = []
    duplicate_items = []  # (win, tier, data, kept_win)
    for item in passed:
        kept = next((s for s in selected_items
                     if _overlap_fraction(item[0], s[0]) >= 0.5), None)
        if kept is not None:
            duplicate_items.append((item[0], item[1], item[2], kept[0]))
        elif len(selected_items) < top:
            selected_items.append(item)
    overflow = [item for item in passed
                if item not in selected_items
                and all(item[0] is not dup[0] for dup in duplicate_items)]

    # Unverified candidates fill only slots verified clips left, in
    # tier order; they are never vetoed, but they never outrank a
    # verified passing clip either.
    pool_order = {win.id: index for index, win in enumerate(pool)}
    unverified.sort(key=lambda item: (item[1], pool_order[item[0].id]))
    unverified_selected = []
    unverified_overflow = []
    for item in unverified:
        if len(selected_items) + len(unverified_selected) < top and not any(
                _overlap_fraction(item[0], s[0]) >= 0.5
                for s in selected_items + unverified_selected):
            unverified_selected.append(item)
        else:
            unverified_overflow.append(item)

    selected = [win for win, _tier, _data in
                selected_items + unverified_selected]
    retention_by_id = {win.id: data for win, _tier, data in
                       selected_items + unverified_selected}

    rejected = []

    def _rejected_entry(win, tier, data, reasons, status="below_bar"):
        fused = fused_by_id.get(win.id, {})
        return {
            "selection_status": status,
            "id": win.id, "peak_time": win.peak_time,
            "clip_start": win.clip_start, "clip_end": win.clip_end,
            "tier": tier,
            "priority_label": _PRIORITY_LABELS[tier],
            "source": ("chat" if tier == 1 else "transcript"),
            # All retention fields incl. topic/context + future
            # additive fields, unchanged -- no whitelist to update.
            **data,
            "rejection_reasons": reasons,
        }

    failed_items = [item for item in scored
                    if not item[2]["retention_passed"]]
    for win, tier, data in sorted(
            failed_items,
            key=lambda item: -(item[2]["retention_score"] or 0))[:10]:
        rejected.append(_rejected_entry(
            win, tier, data, list(data.get("rejection_reasons") or [])))
    for win, tier, data, kept in duplicate_items:
        rejected.append(_rejected_entry(win, tier, data, [
            f"Near-duplicate of selected clip {kept.id} — passed the "
            "retention bar but overlaps it; the same moment, kept once."],
            status="near_duplicate"))
    for win, tier, data in overflow:
        rejected.append(_rejected_entry(win, tier, data, [
            f"Passed the retention bar but ranked below the top {top} clips."],
            status="passed_overflow"))
    for win, tier, data in unverified_overflow:
        rejected.append(_rejected_entry(win, tier, data, [
            "Retention not verified (speech around this moment was not "
            "transcribed); ranked below the selected clips, not "
            "rejected for low speech."], status="unverified"))

    note_parts = []
    if failed_items:
        note_parts.append(
            f"{len(failed_items)} candidate moment(s) were rejected by "
            f"the retention bar (score below {threshold:g}/100 or not "
            "enough real speech/hook)")
    if duplicate_items:
        note_parts.append(
            f"{len(duplicate_items)} near-duplicate passing moment(s) "
            "overlapped a selected clip and were kept once")
    if overflow:
        note_parts.append(
            f"{len(overflow)} passed the bar but ranked below the top {top}")
    if unverified_selected:
        note_parts.append(
            f"{len(unverified_selected)} selected clip(s) are "
            "retention-unverified because speech around them could not "
            "be verified from captions")
    if unverified_overflow:
        note_parts.append(
            f"{len(unverified_overflow)} candidate(s) could not be "
            "retention-verified because speech around them could not "
            "be verified from captions")
    if selected_items or unverified_selected:
        note = ("; ".join(note_parts) + ". See rejected moments for why."
                if note_parts else None)
    else:
        note = (
            "No moment in this stream passed the retention bar "
            f"(score {threshold:g}/100 with real speech and a hook), so no "
            "clips were cut rather than outputting weak ones. This usually "
            "means the chat-spiky moments were music, shouting with no "
            "setup or payoff, or production talk. Try a VOD with chat "
            "replay and more talking/story moments, or lower the retention "
            "threshold in settings if you want the best available anyway.")
        if note_parts:
            note += " (" + "; ".join(note_parts) + ".)"
    return selected, retention_by_id, rejected, note
