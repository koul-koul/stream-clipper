"""Chat + volume signal fusion for clip ranking.

Product rule (Tanishq): "priority should be as volume spike and chat
spike, then only chat spike, then only volume spike." Explicit tiers:

* Tier 1 -- chat + volume: a chat spike with a corresponding volume
  spike (shouting/screaming at the same moment). Highest priority.
* Tier 2 -- chat only: a chat spike with no corresponding volume spike.
* Tier 3 -- volume only: a volume spike with no corresponding chat
  spike. INCLUDED even when chat exists, but always ranked after
  tiers 1-2, filling whatever slots remain (see ``max_clips``). When
  there is no chat at all (chat replay unavailable), every audio clip
  is tier 3 -- the old audio fallback, now just the bottom tier.

``require_correspondence=True`` is the strict mode (UI toggle along the
lines of "require both signals" / "volume must match chat"): tier-3
volume-only clips are excluded entirely, so a volume spike may only
boost a chat clip, never stand alone. Default is ``False`` so the
three tiers work exactly as Tanishq described.

Scoring (within a tier)
-----------------------
``chat_score``   = chat window ``multiplier`` (peak rate / baseline rate).
``volume_score`` = matched/own audio window ``multiplier``
                   (``10 ** (delta_dB_above_median / 20)``, see
                   ``fetch_stream.detect_audio_energy_spikes``), else 0.0.
``combined_score``:

* tier 1 chat+volume: ``chat_score * (1 + volume_weight * strength)``
* tier 2 chat only:   ``chat_score``
* tier 3 volume only: ``volume_score``

where ``strength = normalized_volume_strength(volume_score)``
``= clamp(log10(multiplier), 0, 1)``. Because the audio multiplier is
``10 ** (delta_dB / 20)``, strength is simply ``delta_dB / 20`` capped at
1: +6 dB above median (multiplier 2.0) -> 0.30, +10 dB (3.16) -> 0.50,
+20 dB or more (10+) -> 1.00. With the default ``volume_weight=0.5`` a
corresponding shout boosts a tier-1 clip by up to +50% (typically
~+15-25%) for ordering within tier 1.

Tier always beats raw score across tiers: a small chat+volume moment
outranks a huge chat-only spike, which outranks the loudest
volume-only moment. Sort key is ``(tier asc, combined_score desc,
peak_time asc)`` (id last, for determinism).

Correspondence & assignment
---------------------------
An audio window corresponds to a chat window when its ``peak_time`` is
within ``tolerance_seconds`` of the chat ``peak_time`` OR its peak lies
inside the chat clip window ``[clip_start, clip_end]`` (the OR covers
wide clip padding / slow chat reaction). Each audio window is assigned
to at most one chat clip -- the corresponding chat peak nearest to it --
so one shout cannot boost two clips. If several audio windows land on
the same chat clip, the strongest one sets ``volume_score`` /
``audio_peak_time`` (no stacking, and the extras do NOT reappear as
tier-3 duplicates of the same moment). Only audio windows with no
corresponding chat window at all become tier 3.

``min_volume_multiplier`` is a sensitivity gate applied before matching:
audio windows weaker than it are ignored entirely (no boost, no tier 3).
Default 1.5 ~= +3.5 dB above the stream median. Pass
``min_volume_multiplier=0`` (or 1.0) to accept every audio window.

``max_clips`` caps the returned candidate pool. The cap is allocated
fairly across the tiers present (roughly 40% tier 1 / 35% tier 2 / 25%
tier 3, renormalised over present tiers, each present tier guaranteed a
slot when the cap allows) instead of filling tier 1, then 2, then 3 --
otherwise 20 chat spikes fill a 20-candidate pool and volume-only
moments are never even retention-scored. Within its allocation each
tier keeps its best-ranked clips, and the returned pool is still in
tier order. ``fair_pool=False`` restores strict tier filling. ``None``
(default) returns everything.

Ids are NOT renumbered: a fused clip keeps its underlying window id
(``clip-...`` for tiers 1-2, ``audio-...`` for tier 3), so ids stay
traceable to the detector that produced them.

Timeline chart data (not produced here)
--------------------------------------
For a UI timeline showing both signals, the frontend needs two aligned
per-bucket series: chat ``{t, messages_per_sec}`` and audio
``{t, rms_db}`` (bucket centre time + max/mean RMS dB in that bucket,
same ``bucket_seconds`` for both). ``detect_audio_energy_spikes``
currently computes exactly those audio buckets internally and discards
them, returning only peak windows. Recommended backend addition (not
done here): a ``detect_audio_energy_spikes_with_series(...)`` variant,
or an ``audio_rms_series(video_path, bucket_seconds) -> list[dict]``
helper returning ``[{"t": ..., "rms_db": ...}, ...]``, so the chart can
draw the volume line and mark which peaks fused with chat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

if TYPE_CHECKING:  # typing only; fusion duck-types windows at runtime
    from .detect_spikes import SpikeWindow

_PRIORITY_LABELS = {1: "Chat + volume", 2: "Chat only", 3: "Volume only"}


def normalized_volume_strength(multiplier: float) -> float:
    """Map an audio multiplier to 0..1 strength (delta_dB / 20, capped).

    multiplier <= 1 (at/below median loudness) -> 0.0; 2.0 (+6 dB) ->
    ~0.30; 3.16 (+10 dB) -> 0.50; >= 10 (+20 dB) -> 1.00.
    """
    if multiplier <= 1.0:
        return 0.0
    return min(1.0, math.log10(multiplier))


def _window_source(window: Any) -> str:
    """Defensive source lookup: a parallel backend change may or may not
    have landed ``SpikeWindow.source``; fall back to the id prefix
    (``audio-*`` windows come from the audio detector)."""
    source = getattr(window, "source", None)
    if isinstance(source, str) and source:
        source = source.strip().lower()
        if source in ("audio", "volume"):
            return "audio"
        if source == "chat":
            return "chat"
    window_id = str(getattr(window, "id", ""))
    return "audio" if window_id.startswith("audio-") else "chat"


def _window_dict(window: Any) -> Dict[str, Any]:
    to_dict = getattr(window, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    # Duck-typed window without to_dict(): copy the known fields.
    data: Dict[str, Any] = {}
    for name in (
        "id", "peak_time", "clip_start", "clip_end", "peak_rate_per_sec",
        "baseline_rate_per_sec", "multiplier", "message_count",
        "sample_messages",
    ):
        if hasattr(window, name):
            data[name] = getattr(window, name)
    data.setdefault("source", _window_source(window))
    return data


@dataclass
class FusedClip:
    """One ranked clip candidate with its evidence signals.

    ``window`` is the chat SpikeWindow for tiers 1-2, or the audio
    SpikeWindow for tier 3. ``signals`` is a subset of
    ``["chat", "volume"]``; ``tier`` / ``priority_label`` derive from it
    so they can never disagree with the signals.
    """

    window: "SpikeWindow"
    signals: List[str] = field(default_factory=lambda: ["chat"])
    chat_score: float = 0.0
    volume_score: float = 0.0
    combined_score: float = 0.0
    audio_peak_time: Optional[float] = None

    @property
    def tier(self) -> int:
        """1 = chat+volume, 2 = chat only, 3 = volume only."""
        if "chat" in self.signals and "volume" in self.signals:
            return 1
        if "chat" in self.signals:
            return 2
        return 3

    @property
    def priority_label(self) -> str:
        """Human label for the tier, ready for queue/UI display."""
        return _PRIORITY_LABELS[self.tier]

    @property
    def source(self) -> str:
        """Queue/UI label: 'chat+volume', 'chat', or 'audio' (tier 3)."""
        if self.tier == 1:
            return "chat+volume"
        if self.tier == 2:
            return "chat"
        return "audio"

    def to_dict(self) -> Dict[str, Any]:
        """Window fields merged with fusion metadata.

        ``source`` is overwritten with the fused label so a chat+volume
        clip is never presented as chat-only (and volume-only audio is
        never presented as chat). Original window id is kept.
        """
        data = _window_dict(self.window)
        data.update(
            {
                "signals": list(self.signals),
                "tier": self.tier,
                "priority_label": self.priority_label,
                "chat_score": round(float(self.chat_score), 4),
                "volume_score": round(float(self.volume_score), 4),
                "combined_score": round(float(self.combined_score), 4),
                "audio_peak_time": (
                    None
                    if self.audio_peak_time is None
                    else round(float(self.audio_peak_time), 2)
                ),
                "source": self.source,
            }
        )
        return data


def _corresponds(chat: Any, audio: Any, tolerance_seconds: float) -> bool:
    audio_peak = float(audio.peak_time)
    if abs(audio_peak - float(chat.peak_time)) <= tolerance_seconds:
        return True
    return float(chat.clip_start) <= audio_peak <= float(chat.clip_end)


def _volume_only_clip(audio: Any) -> FusedClip:
    return FusedClip(
        window=audio,
        signals=["volume"],
        chat_score=0.0,
        volume_score=float(audio.multiplier),
        combined_score=float(audio.multiplier),
        audio_peak_time=float(audio.peak_time),
    )


def fuse_spikes(
    chat_windows: Sequence["SpikeWindow"],
    audio_windows: Sequence["SpikeWindow"],
    *,
    tolerance_seconds: float = 12.0,
    volume_weight: float = 0.5,
    min_volume_multiplier: float = 1.5,
    require_correspondence: bool = False,
    max_clips: Optional[int] = None,
    fair_pool: bool = True,
) -> List[FusedClip]:
    """Fuse chat and volume spike windows into tier-ranked clips.

    Tier 1 chat+volume, then tier 2 chat-only, then tier 3 volume-only
    (see module docstring). ``require_correspondence=True`` excludes
    tier 3 entirely (strict mode). ``max_clips`` caps the candidate
    pool with a fair per-tier allocation (see module docstring) so a
    flood of chat spikes cannot starve tier 3 out of the pool before
    retention scoring ever sees it.
    """
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be >= 0")
    if volume_weight < 0:
        raise ValueError("volume_weight must be >= 0")
    if min_volume_multiplier < 0:
        raise ValueError("min_volume_multiplier must be >= 0")
    if max_clips is not None and max_clips < 0:
        raise ValueError("max_clips must be >= 0 or None")

    chat_windows = list(chat_windows or [])
    # Sensitivity gate first: weak volume never matches, never tier 3.
    strong_audio = [
        w for w in (audio_windows or [])
        if float(getattr(w, "multiplier", 0.0)) >= min_volume_multiplier
    ]

    # Assign each audio window to its nearest corresponding chat peak
    # (one shout boosts at most one clip); keep the strongest per chat.
    # Audio with no corresponding chat window is tier 3 (unless strict).
    best_audio_for_chat: Dict[int, Any] = {}
    unmatched_audio: List[Any] = []
    for audio in strong_audio:
        candidates = [
            (abs(float(audio.peak_time) - float(chat.peak_time)), idx)
            for idx, chat in enumerate(chat_windows)
            if _corresponds(chat, audio, tolerance_seconds)
        ]
        if not candidates:
            unmatched_audio.append(audio)
            continue
        # Nearest peak; tie -> earlier chat peak, then list order.
        _, chat_idx = min(
            candidates,
            key=lambda c: (c[0], float(chat_windows[c[1]].peak_time), c[1]),
        )
        current = best_audio_for_chat.get(chat_idx)
        if current is None or float(audio.multiplier) > float(current.multiplier):
            best_audio_for_chat[chat_idx] = audio

    clips: List[FusedClip] = []
    for idx, chat in enumerate(chat_windows):
        chat_score = float(chat.multiplier)
        audio = best_audio_for_chat.get(idx)
        if audio is None:
            clips.append(
                FusedClip(
                    window=chat,
                    signals=["chat"],
                    chat_score=chat_score,
                    volume_score=0.0,
                    combined_score=chat_score,
                    audio_peak_time=None,
                )
            )
        else:
            volume_score = float(audio.multiplier)
            combined = chat_score * (
                1.0 + volume_weight * normalized_volume_strength(volume_score)
            )
            clips.append(
                FusedClip(
                    window=chat,
                    signals=["chat", "volume"],
                    chat_score=chat_score,
                    volume_score=volume_score,
                    combined_score=combined,
                    audio_peak_time=float(audio.peak_time),
                )
            )

    if not require_correspondence:
        clips.extend(_volume_only_clip(w) for w in unmatched_audio)

    ranked = _rank(clips)
    if max_clips is not None and len(ranked) > max_clips:
        ranked = _fair_cap(ranked, max_clips) if fair_pool else ranked[:max_clips]
    return ranked


# Candidate-pool shares per tier when max_clips caps the pool. Tier 3's
# quarter is the guarantee that volume-only moments reach retention
# scoring even on chat-heavy VODs; final clip selection is retention's
# job, not the pool cap's.
_POOL_SHARES = {1: 0.40, 2: 0.35, 3: 0.25}


def _fair_cap(ranked: List[FusedClip], max_clips: int) -> List[FusedClip]:
    """Cap a tier-ranked pool, guaranteeing each present tier a share.

    Shares are renormalised over the tiers actually present (chat-only +
    volume-only pool of 20 -> 12/8), unused share from a tier with fewer
    clips than its allocation flows to the other tiers in tier order,
    and every present tier gets at least one slot when
    ``max_clips >= number of present tiers``. Result stays tier-ranked.
    """
    if max_clips <= 0:
        return []
    by_tier: Dict[int, List[FusedClip]] = {}
    for clip in ranked:
        by_tier.setdefault(clip.tier, []).append(clip)
    tiers = sorted(by_tier)
    if len(tiers) == 1:
        return ranked[:max_clips]
    total_share = sum(_POOL_SHARES[t] for t in tiers)
    # Largest-remainder allocation of the cap across present tiers.
    raw = {t: max_clips * _POOL_SHARES[t] / total_share for t in tiers}
    alloc = {t: int(raw[t]) for t in tiers}
    for t in sorted(tiers, key=lambda t: (-(raw[t] - alloc[t]), t)):
        if sum(alloc.values()) >= max_clips:
            break
        alloc[t] += 1
    if max_clips >= len(tiers):
        # Guarantee >=1 per present tier, taken from the largest holder.
        for t in tiers:
            if alloc[t] == 0:
                donor = max(tiers, key=lambda d: (alloc[d], -d))
                if alloc[donor] > 1:
                    alloc[donor] -= 1
                    alloc[t] = 1
    # A tier cannot use more slots than it has clips; redistribute the
    # surplus to tiers that still have unselected clips, tier order first.
    selected: List[FusedClip] = []
    taken = {t: min(alloc[t], len(by_tier[t])) for t in tiers}
    surplus = max_clips - sum(taken.values())
    for t in tiers:
        if surplus <= 0:
            break
        extra = min(surplus, len(by_tier[t]) - taken[t])
        taken[t] += extra
        surplus -= extra
    for t in tiers:
        selected.extend(by_tier[t][:taken[t]])
    return _rank(selected)


def _rank(clips: List[FusedClip]) -> List[FusedClip]:
    """Tier asc, then combined score desc, then earlier peak_time."""
    return sorted(
        clips,
        key=lambda c: (
            c.tier,
            -c.combined_score,
            float(c.window.peak_time),
            str(getattr(c.window, "id", "")),
        ),
    )
