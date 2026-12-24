"""Chat-spike ranking for clip candidates.

Product rule (Tanishq, 2026-12-24): volume spikes are NOT used.
Loudness neither creates a candidate, nor boosts one, nor breaks a
tie. There is a single chat tier:

* Tier 1 -- "Chat spike": ranked by ``combined_score == chat_score``
  (the chat window multiplier), then earlier peak first.

Transcript/semantic moments (proposed in ``src.selection`` when a
transcript exists, e.g. a stream with no chat replay) are tier 2
"Transcript moment" there; they are not produced here.

``audio_windows`` and the volume parameters below are accepted only
for API compatibility with older callers and are ignored entirely:
passing loud audio windows changes nothing. ``volume_score`` is
always ``0.0`` and ``audio_peak_time`` always ``None`` so queue/UI
consumers see one consistent shape. ``max_clips`` caps the pool to
the best-ranked chat spikes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

if TYPE_CHECKING:  # typing only; fusion duck-types windows at runtime
    from .detect_spikes import SpikeWindow

_PRIORITY_LABELS = {1: "Chat spike", 2: "Transcript moment"}


def normalized_volume_strength(multiplier: float) -> float:
    """Deprecated: kept for API compatibility, unused in ranking.

    Historically mapped an audio multiplier to 0..1 strength. Volume
    no longer feeds any score (2026-12-24); do not wire this back in.
    """
    if multiplier <= 1.0:
        return 0.0
    return min(1.0, math.log10(multiplier))


def _window_source(window: Any) -> str:
    source = getattr(window, "source", None)
    if isinstance(source, str) and source:
        return source.strip().lower()
    window_id = str(getattr(window, "id", ""))
    return "transcript" if window_id.startswith("transcript-") else "chat"


def _window_dict(window: Any) -> Dict[str, Any]:
    to_dict = getattr(window, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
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
    """One ranked chat-spike candidate.

    ``signals`` is always ``["chat"]``; ``tier`` is always 1 and
    ``priority_label`` always "Chat spike". ``volume_score`` /
    ``audio_peak_time`` are retained fields, always 0.0 / None.
    """

    window: "SpikeWindow"
    signals: List[str] = field(default_factory=lambda: ["chat"])
    chat_score: float = 0.0
    volume_score: float = 0.0
    combined_score: float = 0.0
    audio_peak_time: Optional[float] = None

    def __post_init__(self) -> None:
        # Volume can never sneak back in through construction.
        self.signals = ["chat"]
        self.volume_score = 0.0
        self.audio_peak_time = None
        self.combined_score = float(self.chat_score)

    @property
    def tier(self) -> int:
        return 1

    @property
    def priority_label(self) -> str:
        return _PRIORITY_LABELS[1]

    @property
    def source(self) -> str:
        return "chat"

    def to_dict(self) -> Dict[str, Any]:
        data = _window_dict(self.window)
        data.update(
            {
                "signals": ["chat"],
                "tier": 1,
                "priority_label": self.priority_label,
                "chat_score": round(float(self.chat_score), 4),
                "volume_score": 0.0,
                "combined_score": round(float(self.chat_score), 4),
                "audio_peak_time": None,
                "source": "chat",
            }
        )
        return data


def fuse_spikes(
    chat_windows: Sequence["SpikeWindow"],
    audio_windows: Optional[Sequence["SpikeWindow"]] = None,
    *,
    tolerance_seconds: float = 12.0,
    volume_weight: float = 0.5,
    min_volume_multiplier: float = 1.5,
    require_correspondence: bool = False,
    max_clips: Optional[int] = None,
    fair_pool: bool = True,
) -> List[FusedClip]:
    """Rank chat spikes by chat score alone.

    ``audio_windows``, ``tolerance_seconds``, ``volume_weight``,
    ``min_volume_multiplier``, ``require_correspondence`` and
    ``fair_pool`` are deprecated no-ops kept so older callers do not
    break; loudness has no effect on the result (2026-12-24).
    """
    if max_clips is not None and max_clips < 0:
        raise ValueError("max_clips must be >= 0 or None")
    clips = [
        FusedClip(window=chat, chat_score=float(chat.multiplier))
        for chat in (chat_windows or [])
    ]
    ranked = sorted(
        clips,
        key=lambda c: (
            -c.combined_score,
            float(c.window.peak_time),
            str(getattr(c.window, "id", "")),
        ),
    )
    if max_clips is not None:
        ranked = ranked[:max_clips]
    return ranked
