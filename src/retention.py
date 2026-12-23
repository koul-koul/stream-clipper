"""Retention scoring for clip candidates: will a cold viewer stay?

Why this exists
---------------
The first live test cut five tier-3 (volume-only) clips from a ~2h stream
with no chat replay. They were loud, contextless shouting and production
talk ("full cam", "full screen") -- nothing a cold Instagram viewer would
stay for. Loudness found *peaks*; nothing checked whether a peak contained
a moment. This module is that check. It scores a candidate window on what
is actually said in it, and it can veto a window no matter how loud it was
or which fusion tier it came from.

Scoring (each component 0-100, total 0-100)
-------------------------------------------
Weights: semantic 30, speech 20, story 20, chat 20, volume 10. Chat and
volume are *signals only*: together they are 30% of the score, so they can
lift a real moment but never manufacture one. When a signal is unavailable
(``chat_multiplier``/``volume_multiplier`` is ``None``, e.g. no chat
replay) it is imputed at a neutral-low 30 instead of scoring 0 or being
renormalised away: renormalising gave candidates with *both* signals
missing (transcript proposals) a free ride over spike candidates that had
one real, possibly weak, signal. Imputation is even-handed -- every
candidate in a job with no chat replay gets the same chat prior -- and a
real spike (50+) still beats it. Tier adds only a small bonus (tier 1 +4,
tier 2 +2, tier 3 +0); quality vetoes beat tier, always. A passing window
is also guaranteed to be at least ``min_seconds`` long (15s by default)
with a non-empty hook quote taken from inside the window.

Hard vetoes (``passed`` is False and the total is capped below threshold,
regardless of volume/chat/tier):

* Low speech: fewer than 12 spoken words, or under 0.4 words/second,
  after deduping rolling auto-captions and excluding bracketed non-speech
  markers (``[music]``, ``[screaming]``, ...). A loud music peak is not a
  clip.
* Bracketed non-speech markers dominating the window.
* Production/meta talk dominating ("full cam", "fix the camera",
  "clip it" begging, chat-spam instructions, ...). This is the rule that
  sinks the old production-talk clip.
* Semantic score under 22: clear speech about nothing interesting still
  does not pass on loudness alone.

``DEFAULT_THRESHOLD`` is 45.0. A window with a real hook, clear speech and
a complete little story clears it comfortably even with no chat signal; a
bland or repetitive window does not.

Topic context
-------------
Clips must start where the topic/setup begins and end when the topic or
sentence completes -- not mid-sentence, and not trailing into off-topic
drift after the payoff. Cues are segmented into sentence/topic units
(terminal punctuation when present; otherwise discourse markers such as
"anyway"/"okay so"/"listen", long pauses, production-talk shifts and
content-word shift), and units are grouped into topic segments. Scoring
measures context completeness/coherence (setup included, payoff included,
mid-sentence start/end, drift inside the window), folds it into the
story component and applies an explicit context penalty; candidate dicts
carry ``topic_label``, ``context_reason`` and ``context_score``.

Hook-first window refinement
----------------------------
:func:`refine_window` chooses the unit-aligned window around the peak
with the best topic context: start at the setup/topic boundary so the
viewer gets the setup, end at the payoff/topic completion, trimming
trailing off-topic drift even when the spike signal stays high there.
Length is clamped to 15-45s where the speech allows it, and
leading/trailing silence (cue gaps over ~1.2s at the edges) is trimmed
rather than padded.

:func:`propose_transcript_windows` is the transcript-first counterpart to
loudness detection: it anchors candidate windows on semantically
interesting cues (hooks, questions, money/numbers, laughter, conflict,
...) so quiet-but-interesting moments can be found at all, refines each
window, and dedupes overlaps.

Everything is standard-library only and duck-typed: cues just need
``start``/``end``/``text`` attributes (see ``src.captions.Cue``), in
source-VOD time.
"""

from __future__ import annotations

import bisect
import copy
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "DEFAULT_THRESHOLD",
    "PreparedCues",
    "RetentionScore",
    "dedupe_cues",
    "prepare_cues",
    "propose_transcript_windows",
    "refine_window",
    "score_candidate",
]

DEFAULT_THRESHOLD = 45.0

# Component weights (percent). Chat/volume are signals only: 30% combined.
_WEIGHTS = {"semantic": 30.0, "speech": 20.0, "story": 20.0,
            "chat": 20.0, "volume": 10.0}
_TIER_BONUS = {1: 4.0, 2: 2.0, 3: 0.0}

_MIN_WORDS = 12
_MIN_WORDS_PER_SECOND = 0.4
_MIN_SEMANTIC = 22.0
_SILENCE_GAP = 1.2
# Neutral-low prior for an unavailable chat/volume signal (see docstring).
_MISSING_SIGNAL_SCORE = 30.0
_DEFAULT_MIN_SECONDS = 15.0

# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------

_HOOK_PHRASES = (
    "wait wait", "hold on", "no way", "oh my god", "oh my gosh", "watch this",
    "listen to this", "what happened", "guess what", "you won't believe",
    "you wont believe", "i can't believe", "i cant believe", "are you serious",
    "what the hell", "what the heck", "oh no", "look at this", "check this out",
    "wait for it", "here we go", "oh my", "bro what", "dude what", "no no no",
    "stop stop", "wait", "listen", "look", "watch", "seriously", "actually",
    "imagine", "remember when", "story time", "one time", "last night",
    "yesterday", "first time", "never again", "turns out", "suddenly",
)

_SURPRISE_CONFLICT = frozenset("""
crazy insane wild shocked shocking unbelievable ridiculous hilarious scary
dangerous secret exposed banned kicked fired stole stolen lied lying cheat
cheated fight fighting argument angry furious worst best epic legendary
impossible finally won win winner lost lose losing broke broken crashed
died dead killed police hospital prank dare bet challenge surprise
surprised unexpected mistake failed fail confession truth admitted regret
embarrassing awkward nervous afraid scared terrified amazing incredible
insane mental unreal savage brutal clutch comeback revenge betrayed
""".split())

_MONEY_WORDS = frozenset("""
money dollar dollars cash thousand million billion percent paid pay price
cost expensive cheap free giveaway prize won jackpot budget salary rent
""".split())

_LAUGHTER_WORDS = frozenset({"haha", "hahaha", "lol", "lmao", "rofl", "hehe"})

_SETUP_MARKERS = (
    "yesterday", "last night", "one time", "remember", "imagine", "listen",
    "guess what", "story", "when i", "when we", "earlier", "first", "so i",
    "so we", "today", "this morning", "back then", "at first",
)
_PAYOFF_MARKERS = (
    "finally", "turns out", "ended up", "that's why", "thats why", "suddenly",
    "and then", "so he", "so she", "so they", "so i", "gave", "won", "lost",
    "laughed", "screamed", "said no", "said yes", "never again", "in the end",
    "after that", "because of that", "that's when", "thats when",
)

# Production/meta talk: the streamer talking to the crew/chat about the
# stream itself. A cold viewer has no reason to stay for any of this.
_PRODUCTION_PHRASES = (
    "full cam", "full screen", "fullscreen", "production", "fix the camera",
    "check the camera", "switch camera", "switch the camera", "change camera",
    "camera angle", "put it on screen", "show the screen", "screen share",
    "share screen", "share your screen", "fix the audio", "audio levels",
    "mic check", "check the mic", "is my mic", "can you hear me",
    "can hear me", "stream delay", "obs", "overlay", "change scene",
    "switch scene", "technical difficulties", "restart the stream",
    "restart stream", "stream crashed", "internet cut", "lagging",
    "buffering", "be right back", "brb", "bathroom break", "clip it",
    "clip that", "clip this", "someone clip", "mods clip", "spam chat",
    "chat spam", "spam the chat", "type in chat", "type in the chat",
    "drop a like", "like and subscribe", "subscribe", "follow me",
    "link in bio", "link in the description", "gift subs", "donate",
    "raid the", "host the", "turn the camera", "move the camera",
    "zoom in", "zoom out", "production team", "camera man", "cameraman",
)

_FILLER_WORDS = frozenset({
    "um", "uh", "uhh", "umm", "er", "ah", "hmm", "like", "basically",
    "literally", "actually", "yeah", "yep", "okay", "right", "well", "so",
})
_FILLER_PHRASES = ("you know", "i mean", "kind of", "sort of")

# Bracketed markers: laughter/applause are audience reaction (a plus);
# music/screaming/etc. are non-speech noise (a minus when they dominate).
_POSITIVE_MARKERS = ("laugh", "applause", "cheer", "clapping", "gasp")
_NEGATIVE_MARKERS = (
    "music", "scream", "shout", "noise", "silence", "inaudible",
    "background", "crowd", "singing", "instrumental", "applause",
)

# Discourse markers that commonly open a new sentence/topic unit.
# Strong markers ("anyway", "okay so", ...) usually signal a topic
# change; weak ones ("so", "but", "wait", ...) only count combined with
# a pause or a content-word shift.
_STRONG_DISCOURSE = (
    "anyway", "alright", "all right", "okay so", "so anyway",
    "now listen", "listen up", "but wait", "wait wait", "moving on",
    "new topic", "story time", "back to the", "speaking of",
)
_WEAK_DISCOURSE = (
    "okay", "now", "listen", "wait", "so", "but", "well", "right",
    "actually", "look",
)
_CONTINUATION_STARTS = frozenset({
    "and", "but", "so", "because", "then", "he", "she", "it", "they",
    "that", "this", "which", "who", "him", "her", "them", "there",
})
_DANGLING_ENDS = frozenset({
    "and", "but", "so", "because", "the", "a", "an", "to", "of", "then",
    "if", "when", "with", "for", "in", "on",
})
_STOPWORDS = frozenset("""
the a an and or but so if then than that this these those i you he she it
we they me him her us them my your his its our their mine yours am is are
was were be been being have has had do does did will would can could
should may might must shall not no yes yeah okay right well like just
really very much many more most other some any all each into over under
again once here there when where why how what which who whom with from
for about between through during before after above below out off up down
in on at by of to as
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_NUMBER_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
_SENTENCE_SPLIT_RE = re.compile(r"[^.!?]+[.!?]+[\"')\]]*|[^.!?]+$")
_TERMINAL_RE = re.compile(r"[.!?][\"')\]]*\s*$")


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _spoken_text(text: str) -> str:
    """Text with bracketed/parenthesised non-speech markers removed."""
    return re.sub(r"\s+", " ", _BRACKET_RE.sub(" ", text or "")).strip()


def _markers(text: str) -> List[str]:
    return [m.strip("[]() ").lower() for m in _BRACKET_RE.findall(text or "")]


def _cue_start(cue: Any) -> float:
    return float(getattr(cue, "start", 0.0))


def _cue_end(cue: Any) -> float:
    return max(_cue_start(cue), float(getattr(cue, "end", _cue_start(cue))))


def _cue_text(cue: Any) -> str:
    return str(getattr(cue, "text", "") or "")


# ---------------------------------------------------------------------------
# Dedupe rolling auto-captions
# ---------------------------------------------------------------------------

def _overlap_len(accumulated: List[str], incoming: List[str]) -> int:
    """Longest prefix of ``incoming`` that is a suffix of ``accumulated``."""
    limit = min(len(accumulated), len(incoming))
    for size in range(limit, 0, -1):
        if accumulated[-size:] == incoming[:size]:
            return size
    return 0


def dedupe_cues(cues: Iterable[Any]) -> List[Any]:
    """Collapse exact/near-duplicate overlapping cues (rolling captions).

    YouTube auto-captions roll: each new cue repeats the tail of the last
    one plus a few new words, so naive word counts are inflated 2-3x.
    This walks the cues in the order given and, for any cue that overlaps
    (in time) a recently kept cue, drops the part that merely repeats
    what was already said:

    * exact duplicates and near-duplicates (token Jaccard >= 0.85, or one
      cue's tokens contained in the other's) are dropped entirely;
    * rolling cues keep only their new suffix words, at their own timing,
      so no spoken word is lost and none is counted twice.

    The first occurrence is always preserved verbatim (order and timing);
    later cues that survive with trimmed text are shallow copies, the
    inputs are never mutated. A phrase repeated later in the stream --
    not overlapping in time -- is real repetition and is kept.
    """
    cue_list = list(cues or [])
    kept: List[Any] = []
    kept_tokens: List[List[str]] = []
    # Prefix maximum of kept cue ends: with sorted input, once every kept
    # cue up to some index ends before this cue starts, no earlier cue can
    # overlap it either, so the backwards scan can stop there instead of
    # walking hundreds of cues per input cue on a 2h transcript.
    kept_prefix_max_end: List[float] = []
    sorted_input = all(
        _cue_start(cue_list[i]) <= _cue_start(cue_list[i + 1])
        for i in range(len(cue_list) - 1)
    )

    def _keep(cue: Any, tokens: List[str]) -> None:
        kept.append(cue)
        kept_tokens.append(tokens)
        end = _cue_end(cue)
        kept_prefix_max_end.append(
            end if not kept_prefix_max_end
            else max(kept_prefix_max_end[-1], end))

    for cue in cue_list:
        start, end = _cue_start(cue), _cue_end(cue)
        raw_text = _cue_text(cue)
        spoken = _spoken_text(raw_text)
        tokens = _tokens(spoken)
        if not tokens:
            # Pure marker cue ([music] etc.): keep unless an identical
            # marker cue overlaps it -- markers are evidence, not speech.
            duplicate = any(
                _cue_start(k) < end + 0.3 and start < _cue_end(k) + 0.3
                and _cue_text(k).strip().lower() == raw_text.strip().lower()
                for k in kept[-8:]
            )
            if not duplicate and raw_text.strip():
                _keep(cue, [])
            continue

        # Only cues overlapping in time can be rolling duplicates. With
        # sorted input the prefix-max-end lets us stop as soon as no
        # earlier kept cue can reach this cue's start.
        recent: List[int] = []
        for idx in range(len(kept) - 1, -1, -1):
            if sorted_input and kept_prefix_max_end[idx] < start - 0.3:
                break
            k_start, k_end = _cue_start(kept[idx]), _cue_end(kept[idx])
            if k_start < end + 0.3 and start < k_end + 0.3:
                recent.append(idx)
            if len(kept) - idx > 200 and sorted_input:
                break

        drop = False
        new_tokens = tokens
        # The rolling tail is the concatenation of the chain of kept cues
        # linked by overlapping in time (each may itself have been
        # trimmed to its new words). The chain reaches back past cues
        # that no longer directly overlap this one.
        chain = set(recent)
        if chain:
            lo = max(0, min(chain) - 12)
            changed = True
            while changed and len(chain) < 12:
                changed = False
                for idx in range(lo, len(kept)):
                    if idx in chain:
                        continue
                    if any(_cue_start(kept[idx]) < _cue_end(kept[j]) + 0.3
                           and _cue_start(kept[j]) < _cue_end(kept[idx]) + 0.3
                           for j in chain):
                        chain.add(idx)
                        changed = True
        accumulated: List[str] = []
        for idx in sorted(chain):
            accumulated.extend(kept_tokens[idx])
        rolling_overlap = _overlap_len(accumulated, tokens) if accumulated else 0
        for idx in recent:
            other = kept_tokens[idx]
            if not other:
                continue
            if tokens == other:
                drop = True
                break
            token_set, other_set = set(tokens), set(other)
            union = token_set | other_set
            jaccard = len(token_set & other_set) / len(union) if union else 0.0
            contained = token_set <= other_set or other_set <= token_set
            if jaccard >= 0.85 or (contained and jaccard >= 0.6):
                # Near-duplicate. If this cue rolls forward past what was
                # already kept, keep only the genuinely new suffix words.
                if 0 < rolling_overlap < len(tokens):
                    new_tokens = tokens[rolling_overlap:]
                else:
                    drop = True
                break
        if not drop and new_tokens == tokens and rolling_overlap >= 2:
            # Rolling caption: strip the repeated prefix.
            if rolling_overlap >= len(tokens):
                drop = True
            else:
                new_tokens = tokens[rolling_overlap:]

        if drop or not new_tokens:
            continue
        if new_tokens == tokens:
            _keep(cue, tokens)
        else:
            trimmed = copy.copy(cue)
            # Rebuild text from the surviving spoken words. Original
            # casing/punctuation of the suffix is approximated by slicing
            # the spoken text by word position when possible.
            words = spoken.split()
            if len(words) == len(tokens):
                trimmed.text = " ".join(words[len(tokens) - len(new_tokens):])
            else:
                trimmed.text = " ".join(new_tokens)
            _keep(trimmed, new_tokens)
    return kept


def _overlap_bounds(starts: List[float], ends: List[float],
                    prefix_max_end: List[float],
                    start: float, end: float) -> Tuple[int, int]:
    """Index range that may contain items overlapping [start, end].

    ``starts`` must be sorted. Items before the returned low bound all end
    at/before ``start`` (prefix-max-end), items at/after the high bound
    start at/after ``end``; callers filter the small range in between.
    This replaces full-transcript rescans per candidate/anchor.
    """
    hi = bisect.bisect_left(starts, end)
    lo = bisect.bisect_right(prefix_max_end, start)
    return min(lo, hi), hi


class PreparedCues:
    """A transcript prepared once for many candidate evaluations.

    Cues are sorted and rolling-caption-deduped a single time, with
    start/end indexes for bisect slicing and sentence units computed
    lazily once. Pass the result of :func:`prepare_cues` anywhere a cue
    sequence is accepted (:func:`score_candidate`, :func:`refine_window`,
    :func:`propose_transcript_windows`) when scoring a whole pool against
    a long transcript; plain sequences still work and are prepared on the
    spot.
    """

    __slots__ = ("cues", "starts", "ends", "spoken", "_prefix_max_end",
                 "_sentences", "_sentence_starts", "_sentence_ends",
                 "_sentence_prefix_max_end", "has_speech")

    def __init__(self, cues: Iterable[Any]):
        ordered = sorted(
            (c for c in (cues or []) if _cue_text(c).strip()),
            key=lambda c: (_cue_start(c), _cue_end(c)),
        )
        self.cues = dedupe_cues(ordered)
        self.starts = [_cue_start(c) for c in self.cues]
        self.ends = [_cue_end(c) for c in self.cues]
        self.spoken = [_spoken_text(_cue_text(c)) for c in self.cues]
        self.has_speech = any(self.spoken)
        self._prefix_max_end: List[float] = []
        for end in self.ends:
            self._prefix_max_end.append(
                end if not self._prefix_max_end
                else max(self._prefix_max_end[-1], end))
        self._sentences: Optional[List[Any]] = None
        self._sentence_starts: List[float] = []
        self._sentence_ends: List[float] = []
        self._sentence_prefix_max_end: List[float] = []

    def __len__(self) -> int:
        return len(self.cues)

    def __bool__(self) -> bool:
        return bool(self.cues)

    def overlapping(self, start: float, end: float) -> List[Any]:
        """Deduped cues overlapping [start, end], sorted by start."""
        lo, hi = _overlap_bounds(self.starts, self.ends,
                                 self._prefix_max_end, start, end)
        return [self.cues[i] for i in range(lo, hi)
                if self.ends[i] > start]

    def overlapping_spoken(self, start: float, end: float) -> List[Any]:
        lo, hi = _overlap_bounds(self.starts, self.ends,
                                 self._prefix_max_end, start, end)
        return [self.cues[i] for i in range(lo, hi)
                if self.ends[i] > start and self.spoken[i]]

    @property
    def sentences(self) -> List[Any]:
        if self._sentences is None:
            spoken_cues = [c for c, text in zip(self.cues, self.spoken)
                           if text]
            self._sentences = _sentences(spoken_cues)
            self._sentence_starts = [s.start for s in self._sentences]
            self._sentence_ends = [s.end for s in self._sentences]
            self._sentence_prefix_max_end = []
            for end in self._sentence_ends:
                self._sentence_prefix_max_end.append(
                    end if not self._sentence_prefix_max_end
                    else max(self._sentence_prefix_max_end[-1], end))
        return self._sentences

    def sentences_overlapping(self, start: float, end: float) -> List[Any]:
        sentences = self.sentences
        lo, hi = _overlap_bounds(self._sentence_starts, self._sentence_ends,
                                 self._sentence_prefix_max_end, start, end)
        return [sentences[i] for i in range(lo, hi)
                if self._sentence_ends[i] > start]


def prepare_cues(cues: Any) -> PreparedCues:
    """Prepare ``cues`` once for repeated scoring/refining/proposing."""
    if isinstance(cues, PreparedCues):
        return cues
    return PreparedCues(cues or [])


def _clip_cue_to_window(cue: Any, start: float, end: float) -> Any:
    """Copy of ``cue`` with only the words spoken inside [start, end].

    A cue straddling a clip edge otherwise leaks its full text into the
    transcript, so the hook quote could come from *before* the clip
    starts. Word timings are used when present; otherwise words are
    apportioned by the time overlap. Cue timing is kept original so
    sentence-boundary detection still sees the straddle.
    """
    c_start, c_end = _cue_start(cue), _cue_end(cue)
    if c_start >= start and c_end <= end:
        return cue
    spoken = _spoken_text(_cue_text(cue))
    if not spoken:
        return cue  # marker-only cue: no words to leak
    words = getattr(cue, "words", None) or []
    clipped = copy.copy(cue)
    if words:
        inside = [(s, e, w) for (s, e, w) in words
                  if float(e) > start and float(s) < end]
        clipped.text = " ".join(str(w).strip() for _s, _e, w in inside)
        try:
            clipped.words = inside
        except Exception:
            pass
        return clipped
    tokens = spoken.split()
    span = max(0.001, c_end - c_start)
    lo = int(math.floor(max(0.0, start - c_start) / span * len(tokens)))
    hi = int(math.ceil(max(0.0, end - c_start) / span * len(tokens)))
    lo = max(0, min(len(tokens), lo))
    hi = max(lo, min(len(tokens), hi))
    clipped.text = " ".join(tokens[lo:hi])
    return clipped


def _window_cues(cues: Any, start: float, end: float) -> List[Any]:
    """Deduped cues overlapping [start, end], text clipped to the window."""
    prepared = prepare_cues(cues)
    return [_clip_cue_to_window(c, start, end)
            for c in prepared.overlapping(start, end)]


def _transcript_of(window_cues: Sequence[Any]) -> str:
    """Deduped spoken text of a window, rolling overlap stripped."""
    parts: List[str] = []
    accumulated: List[str] = []
    for cue in window_cues:
        spoken = _spoken_text(_cue_text(cue))
        if not spoken:
            continue
        tokens = _tokens(spoken)
        overlap = _overlap_len(accumulated, tokens) if accumulated else 0
        if overlap >= len(tokens):
            continue
        if overlap:
            words = spoken.split()
            spoken = (" ".join(words[overlap:])
                      if len(words) == len(tokens)
                      else " ".join(tokens[overlap:]))
            tokens = tokens[overlap:]
        if spoken:
            parts.append(spoken)
            accumulated.extend(tokens)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


# ---------------------------------------------------------------------------
# RetentionScore
# ---------------------------------------------------------------------------

@dataclass
class RetentionScore:
    """Retention verdict for one candidate window. All scores 0-100."""

    total: float = 0.0
    chat: float = 0.0
    volume: float = 0.0
    speech: float = 0.0
    semantic: float = 0.0
    story: float = 0.0
    passed: bool = False
    threshold: float = DEFAULT_THRESHOLD
    reasons: List[str] = field(default_factory=list)
    rejection_reasons: List[str] = field(default_factory=list)
    hook_text: str = ""
    transcript_excerpt: str = ""
    word_count: int = 0
    words_per_second: float = 0.0
    unique_ratio: float = 0.0
    # Signals that were unavailable and imputed at the neutral prior
    # (subset of ["chat", "volume"]); empty when both were real.
    missing_signals: List[str] = field(default_factory=list)
    # Topic-context assessment (additive): what the clip is about, why
    # its boundaries do/don't give a cold viewer the full topic, and the
    # 0-100 context completeness/coherence score folded into story.
    topic_label: str = ""
    context_reason: str = ""
    context_score: float = 0.0
    # True only for the [music]-only-caption fallback: the caption track
    # contains no speech at all, so retention could not be verified and
    # the candidate is passed through to be ranked by spike signals,
    # exactly like having no transcript. A verified pass always has
    # retention_unverified False, a hook and the minimum length.
    retention_unverified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe dict for the queue/UI/coordinator."""
        return {
            "retention_score": round(float(self.total), 2),
            "retention_breakdown": {
                "chat": round(float(self.chat), 2),
                "volume": round(float(self.volume), 2),
                "speech": round(float(self.speech), 2),
                "semantic": round(float(self.semantic), 2),
                "story": round(float(self.story), 2),
            },
            "retention_passed": bool(self.passed),
            "retention_threshold": float(self.threshold),
            "retention_reasons": list(self.reasons),
            "rejection_reasons": list(self.rejection_reasons),
            "hook_text": self.hook_text,
            "transcript_excerpt": self.transcript_excerpt,
            "word_count": int(self.word_count),
            "words_per_second": round(float(self.words_per_second), 3),
            "unique_ratio": round(float(self.unique_ratio), 3),
            "missing_signals": list(self.missing_signals),
            "topic_label": self.topic_label,
            "context_reason": self.context_reason,
            "context_score": round(float(self.context_score), 2),
            "retention_unverified": bool(self.retention_unverified),
        }


# ---------------------------------------------------------------------------
# Component scoring helpers
# ---------------------------------------------------------------------------

_PHRASE_RE_CACHE: Dict[Tuple[str, ...], "re.Pattern[str]"] = {}


def _phrase_re(phrases: Sequence[str]) -> "re.Pattern[str]":
    """One compiled alternation per lexicon (longest phrase first).

    The old per-phrase regex scan ran ~150 regexes per transcript
    feature extraction, which dominated 2h-transcript proposal scoring.
    """
    key = tuple(phrases)
    pattern = _PHRASE_RE_CACHE.get(key)
    if pattern is None:
        alternatives = sorted(key, key=len, reverse=True)
        pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(p) for p in alternatives) + r")\b")
        _PHRASE_RE_CACHE[key] = pattern
    return pattern


def _phrase_matches(lowered: str, phrases: Sequence[str]) -> List[str]:
    """Non-overlapping phrase matches in occurrence order.

    Overlapping lexicon entries count once: "production team" is one
    production occurrence, not "production" + "production team"; likewise
    "wait wait" is one hook, not "wait wait" + "wait".
    """
    if not lowered or not phrases:
        return []
    return [m.group(0) for m in _phrase_re(phrases).finditer(lowered)]


def _phrase_hits(lowered: str, phrases: Sequence[str]) -> List[str]:
    """Distinct phrases present in ``lowered`` (word-boundary aware)."""
    seen: List[str] = []
    for match in _phrase_matches(lowered, phrases):
        if match not in seen:
            seen.append(match)
    return seen


def _phrase_occurrences(lowered: str, phrases: Sequence[str]) -> int:
    return len(_phrase_matches(lowered, phrases))


@dataclass
class _TranscriptFeatures:
    transcript: str
    tokens: List[str]
    hook_hits: List[str]
    production_hits: List[str]
    production_occurrences: int
    questions: int
    exclamations: int
    laughter: bool
    money_or_number: bool
    named_entities: List[str]
    surprise_hits: List[str]
    first_person_story: bool
    filler_ratio: float
    unique_ratio: float
    repeated_phrase: bool


def _features(transcript: str, markers: List[str]) -> _TranscriptFeatures:
    lowered = transcript.lower()
    tokens = _tokens(transcript)
    token_set = set(tokens)

    # Capitalised words that are not sentence-initial look like names.
    named: List[str] = []
    for sentence in _SENTENCE_SPLIT_RE.findall(transcript):
        words = _WORD_RE.findall(sentence)
        for word in words[1:]:
            if word[:1].isupper() and word.lower() not in ("i",) \
                    and word.lower() not in named:
                named.append(word.lower())

    filler = sum(1 for t in tokens if t in _FILLER_WORDS)
    filler += 2 * _phrase_occurrences(lowered, _FILLER_PHRASES)
    filler_ratio = filler / len(tokens) if tokens else 0.0

    trigrams = [tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)]
    repeated = bool(trigrams) and Counter(trigrams).most_common(1)[0][1] >= 3

    return _TranscriptFeatures(
        transcript=transcript,
        tokens=tokens,
        hook_hits=_phrase_hits(lowered, _HOOK_PHRASES),
        production_hits=_phrase_hits(lowered, _PRODUCTION_PHRASES),
        production_occurrences=_phrase_occurrences(
            lowered, _PRODUCTION_PHRASES),
        questions=transcript.count("?"),
        exclamations=transcript.count("!"),
        laughter=bool(token_set & _LAUGHTER_WORDS)
        or any(any(p in m for p in _POSITIVE_MARKERS) for m in markers),
        money_or_number=bool(_NUMBER_RE.search(transcript))
        or bool(token_set & _MONEY_WORDS),
        named_entities=named,
        surprise_hits=sorted(token_set & _SURPRISE_CONFLICT),
        first_person_story=bool(token_set & {"i", "my", "we", "me", "our"})
        and bool(_phrase_hits(lowered, _SETUP_MARKERS + _PAYOFF_MARKERS)),
        filler_ratio=filler_ratio,
        unique_ratio=(len(token_set) / len(tokens)) if tokens else 0.0,
        repeated_phrase=repeated,
    )


def _semantic_score(f: _TranscriptFeatures, negative_marker_ratio: float) -> float:
    if not f.tokens:
        return 0.0
    # Baseline for substantive speech; interest markers build on it.
    score = 16.0 if len(f.tokens) >= 20 else 10.0
    score += min(30.0, 11.0 * len(f.hook_hits))
    score += min(16.0, 8.0 * f.questions)
    score += min(10.0, 5.0 * f.exclamations)
    score += 10.0 if f.laughter else 0.0
    score += 10.0 if f.money_or_number else 0.0
    score += min(12.0, 4.0 * len(f.named_entities))
    score += min(18.0, 6.0 * len(f.surprise_hits))
    score += 10.0 if f.first_person_story else 0.0

    # Penalties: repetition, filler, production talk, non-speech markers.
    if f.unique_ratio < 0.40:
        score -= 28.0
    elif f.unique_ratio < 0.55:
        score -= 16.0
    elif f.unique_ratio < 0.65 and len(f.tokens) >= 24:
        score -= 7.0
    if f.repeated_phrase:
        score -= 14.0
    if f.filler_ratio > 0.35:
        score -= 20.0
    elif f.filler_ratio > 0.22:
        score -= 10.0
    score -= min(58.0, 17.0 * f.production_occurrences)
    score -= min(25.0, 35.0 * negative_marker_ratio)
    return _clamp(score)


def _speech_score(word_count: int, wps: float,
                  negative_marker_ratio: float) -> float:
    if word_count == 0:
        return 0.0
    # Density: 0.4 wps is the veto floor, ~1.2-2.8 wps is natural speech.
    if wps < _MIN_WORDS_PER_SECOND:
        density = 25.0 * (wps / _MIN_WORDS_PER_SECOND)
    elif wps < 1.2:
        density = 25.0 + 55.0 * (wps - 0.4) / 0.8
    elif wps <= 2.8:
        density = 80.0 + 20.0 * min(1.0, (wps - 1.2) / 0.8)
    elif wps <= 4.0:
        density = 100.0 - 15.0 * (wps - 2.8) / 1.2
    else:  # shouting/rushed mush
        density = max(45.0, 85.0 - 10.0 * (wps - 4.0))
    # Amount: a handful of words cannot carry a clip.
    amount = min(1.0, word_count / 36.0)
    score = density * (0.45 + 0.55 * amount)
    score -= min(30.0, 40.0 * negative_marker_ratio)
    return _clamp(score)


def _story_score(transcript: str, window_cues: Sequence[Any],
                 prepared: PreparedCues, start: float, end: float,
                 f: _TranscriptFeatures) -> Tuple[float, bool, bool]:
    """Returns (score, starts_at_boundary, ends_complete).

    Lowercase/unpunctuated auto-captions are judged on cue boundaries,
    not on punctuation/casing they never had: previously the identical
    story lost ~16 story points (boundary + sentence-count credit)
    merely for being auto-caption styled.
    """
    if not f.tokens or not window_cues:
        return 0.0, False, False
    spoken_cues = [c for c in window_cues if _spoken_text(_cue_text(c))]
    if not spoken_cues:
        return 0.0, False, False
    first, last = spoken_cues[0], spoken_cues[-1]
    first_text = _spoken_text(_cue_text(first))
    last_text = _spoken_text(_cue_text(last))
    dangling = bool(f.tokens) and f.tokens[-1] in {
        "and", "but", "so", "because", "the", "a", "to", "of", "then",
        "if", "when", "with",
    }
    # Caption style: terminal punctuation anywhere in the window means
    # boundary cues can be judged by it; its absence (typical rolling
    # auto-captions) means cue boundaries are the only signal available.
    punctuated = bool(re.search(r"[.!?]", transcript))
    cased = any(ch.isupper() for ch in transcript)

    # Start boundary: window opens at/before the first cue (not mid-cue),
    # the cue does not read as a lowercase continuation *in a cased/
    # punctuated transcript*, and any cue just before the window ended a
    # sentence or left a gap (punctuated style only).
    starts_boundary = _cue_start(first) >= start - 0.35
    if first_text[:1].islower() and (punctuated or cased):
        starts_boundary = False
    previous = [c for c in prepared.overlapping_spoken(start - 30.0,
                                                       start + 0.05)
                if _cue_end(c) <= start + 0.05]
    if previous and punctuated:
        prev = max(previous, key=_cue_end)
        if start - _cue_end(prev) < _SILENCE_GAP and not _TERMINAL_RE.search(
                _spoken_text(_cue_text(prev))):
            starts_boundary = False

    ends_complete = bool(_TERMINAL_RE.search(last_text))
    if not punctuated and not dangling:
        # Unpunctuated: ending on a whole cue (not cutting it off) is the
        # available completeness signal.
        ends_complete = _cue_end(last) <= end + 0.35
    if _cue_end(last) > end + 0.35:
        ends_complete = False  # window cuts the last cue off
    following = [c for c in prepared.overlapping_spoken(end - 0.05,
                                                        end + 30.0)
                 if _cue_start(c) >= end - 0.05]
    if following and ends_complete and punctuated:
        nxt = min(following, key=_cue_start)
        if _cue_start(nxt) - end < 0.6 and _spoken_text(
                _cue_text(nxt))[:1].islower():
            ends_complete = False

    if punctuated:
        sentence_count = len([s for s in _SENTENCE_SPLIT_RE.findall(transcript)
                              if _tokens(s)])
    else:
        # Cue/phrase units stand in for sentences.
        sentence_count = max(len(spoken_cues),
                             min(4, len(f.tokens) // 14))
    lowered = transcript.lower()
    third = max(1, len(lowered) // 3)
    setup_early = bool(_phrase_hits(lowered[:third], _SETUP_MARKERS))
    payoff_late = bool(_phrase_hits(lowered[-third:], _PAYOFF_MARKERS)) \
        or "!" in transcript[-third:] or f.laughter

    score = 18.0
    score += 20.0 if starts_boundary else -8.0
    score += 20.0 if ends_complete else -8.0
    score += 14.0 if setup_early else 0.0
    score += 16.0 if payoff_late else 0.0
    score += 12.0 if sentence_count >= 3 else (6.0 if sentence_count == 2
                                               else 0.0)
    if setup_early and not payoff_late:
        score -= 12.0  # dangling setup, no payoff
    if dangling:
        score -= 18.0
    if f.production_occurrences >= 2:
        score -= 15.0
    return _clamp(score), starts_boundary, ends_complete


def _chat_score(multiplier: Optional[float],
                sample_messages: Sequence[str]) -> float:
    if multiplier is None:
        return 0.0
    m = float(multiplier)
    if m <= 1.0:
        score = 10.0 * max(0.0, m)
    else:
        # x2 -> 50, x3 -> ~73, x4 -> 90, x5+ -> ~100.
        score = 10.0 + 40.0 * math.log2(m)
    # Excited sample messages corroborate a real spike (small bonus
    # only). With no spike (m <= 1) they must not manufacture one --
    # that let a transcript proposal earn a "chat" bonus from its own
    # transcript passed as sample messages.
    if m <= 1.0:
        return _clamp(score)
    excitement = 0
    for message in sample_messages or ():
        text = str(message)
        lowered = text.lower()
        if "!" in text or any(w in lowered for w in
                              ("omg", "wtf", "lol", "lmao", "no way", "clip")):
            excitement += 1
        elif len(text) >= 4 and text.upper() == text and any(
                ch.isalpha() for ch in text):
            excitement += 1
    score += min(12.0, 4.0 * excitement)
    return _clamp(score)


def _volume_score(multiplier: Optional[float]) -> float:
    if multiplier is None:
        return 0.0
    m = float(multiplier)
    if m <= 1.0:
        return 0.0
    # Same mapping as fusion.normalized_volume_strength: x2 -> 30,
    # x3.16 (+10 dB) -> 50, x10 (+20 dB) -> 100.
    return _clamp(100.0 * math.log10(m))


def _hook_text(transcript: str, f: _TranscriptFeatures) -> str:
    """Short (<=8 words) quote actually present in the transcript."""
    if len(f.tokens) < 3 or f.production_occurrences >= 2:
        return ""
    if f.unique_ratio < 0.45 and len(f.tokens) >= 12:
        return ""  # repetitive shouting has no quotable hook
    # Candidate clauses: sentences, then comma/semicolon clauses.
    clauses: List[str] = []
    for sentence in _SENTENCE_SPLIT_RE.findall(transcript):
        clauses.append(sentence.strip())
        clauses.extend(part.strip() for part in re.split(r"[,;:]", sentence)
                       if part.strip())

    best, best_score = "", 0.0
    for clause in clauses:
        words = clause.split()
        if len(words) < 2:
            continue
        lowered = clause.lower()
        if _phrase_hits(lowered, _PRODUCTION_PHRASES):
            continue
        clause_tokens = _tokens(clause)
        if clause_tokens and sum(
                1 for t in clause_tokens if t in _FILLER_WORDS
        ) / len(clause_tokens) > 0.5:
            continue
        score = 11.0 * len(_phrase_hits(lowered, _HOOK_PHRASES))
        score += 8.0 if "?" in clause else 0.0
        score += 5.0 if "!" in clause else 0.0
        score += 6.0 * len(set(clause_tokens) & _SURPRISE_CONFLICT)
        score += 6.0 if _NUMBER_RE.search(clause) else 0.0
        score += 4.0 if set(clause_tokens) & _LAUGHTER_WORDS else 0.0
        # Prefer a complete short clause; longer ones get windowed below.
        score += 3.0 if len(words) <= 8 else 0.0
        if score > best_score:
            best, best_score = clause, score

    if not best:
        # Nothing hooky: the opening words are the honest hook, if the
        # speech itself is substantive and varied.
        if len(f.tokens) >= 12 and f.filler_ratio <= 0.35:
            best = " ".join(transcript.split()[:8])
        else:
            return ""
    words = best.split()
    if len(words) > 8:
        # Contiguous 8-word window containing the most interesting words.
        best_window, best_window_score = words[:8], -1.0
        for i in range(len(words) - 7):
            window = words[i:i + 8]
            lowered = " ".join(window).lower()
            score = 11.0 * len(_phrase_hits(lowered, _HOOK_PHRASES))
            score += 6.0 * len(set(_tokens(lowered)) & _SURPRISE_CONFLICT)
            score += 6.0 if _NUMBER_RE.search(lowered) else 0.0
            if score > best_window_score:
                best_window, best_window_score = window, score
        words = best_window
    hook = re.sub(r"\s+", " ", " ".join(words)).strip(" ,;:")
    return hook if len(hook.split()) >= 2 else ""


# ---------------------------------------------------------------------------
# Topic-context segmentation and assessment
# ---------------------------------------------------------------------------

def _content_words(text: str) -> frozenset:
    """Content words (topic-bearing tokens) of a text/unit."""
    return frozenset(
        t for t in _tokens(text)
        if len(t) > 2 and t not in _STOPWORDS and t not in _FILLER_WORDS)


def _unit_content(unit: Any) -> frozenset:
    content = getattr(unit, "content", None)
    if content:
        return content
    return _content_words(getattr(unit, "text", "") or "")


def _discourse_marker(text: str, markers: Sequence[str]) -> str:
    """Discourse marker opening ``text`` ('' if none)."""
    lowered = (text or "").strip().lower()
    for marker in markers:
        if lowered == marker or lowered.startswith(
                (marker + " ", marker + ",", marker + "!", marker + ".")):
            return marker
    return ""


def _overlap_coeff(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _topic_boundaries(units: Sequence[Any]) -> Dict[int, str]:
    """Unit indices that start a new topic segment, with the reason.

    Conservative by design: a story's sentences introduce new words
    constantly, so content shift alone is not a topic change. A
    boundary needs an explicit discourse marker ("anyway" ...), a long
    pause plus shift, a setup/discourse opening after a settled topic,
    or a shift into/out of production talk.
    """
    boundaries: Dict[int, str] = {}
    for i in range(1, len(units)):
        prev, unit = units[i - 1], units[i]
        prev_content = frozenset().union(
            *[_unit_content(u) for u in units[max(0, i - 2):i]]) \
            if i else frozenset()
        next_content = frozenset().union(
            *[_unit_content(u) for u in units[i:i + 2]])
        overlap = _overlap_coeff(prev_content, next_content)
        gap = unit.start - prev.end
        strong = _discourse_marker(unit.text, _STRONG_DISCOURSE)
        weak = _discourse_marker(unit.text, _WEAK_DISCOURSE)
        production_shift = bool(getattr(unit, "production", False)) != \
            bool(getattr(prev, "production", False))
        setup_opening = bool(_phrase_hits(
            unit.text.lower()[:60], _SETUP_MARKERS))
        prev_duration = prev.end - units[max(0, i - 2)].start
        if production_shift and len(_tokens(unit.text)) >= 4:
            boundaries[i] = "production/meta talk shift"
        elif strong in ("anyway", "alright", "all right", "so anyway",
                        "moving on", "new topic", "speaking of") \
                and overlap < 0.4:
            boundaries[i] = f"discourse marker '{strong}'"
        elif strong and overlap < 0.08 and prev_duration >= 8.0:
            boundaries[i] = f"discourse marker '{strong}' with topic shift"
        elif gap > 2.8 and overlap < 0.15 \
                and len(next_content) >= 4:
            boundaries[i] = "long pause with topic shift"
        elif (weak or setup_opening) and overlap < 0.05 \
                and prev_duration >= 10.0 and len(next_content) >= 4:
            boundaries[i] = "new setup after settled topic"
        elif gap > 1.6 and overlap == 0.0 and prev_duration >= 12.0 \
                and len(next_content) >= 5 and len(prev_content) >= 5:
            boundaries[i] = "pause and complete content shift"
    return boundaries


def _topic_label(units: Sequence[Any]) -> str:
    """Short topic label from the units' most repeated content words."""
    counts: Counter = Counter()
    first_seen: Dict[str, int] = {}
    position = 0
    for unit in units:
        content = _unit_content(unit)
        for token in _tokens(unit.text):
            if token in content:
                counts[token] += 1
                first_seen.setdefault(token, position)
            position += 1
    if not counts:
        return ""
    ranked = sorted(counts, key=lambda t: (-counts[t], first_seen[t]))
    # Prefer repeated words; fall back to the first specific words.
    repeated = [t for t in ranked if counts[t] >= 2]
    chosen = (repeated or ranked)[:3]
    return " / ".join(chosen)


def _unit_ends_sentence(unit: Any, nxt: Any = None) -> bool:
    """True when speech actually finishes at this unit's end.

    Terminal punctuation is proof. Without it (unpunctuated
    auto-captions / Whisper segments), a dangling final word or a
    continuation opening in the next unit means the sentence is still
    running; a real pause (>=0.9s) or a strong discourse marker
    opening the next unit means the thought ended there. Anything
    else is treated as unfinished: cutting there leaves the speaker
    mid-sentence, which is exactly the failure this guards against.
    """
    text = (getattr(unit, "text", "") or "").strip()
    if _TERMINAL_RE.search(text):
        return True
    tokens = _tokens(text)
    if tokens and tokens[-1] in _DANGLING_ENDS:
        return False
    if nxt is None:
        # No following speech in the available transcript: no evidence
        # the sentence continues (context units span +-90s, so this
        # only happens at the true end of speech).
        return True
    gap = float(getattr(nxt, "start", 0.0)) - float(getattr(unit, "end", 0.0))
    next_text = getattr(nxt, "text", "") or ""
    if _discourse_marker(next_text, _STRONG_DISCOURSE):
        return True
    next_tokens = _tokens(next_text)
    if next_tokens and next_tokens[0] in _CONTINUATION_STARTS \
            and gap < 1.2:
        return False
    if gap >= 0.9:
        return True
    return bool(getattr(unit, "complete", False))


def _unit_starts_sentence(unit: Any, prev: Any = None) -> bool:
    """True when this unit opens a sentence rather than continuing one."""
    if prev is None:
        return True
    if _unit_ends_sentence(prev, unit):
        return True
    tokens = _tokens(getattr(unit, "text", "") or "")
    if tokens and tokens[0] in _CONTINUATION_STARTS:
        return False
    return bool(_discourse_marker(getattr(unit, "text", "") or "",
                                  _STRONG_DISCOURSE + _WEAK_DISCOURSE))


@dataclass
class _ContextAssessment:
    score: float = 0.0
    penalty: float = 0.0
    topic_label: str = ""
    reason: str = ""
    mid_sentence_start: bool = False
    mid_sentence_end: bool = False
    incomplete_start: bool = False   # first unit continues a sentence
    incomplete_end: bool = False     # last unit never finishes
    missing_setup: bool = False
    missing_payoff: bool = False
    drift_ratio: float = 0.0
    starts_at_topic: bool = False
    ends_at_topic: bool = False


def _context_assessment(units: Sequence[Any], start: float, end: float,
                        boundaries: Optional[Dict[int, str]] = None,
                        label: bool = True
                        ) -> _ContextAssessment:
    """Context completeness/coherence of [start, end] over topic units.

    ``units`` should include speech around the window, not just inside
    it, so missing setup/payoff and drift can be judged against the
    neighbouring topic.
    """
    result = _ContextAssessment()
    inside_idx = [i for i, u in enumerate(units)
                  if u.end > start + 0.05 and u.start < end - 0.05]
    if not inside_idx:
        result.reason = "No speech units inside the window"
        return result
    if boundaries is None:
        boundaries = _topic_boundaries(units)
    first_idx, last_idx = inside_idx[0], inside_idx[-1]
    first, last = units[first_idx], units[last_idx]
    inside = [units[i] for i in inside_idx]
    duration = max(0.1, end - start)
    result.topic_label = _topic_label(inside) if label else ""

    result.mid_sentence_start = start > first.start + 0.35
    result.mid_sentence_end = end < last.end - 0.35
    result.starts_at_topic = first_idx == 0 or first_idx in boundaries
    result.ends_at_topic = last_idx == len(units) - 1 \
        or (last_idx + 1) in boundaries

    first_tokens = _tokens(first.text)
    last_tokens = _tokens(last.text)
    first_is_setup = bool(
        _discourse_marker(first.text, _STRONG_DISCOURSE + _WEAK_DISCOURSE)
        or _phrase_hits(first.text.lower()[:80],
                        _SETUP_MARKERS + _HOOK_PHRASES))
    prev = units[first_idx - 1] if first_idx > 0 else None
    if prev is not None and not result.starts_at_topic \
            and not result.mid_sentence_start and not first_is_setup:
        continuation = bool(first_tokens) and \
            first_tokens[0] in _CONTINUATION_STARTS
        prev_setup = bool(_phrase_hits(prev.text.lower(),
                                       _SETUP_MARKERS))
        if continuation or prev_setup or (
                first.start - prev.end < 1.2
                and _overlap_coeff(_unit_content(prev),
                                   _unit_content(first)) > 0.1):
            result.missing_setup = True

    nxt = units[last_idx + 1] if last_idx + 1 < len(units) else None
    # Sentence completion at the edges, judged on punctuation, dangling
    # words, continuation openings and pauses -- not just on whether
    # the window happens to align with a unit edge. A window can end
    # exactly on a unit boundary and still cut the speaker off.
    result.incomplete_end = result.mid_sentence_end or \
        not _unit_ends_sentence(last, nxt)
    result.incomplete_start = result.mid_sentence_start or \
        not _unit_starts_sentence(first, prev)
    if nxt is not None and not result.ends_at_topic \
            and not result.mid_sentence_end:
        next_tokens = _tokens(nxt.text)
        continuation = bool(next_tokens) and \
            next_tokens[0] in _CONTINUATION_STARTS
        payoff_next = bool(_phrase_hits(nxt.text.lower()[:80],
                                        _PAYOFF_MARKERS))
        dangling = bool(last_tokens) and \
            last_tokens[-1] in _DANGLING_ENDS
        if continuation or payoff_next or dangling:
            result.missing_payoff = True

    drift_start = None
    for i in inside_idx[1:]:
        if i in boundaries and units[i].start < end - 0.35:
            drift_start = units[i].start
            break
    if drift_start is not None:
        result.drift_ratio = max(0.0, (end - drift_start) / duration)

    # Coherence: shared content between adjacent units (small credit;
    # stories legitimately introduce new words each sentence).
    coherence = 0.0
    if len(inside) > 1:
        coherence = sum(
            _overlap_coeff(_unit_content(a), _unit_content(b))
            for a, b in zip(inside, inside[1:])) / (len(inside) - 1)

    score = 52.0
    # Unfinished edges are the worst context failure (the speaker is
    # cut off mid-thought), so they outweigh shape/duration credits.
    score += 14.0 if not result.incomplete_start else -26.0
    score += 14.0 if not result.incomplete_end else -36.0
    score += 8.0 if result.starts_at_topic or first_is_setup else 0.0
    score += 8.0 if result.ends_at_topic else 0.0
    score -= 14.0 if result.missing_setup else 0.0
    score -= 12.0 if result.missing_payoff else 0.0
    if result.drift_ratio > 0.12:
        score -= min(30.0, 45.0 * result.drift_ratio)
    score += min(6.0, 12.0 * coherence)
    result.score = _clamp(score)

    penalty = 0.0
    penalty += 12.0 if result.incomplete_start else 0.0
    penalty += 18.0 if result.incomplete_end else 0.0
    penalty += 4.0 if result.missing_setup else 0.0
    penalty += 4.0 if result.missing_payoff else 0.0
    if result.drift_ratio > 0.12:
        penalty += min(10.0, 20.0 * result.drift_ratio)
    result.penalty = penalty

    notes: List[str] = []
    if result.incomplete_start:
        notes.append("starts mid-sentence, before the setup completes")
    elif result.starts_at_topic:
        notes.append("starts at the topic/setup boundary")
    elif first_is_setup:
        notes.append("starts with the setup")
    if result.missing_setup:
        notes.append("preceding setup context is cut off")
    if result.incomplete_end:
        notes.append("ends mid-sentence, before the speaker finishes")
    elif result.ends_at_topic and result.drift_ratio <= 0.12:
        notes.append("ends when the topic completes")
    if result.missing_payoff:
        notes.append("cuts before the payoff/continuation")
    if result.drift_ratio > 0.12:
        notes.append(
            f"trailing off-topic drift fills "
            f"{result.drift_ratio:.0%} of the clip")
    if not notes:
        notes.append("complete sentence/topic units throughout")
    topic = f"Topic: {result.topic_label}. " if result.topic_label else ""
    result.reason = topic + "; ".join(notes) + "."
    return result


# ---------------------------------------------------------------------------
# score_candidate
# ---------------------------------------------------------------------------

def score_candidate(*, start: float, end: float, peak_time: float,
                    cues: Any, tier: int = 3,
                    chat_multiplier: Optional[float] = None,
                    volume_multiplier: Optional[float] = None,
                    sample_messages: Sequence[str] = (),
                    threshold: float = DEFAULT_THRESHOLD,
                    min_seconds: float = _DEFAULT_MIN_SECONDS,
                    require_hook: bool = True) -> RetentionScore:
    """Score one candidate window for cold-viewer retention.

    ``cues`` are Cue-like objects in source-VOD time (or a
    :class:`PreparedCues`); only words spoken inside ``[start, end]``
    count toward the transcript/hook, so a cue straddling an edge cannot
    leak a hook quote from outside the clip. See the module docstring
    for weights, missing-signal imputation and the hard vetoes. A pass
    guarantees ``end - start >= min_seconds`` and, unless
    ``require_hook`` is False, a non-empty hook quote.
    """
    start, end = float(start), float(end)
    duration = max(0.0, end - start)
    threshold = float(threshold)
    prepared = prepare_cues(cues)
    if prepared.cues and not prepared.has_speech:
        # [music]-only caption track: no speech was transcribed anywhere,
        # so retention cannot be verified. Vetoing every candidate would
        # punish a caption-track limitation; instead pass through as
        # unverified (like having no transcript) to be ranked by the
        # chat/volume signals. A music window inside a transcript that
        # does contain speech still vetoes below.
        missing = [name for name, mult in
                   (("chat", chat_multiplier), ("volume", volume_multiplier))
                   if mult is None]
        note = ("Captions contain only non-speech markers like [music] "
                "— speech and hook quality are unverified, so this "
                "candidate is ranked by chat/volume signals only")
        return RetentionScore(
            total=round(threshold, 2), passed=True, threshold=threshold,
            reasons=[note], missing_signals=missing,
            context_reason=note + ".", retention_unverified=True)
    original_window = prepared.overlapping(start, end)
    window_cues = [_clip_cue_to_window(c, start, end)
                   for c in original_window]
    transcript = _transcript_of(window_cues)
    markers: List[str] = []
    for cue in original_window:
        markers.extend(_markers(_cue_text(cue)))
    negative_markers = [
        m for m in markers
        if any(n in m for n in _NEGATIVE_MARKERS)
        and not any(p in m for p in _POSITIVE_MARKERS)
    ]
    marker_cues = sum(1 for c in original_window if _markers(_cue_text(c)))
    negative_marker_ratio = (
        len(negative_markers) / max(1, len(original_window))
        if original_window else 0.0
    )

    f = _features(transcript, markers)
    word_count = len(f.tokens)
    wps = word_count / duration if duration > 0 else 0.0
    hook_text = _hook_text(transcript, f)

    semantic = _semantic_score(f, negative_marker_ratio)
    speech = _speech_score(word_count, wps, negative_marker_ratio)
    story, starts_boundary, ends_complete = _story_score(
        transcript, window_cues, prepared, start, end, f)
    # Topic context: does the window start at the setup, end at the
    # payoff/topic completion, and stay on one topic? Judged against
    # units around the window, folded into story, with an explicit
    # penalty so mid-sentence cuts and trailing drift cannot hide
    # behind a loud/chatty spike.
    context_units = prepared.sentences_overlapping(start - 90.0,
                                                   end + 90.0)
    context = _context_assessment(context_units, start, end)
    if word_count:
        story = _clamp(0.55 * story + 0.45 * context.score)
    chat = _chat_score(chat_multiplier, sample_messages)
    volume = _volume_score(volume_multiplier)

    # Unavailable signals are imputed at a neutral-low prior, not
    # renormalised away (which gave both-signals-missing transcript
    # proposals a free ride) and not zeroed (which auto-failed
    # volume-only jobs for missing chat replay).
    missing_signals: List[str] = []
    components = {"semantic": semantic, "speech": speech, "story": story,
                  "chat": chat, "volume": volume}
    if chat_multiplier is None:
        components["chat"] = _MISSING_SIGNAL_SCORE
        missing_signals.append("chat")
    if volume_multiplier is None:
        components["volume"] = _MISSING_SIGNAL_SCORE
        missing_signals.append("volume")
    total = sum(components[name] * weight
                for name, weight in _WEIGHTS.items()) / sum(_WEIGHTS.values())
    total += _TIER_BONUS.get(int(tier), 0.0)
    total -= context.penalty
    total = _clamp(total)

    reasons: List[str] = []
    rejection: List[str] = []
    veto_cap: Optional[float] = None

    def veto(cap: float, message: str) -> None:
        nonlocal veto_cap
        rejection.append(message)
        cap = min(cap, threshold - 1.0) if threshold > 1.0 else cap
        veto_cap = cap if veto_cap is None else min(veto_cap, cap)

    # --- Hard vetoes: quality beats loudness, chat and tier. ---
    if word_count < _MIN_WORDS or wps < _MIN_WORDS_PER_SECOND:
        veto(34.0,
             f"Only {word_count} spoken words in {duration:.0f}s "
             f"({wps:.2f} words/sec) — mostly music/noise, "
             f"nothing for a viewer to follow")
    bracket_dominating = bool(original_window) and (
        (marker_cues >= max(2, len(original_window) / 2) and wps < 0.8)
        or (len(negative_markers) >= 3
            and len(negative_markers) >= max(1, word_count // 4))
    )
    if bracket_dominating and negative_markers:
        veto(34.0,
             "Non-speech markers like "
             f"[{negative_markers[0]}] dominate the window — "
             "it is mostly music/noise, not a moment")
    production_dominating = f.production_occurrences >= 3 or (
        f.production_occurrences >= 2
        and word_count > 0
        and f.production_occurrences / max(1, word_count) >= 0.06
        and semantic < 35.0
    )
    if production_dominating:
        veto(35.0,
             "Production talk, not a viewer moment "
             f"({', '.join(repr(h) for h in f.production_hits[:3])})")
    elif f.production_occurrences:
        rejection.append(
            "Contains production/meta talk "
            f"({', '.join(repr(h) for h in f.production_hits[:2])})")
    if word_count >= _MIN_WORDS and semantic < _MIN_SEMANTIC:
        veto(40.0,
             "Nothing semantically interesting is said — loudness alone "
             "cannot carry this window")
    # Pass guarantees: a clip that passes is long enough to be a clip
    # and has a quotable hook from inside the window.
    if duration < float(min_seconds) - 0.05:
        veto(40.0,
             f"Window is only {duration:.0f}s — below the "
             f"{float(min_seconds):.0f}s minimum clip length")
    if require_hook and not hook_text:
        veto(40.0, "No quotable hook line inside the window")

    if veto_cap is not None:
        total = min(total, max(0.0, veto_cap))
    passed = veto_cap is None and total >= threshold

    # --- Plain-English reasons. ---
    if f.hook_hits:
        reasons.append(f"Hook phrase in transcript: '{f.hook_hits[0]}'")
    if f.questions:
        reasons.append("A question is asked on camera — open loop for viewers")
    if f.laughter:
        reasons.append("Laughter/reaction in the window")
    if f.money_or_number:
        reasons.append("Money or a concrete number is mentioned")
    if f.named_entities:
        reasons.append(
            f"Named person/place mentioned: {f.named_entities[0].title()}")
    if f.surprise_hits:
        reasons.append(
            f"Surprise/conflict language: '{f.surprise_hits[0]}'")
    if f.first_person_story:
        reasons.append("First-person story being told")
    if word_count >= _MIN_WORDS and wps >= 0.8:
        reasons.append(f"Clear speech throughout ({wps:.1f} words/sec)")
    if starts_boundary and ends_complete and word_count >= _MIN_WORDS:
        reasons.append("Starts and ends on sentence boundaries — "
                       "a complete little story")
    if word_count >= _MIN_WORDS and context.score >= 75.0:
        reasons.append(f"Topic context complete — {context.reason}")
    if chat_multiplier is not None and chat >= 50.0:
        reasons.append(f"Chat spike corroborates it (x{float(chat_multiplier):.1f})")
    if volume_multiplier is not None and volume >= 50.0:
        reasons.append(f"Volume spike corroborates it (x{float(volume_multiplier):.1f})")
    if int(tier) == 1:
        reasons.append("Tier 1: chat and volume spiked together")

    if not passed:
        if f.unique_ratio < 0.5 and word_count >= 12:
            rejection.append(
                f"Repetitive speech (unique-word ratio {f.unique_ratio:.2f})"
                " — the same phrase over and over")
        if f.filler_ratio > 0.35 and word_count >= 12:
            rejection.append("Mostly filler words, little actual content")
        if word_count >= _MIN_WORDS and not starts_boundary:
            rejection.append("Starts mid-sentence — no setup for a cold viewer")
        if word_count >= _MIN_WORDS and not ends_complete:
            rejection.append("Ends mid-sentence — no payoff before the cut")
        if context.missing_setup:
            rejection.append(
                "Setup context is cut off — the topic starts before "
                "the clip does")
        if context.missing_payoff:
            rejection.append(
                "Cuts before the payoff — the topic continues after "
                "the clip ends")
        if context.drift_ratio > 0.12:
            rejection.append(
                f"Trailing off-topic drift fills "
                f"{context.drift_ratio:.0%} of the clip after the "
                f"topic completes")
        if not rejection or (veto_cap is None and total < threshold):
            rejection.append(
                f"Retention score {total:.0f} is below the "
                f"{threshold:.0f} threshold")
    else:
        rejection = []

    excerpt = transcript
    if len(excerpt) > 240:
        cut = excerpt[:237].rsplit(" ", 1)[0].rstrip(" ,;:")
        excerpt = (cut or excerpt[:237]) + "..."

    return RetentionScore(
        total=round(total, 2),
        chat=round(chat, 2),
        volume=round(volume, 2),
        speech=round(speech, 2),
        semantic=round(semantic, 2),
        story=round(story, 2),
        passed=bool(passed),
        threshold=threshold,
        reasons=reasons,
        rejection_reasons=rejection if not passed else [],
        hook_text=hook_text,
        transcript_excerpt=excerpt,
        word_count=word_count,
        words_per_second=round(wps, 3),
        unique_ratio=round(f.unique_ratio, 3),
        missing_signals=missing_signals,
        topic_label=context.topic_label,
        context_reason=context.reason,
        context_score=round(context.score, 2),
        retention_unverified=False,
    )


# ---------------------------------------------------------------------------
# refine_window (hook-first editing)
# ---------------------------------------------------------------------------

@dataclass
class _Sentence:
    """A sentence/topic unit: the smallest boundary a clip should cut on."""

    start: float
    end: float
    text: str
    complete: bool = False        # ended on terminal punctuation
    boundary_reason: str = ""     # why this unit starts a new unit
    content: frozenset = frozenset()
    production: bool = False


def _split_discourse_piece(text: str) -> List[str]:
    """Split an unpunctuated piece before a strong discourse marker."""
    words = text.split()
    if len(words) < 8:
        return [text]
    lowered = [w.strip(",.!?").lower() for w in words]
    for i in range(4, len(words) - 2):
        two = " ".join(lowered[i:i + 2])
        if two in _STRONG_DISCOURSE or lowered[i] in (
                "anyway", "alright", "moving"):
            return [" ".join(words[:i])] + \
                _split_discourse_piece(" ".join(words[i:]))
    return [text]


def _sentences(cues: Sequence[Any]) -> List[_Sentence]:
    """Sentence/topic units from cues.

    Multi-sentence cues split by word share. Fragments across cues merge
    until terminal punctuation -- or, for unpunctuated auto-captions,
    until a discourse marker ("anyway", "okay so", "listen", ...), a
    long pause, a production-talk shift, a content-word shift after a
    substantive unit, or a length cap. The cap matters: previously an
    unpunctuated transcript merged into one giant "sentence" spanning
    the whole VOD, so no boundary existed anywhere near the peak.
    """
    # Flatten cues to timed pieces first.
    pieces: List[Tuple[float, float, str, bool]] = []
    for cue in cues:
        spoken = _spoken_text(_cue_text(cue))
        if not spoken:
            continue
        c_start, c_end = _cue_start(cue), _cue_end(cue)
        raw_pieces = [p.strip() for p in _SENTENCE_SPLIT_RE.findall(spoken)
                      if p.strip()]
        expanded: List[str] = []
        for piece in raw_pieces:
            if _TERMINAL_RE.search(piece):
                expanded.append(piece)
            else:
                for sub in _split_discourse_piece(piece):
                    words = sub.split()
                    # Cap run-on unpunctuated pieces (~24 words each) so
                    # a single huge cue still yields usable boundaries.
                    while len(words) > 28:
                        expanded.append(" ".join(words[:24]))
                        words = words[24:]
                    if words:
                        expanded.append(" ".join(words))
        total_words = max(1, sum(len(p.split()) for p in expanded))
        cursor = c_start
        for piece in expanded:
            share = len(piece.split()) / total_words
            piece_end = cursor + share * (c_end - c_start)
            pieces.append((cursor, piece_end, piece,
                           bool(_TERMINAL_RE.search(piece))))
            cursor = piece_end
    pieces.sort(key=lambda p: (p[0], p[1]))

    units: List[_Sentence] = []
    pending: Optional[_Sentence] = None
    pending_reason = "start of speech"

    def _close(unit: _Sentence) -> None:
        unit.content = _content_words(unit.text)
        unit.production = bool(_phrase_occurrences(
            unit.text.lower(), _PRODUCTION_PHRASES))
        units.append(unit)

    for p_start, p_end, piece, terminal in pieces:
        if pending is not None:
            gap = p_start - pending.end
            pending_words = len(_tokens(pending.text))
            piece_words = len(_tokens(piece))
            reason = ""
            if gap > 1.6:
                reason = "long pause"
            elif _discourse_marker(piece, _STRONG_DISCOURSE) \
                    and pending_words >= 4:
                reason = "discourse marker"
            elif pending_words >= 4 and piece_words >= 3 and bool(
                    _phrase_occurrences(piece.lower(),
                                        _PRODUCTION_PHRASES)) != bool(
                    _phrase_occurrences(pending.text.lower(),
                                        _PRODUCTION_PHRASES)):
                reason = "production-talk shift"
            elif pending_words >= 26 or pending.end - pending.start >= 11.0:
                reason = "unit length cap"
            elif pending_words >= 14 and piece_words >= 4 \
                    and not (_content_words(pending.text)
                             & _content_words(piece)) \
                    and (gap > 0.7 or pending.end - pending.start >= 7.0):
                reason = "content-word shift"
            elif pending_words >= 10 and piece_words >= 4 and bool(
                    _phrase_hits(piece.lower()[:60], _SETUP_MARKERS)) \
                    and _overlap_coeff(_content_words(pending.text),
                                       _content_words(piece)) < 0.1:
                reason = "new setup"
            if reason:
                _close(pending)
                pending = None
                pending_reason = reason
        if pending is None:
            pending = _Sentence(p_start, p_end, piece,
                                boundary_reason=pending_reason)
            pending_reason = ""
        else:
            pending.end = p_end
            pending.text = (pending.text + " " + piece).strip()
        if terminal:
            pending.complete = True
            _close(pending)
            pending = None
            pending_reason = "sentence boundary"
    if pending is not None:
        _close(pending)
    units.sort(key=lambda s: (s.start, s.end))
    return units


def _choose_topic_window(
        units: Sequence[Any], peak: float, min_seconds: float,
        max_seconds: float
) -> Optional[Tuple[float, float, str, str]]:
    """Best unit-aligned window around the peak by topic context.

    Candidate (start unit, end unit) pairs around the peak's topic
    segment are scored on context completeness, setup/payoff inclusion,
    segment containment (trailing off-topic drift is penalised even if
    it would lengthen the clip), production talk, and lead/tail shape.
    Returns None when no pair can contain the peak (caller falls back
    to peak anchoring).
    """
    if not units:
        return None
    peak_idx = next((i for i, u in enumerate(units) if u.end >= peak),
                    None)
    if peak_idx is None or units[peak_idx].start > peak + 20.0:
        return None
    if units[peak_idx].start > peak and peak_idx == 0:
        return None  # speech only starts after the peak
    boundaries = _topic_boundaries(units)
    seg_start = max([i for i in boundaries if i <= peak_idx], default=0)
    seg_end = min([i for i in boundaries if i > peak_idx],
                  default=len(units))  # exclusive
    peak_content = _unit_content(units[peak_idx])
    # Per-unit interest flags, computed once for all candidate pairs.
    unit_hook = [len(_phrase_hits(u.text.lower(), _HOOK_PHRASES))
                 for u in units]
    unit_setup = [bool(_phrase_hits(u.text.lower(), _SETUP_MARKERS))
                  for u in units]
    unit_payoff = [bool(_phrase_hits(u.text.lower(), _PAYOFF_MARKERS))
                   for u in units]

    best: Optional[Tuple[float, int, int]] = None
    i_lo = max(0, seg_start - 2, peak_idx - 5)
    j_hi = min(len(units) - 1, seg_end + 1, peak_idx + 6)
    for i in range(i_lo, peak_idx + 1):
        if units[i].start > peak:
            continue
        if peak - units[i].start > 30.0 and i < peak_idx:
            continue
        for j in range(peak_idx, j_hi + 1):
            if units[j].end < peak:
                continue
            if units[j].end - peak > 40.0 and j > peak_idx:
                continue
            start, end = units[i].start, units[j].end
            duration = end - start
            if duration > max_seconds:
                continue
            ctx = _context_assessment(units, start, end,
                                      boundaries=boundaries, label=False)
            score = 0.6 * ctx.score - ctx.penalty
            score += min(12.0, 4.0 * sum(unit_hook[i:j + 1]))
            score += 6.0 if any(unit_payoff[i:j + 1]) else 0.0
            score += 6.0 if any(unit_setup[i:j + 1]) else 0.0
            # Shape: enough setup before the peak, payoff after it,
            # total length in the comfortable middle of the range.
            lead, tail = peak - start, end - peak
            if lead < 3.0:
                score -= (3.0 - lead) * 4.0
            elif lead > 15.0:
                score -= (lead - 15.0) * 1.5
            if tail < 3.0:
                score -= (3.0 - tail) * 4.0
            elif tail > 20.0:
                score -= (tail - 20.0) * 1.0
            score -= abs(duration - 26.0) * 0.35
            if duration < min_seconds:
                score -= (min_seconds - duration) * 8.0
            # Topic-segment containment: start where the topic starts,
            # end where it completes; units outside are drift.
            if i == seg_start:
                score += 7.0
            if j == seg_end - 1:
                score += 7.0
            score -= 14.0 * max(0, seg_start - i)
            score -= 14.0 * max(0, j - (seg_end - 1))
            score -= 10.0 * sum(
                1 for u in units[i:j + 1]
                if getattr(u, "production", False))
            # Sentence completion at the edges dominates shape credits:
            # never prefer a tidier-length window that cuts the speaker
            # off over one that lets the sentence finish.
            nxt_unit = units[j + 1] if j + 1 < len(units) else None
            prev_unit = units[i - 1] if i > 0 else None
            score += 10.0 if _unit_ends_sentence(units[j], nxt_unit) \
                else -45.0
            score += 6.0 if _unit_starts_sentence(units[i], prev_unit) \
                else -30.0
            # Trailing units after an in-clip payoff that share nothing
            # with the peak topic read as drift even without a formal
            # topic boundary.
            for k in range(i, j):
                if unit_payoff[k] \
                        or set(_tokens(units[k].text)) & _LAUGHTER_WORDS:
                    score -= 5.0 * sum(
                        1 for u in units[k + 1:j + 1]
                        if not (_unit_content(u) & peak_content))
                    break
            if best is None or score > best[0]:
                best = (score, i, j)
    if best is None:
        return None
    _score, i, j = best
    start, end = units[i].start, units[j].end
    if i == seg_start and i > 0:
        start_reason = ("Started at the topic/setup boundary "
                        f"({peak - start:.0f}s before the peak)")
    elif _discourse_marker(units[i].text,
                           _STRONG_DISCOURSE + _WEAK_DISCOURSE) or \
            _phrase_hits(units[i].text.lower()[:80], _SETUP_MARKERS):
        start_reason = ("Started at the setup sentence "
                        f"({peak - start:.0f}s before the peak)")
    else:
        start_reason = ("Started at a complete sentence boundary "
                        f"({peak - start:.0f}s before the peak) so the "
                        "setup is included")
    if j + 1 < len(units) and (j + 1) in boundaries:
        end_reason = ("Ended when the topic completes, before "
                      f"off-topic drift ({boundaries[j + 1]})")
    elif _phrase_hits(units[j].text.lower(), _PAYOFF_MARKERS):
        end_reason = "Ended at the payoff sentence end"
    else:
        end_reason = "Ended at a complete sentence/topic boundary"
    return start, end, start_reason, end_reason


def refine_window(start: float, end: float, peak_time: float,
                  cues: Any, *, duration: Optional[float] = None,
                  min_seconds: float = 15.0,
                  max_seconds: float = 45.0,
                  hard_max_seconds: float = 120.0
                  ) -> Tuple[float, float, Dict[str, Any]]:
    """Refine a raw spike window into a hook-first clip window.

    Start moves to the sentence/cue boundary at or before the setup
    sentence containing (or just before) the peak, aiming 3-10s before
    the peak so the setup is included. End moves to the sentence/cue end
    at or after the payoff. Length is clamped to
    ``[min_seconds, max_seconds]`` where the available speech/duration
    allows it, and leading/trailing silence over ~1.2s at the edges is
    trimmed. The returned window always contains the peak
    (``start <= peak_time <= end``, peak clamped to ``duration``) --
    including for unpunctuated auto-captions, where one giant
    "sentence" spanning the whole VOD previously refined a peak at
    2000s to a 0-45s window that did not contain it at all.

    ``cues`` may be a cue sequence or :class:`PreparedCues`. Returns
    ``(refined_start, refined_end, info)``; info keys are
    ``original_start``, ``original_end``, ``refined_start``,
    ``refined_end``, ``start_reason``, ``end_reason``,
    ``trimmed_leading_silence``, ``trimmed_trailing_silence`` and
    ``contains_peak``, ``topic_label``, ``context_reason`` and
    ``context_score``.
    """
    original_start, original_end = float(start), float(end)
    peak = float(peak_time)
    max_seconds = max(1.0, float(max_seconds))
    hard_max_seconds = max(max_seconds, float(hard_max_seconds))
    min_seconds = max(0.0, min(float(min_seconds), max_seconds))
    lo_bound = 0.0
    hi_bound = float(duration) if duration is not None else None
    if hi_bound is not None:
        hi_bound = max(1.0, hi_bound)
        peak = min(max(peak, lo_bound), hi_bound)
    else:
        peak = max(lo_bound, peak)

    prepared = prepare_cues(cues)
    # Only speech near the peak can affect refinement; slicing by bisect
    # keeps a 2h transcript out of the per-candidate path.
    local_lo = min(original_start, peak) - max_seconds - 60.0
    local_hi = max(original_end, peak) + max_seconds + 60.0
    ordered = prepared.overlapping_spoken(local_lo, local_hi)
    sentences = prepared.sentences_overlapping(local_lo, local_hi)

    start_reason = "Kept original start (no sentence boundary nearby)"
    end_reason = "Kept original end (no sentence boundary nearby)"
    new_start = max(lo_bound, original_start)
    new_end = original_end
    if new_end <= new_start:
        new_end = new_start + min_seconds

    def _peak_anchored(reason: str) -> Tuple[float, float]:
        """Window around the peak on nearby cue boundaries if available."""
        boundary = _cue_boundary_before(ordered, peak - 2.0, peak - 15.0)
        anchored_start = boundary if boundary is not None else peak - 7.0
        anchored_start = max(lo_bound, min(anchored_start, peak))
        end_boundary = _cue_boundary_after(ordered, peak + 5.0, peak + 25.0)
        anchored_end = end_boundary if end_boundary is not None else peak + 13.0
        anchored_end = max(anchored_end, peak + 2.0)
        if anchored_end - anchored_start < min_seconds:
            anchored_end = anchored_start + min_seconds
        if anchored_end - anchored_start > max_seconds:
            anchored_end = anchored_start + max_seconds
            if anchored_end < peak:  # start was far before the peak
                anchored_start = max(lo_bound, peak - max_seconds / 3.0)
                anchored_end = anchored_start + max_seconds
        return anchored_start, anchored_end

    if sentences:
        containing = next(
            (s for s in sentences if s.start <= peak <= s.end), None)
        # A "sentence" far longer than a clip is unpunctuated
        # auto-caption run-on, not a setup/payoff unit: anchor on the
        # peak and nearby cue boundaries instead of its far-off edges.
        giant = containing is not None and (
            containing.end - containing.start > max_seconds * 1.5
            or containing.start < peak - max_seconds
            or containing.end > peak + max_seconds)
        chosen = None if giant else _choose_topic_window(
            sentences, peak, min_seconds, max_seconds)
        if giant:
            new_start, new_end = _peak_anchored("unpunctuated")
            start_reason = ("Unpunctuated/long sentence around the peak; "
                            "started at a cue boundary before the peak")
            end_reason = ("Unpunctuated/long sentence around the peak; "
                          "ended at a cue boundary after the peak")
        elif chosen is not None:
            # Topic-context window: setup boundary to topic completion,
            # trailing drift trimmed regardless of spike height there.
            new_start, new_end, start_reason, end_reason = chosen
            if new_end - peak < 5.0:
                # Peak landed in/near a pause and the topic window ended
                # before the payoff sentence that follows it (chat often
                # spikes just before the line lands). Extend through the
                # first complete sentence starting shortly after the
                # window, plus a short follow-on, within max length.
                following = [s for s in sentences
                             if s.start >= new_end - 0.05
                             and s.start - new_end <= 8.0]
                if following and following[0].end - new_start <= max_seconds:
                    new_end = following[0].end
                    end_reason = ("Extended end through the payoff sentence "
                                  "after the peak pause")
                    nxt = [s for s in sentences
                           if s.start >= new_end - 0.05
                           and s.start - new_end <= 2.0]
                    if nxt and nxt[0].end - new_end <= 6.0 and \
                            nxt[0].end - new_start <= max_seconds:
                        new_end = nxt[0].end
        else:
            before = [s for s in sentences if s.end <= peak]
            setup = containing or (before[-1] if before else None)
            if setup is None or setup.start > peak:
                # Speech only starts after the peak: there is no setup
                # sentence to move to without losing the peak.
                new_start = max(lo_bound, peak - 7.0)
                start_reason = ("No setup sentence before the peak; "
                                "started a few seconds before it")
            else:
                lead = peak - setup.start
                if 3.0 <= lead <= 12.0:
                    new_start = setup.start
                    start_reason = ("Moved start to the setup sentence "
                                    f"boundary ({lead:.0f}s before the peak)")
                elif lead < 3.0:
                    earlier = [s for s in sentences
                               if s.start < setup.start - 0.05]
                    if earlier and peak - earlier[-1].start <= 16.0:
                        new_start = earlier[-1].start
                        start_reason = ("Moved start back one sentence so "
                                        "the setup is included before the peak")
                    else:
                        boundary = _cue_boundary_before(
                            ordered, peak - 3.0, peak - 12.0)
                        if boundary is not None:
                            new_start = boundary
                            start_reason = ("Moved start to a cue boundary "
                                            "before the peak to include setup")
                        else:
                            new_start = setup.start
                            start_reason = ("Moved start to the setup "
                                            "sentence boundary")
                else:  # lead > 12: very long setup sentence
                    boundary = _cue_boundary_before(
                        ordered, peak - 3.0, peak - 12.0)
                    if boundary is not None and boundary > setup.start:
                        new_start = boundary
                        start_reason = ("Setup sentence is long; started at "
                                        "the cue boundary a few seconds "
                                        "before the peak")
                    else:
                        # Never jump to a far-off sentence start: that
                        # is how the peak fell out of the window.
                        new_start = max(lo_bound, peak - 7.0)
                        start_reason = ("Setup sentence starts too far "
                                        "before the peak; started a few "
                                        "seconds before the peak")

            # --- End: sentence end at/after the payoff. ---
            payoff = containing or next(
                (s for s in sentences if s.start >= peak), setup)
            if payoff is None:
                new_end = peak + 13.0
                end_reason = "No payoff sentence nearby; ended after the peak"
            elif payoff.end > peak + max_seconds:
                boundary = _cue_boundary_after(
                    ordered, peak + 5.0, peak + max_seconds)
                new_end = boundary if boundary is not None else peak + 13.0
                end_reason = ("Payoff sentence runs long; ended at a cue "
                                "boundary after the peak")
            else:
                new_end = max(payoff.end, peak + 2.0)
                end_reason = "Moved end to the payoff sentence end"
                if new_end - peak < 5.0:
                    following = [s for s in sentences
                                 if s.start >= payoff.end - 0.05]
                    if following and following[0].end - peak <= 22.0:
                        new_end = following[0].end
                        end_reason = ("Extended end through the reaction "
                                      "sentence after the payoff")

        # --- Length: grow to min_seconds with same-topic speech. ---
        # A topic-chosen window already weighed length against drift;
        # growing it here would re-add the drift it trimmed. The
        # fallback path grows only within the topic segment.
        topic_bounds = _topic_boundaries(sentences)
        if chosen is None and new_end - new_start < min_seconds:
            for idx, sentence in enumerate(sentences):
                if idx in topic_bounds and sentence.start >= new_end - 0.05:
                    break  # next speech is a new topic: do not drift
                if sentence.start >= new_end - 0.05 \
                        and sentence.end - new_start <= max_seconds \
                        and sentence.start - new_end <= 4.0:
                    new_end = sentence.end
                    end_reason = ("Extended end to the next sentence end "
                                  f"to reach a {min_seconds:.0f}s minimum")
                    if new_end - new_start >= min_seconds:
                        break
        if chosen is None and new_end - new_start < min_seconds:
            earlier = [(idx, s) for idx, s in enumerate(sentences)
                       if s.end <= new_start + 0.05]
            for idx, sentence in reversed(earlier):
                if (idx + 1) in topic_bounds:
                    break  # earlier speech is the previous topic
                if new_end - sentence.start <= max_seconds \
                        and new_start - sentence.end <= 4.0 \
                        and sentence.start <= peak:
                    new_start = sentence.start
                    start_reason = ("Moved start back a sentence to reach "
                                    f"a {min_seconds:.0f}s minimum")
                    if new_end - new_start >= min_seconds:
                        break
        if new_end - new_start < min_seconds:
            # Pad into silence only, never into the next topic's speech.
            next_speech = next(
                (s.start for s in sentences if s.start >= new_end - 0.05),
                None)
            pad_end = new_start + min_seconds
            if next_speech is not None:
                pad_end = min(pad_end, next_speech)
            if pad_end > new_end:
                new_end = pad_end
                end_reason = (f"Padded end into silence to the "
                              f"{min_seconds:.0f}s minimum")

        # --- Length: shrink to max_seconds on boundaries, keeping peak. ---
        if new_end - new_start > max_seconds:
            limit = new_start + max_seconds
            ends = [s.end for s in sentences
                    if peak + 2.0 <= s.end <= limit]
            if ends:
                new_end = max(ends)
                end_reason = (f"Trimmed end to a sentence end within the "
                              f"{max_seconds:.0f}s maximum")
        if new_end - new_start > max_seconds:
            limit = new_end - max_seconds
            starts = [s.start for s in sentences
                      if limit <= s.start <= peak - 2.0]
            if starts:
                new_start = min(starts)
                start_reason = (f"Trimmed start to a sentence boundary "
                                f"within the {max_seconds:.0f}s maximum")
        if new_end - new_start > max_seconds:
            # Hard trim around the peak, never from a far-off start.
            new_start = max(new_start, peak - max_seconds / 3.0)
            new_end = new_start + max_seconds
            if new_end < peak + 2.0:
                new_end = peak + 2.0
                new_start = new_end - max_seconds
            end_reason = f"Hard-trimmed to the {max_seconds:.0f}s maximum around the peak"

        # --- Trim edge silence (gaps over ~1.2s with no speech). ---
        inside = [c for c in ordered
                  if _cue_end(c) > new_start and _cue_start(c) < new_end]
        if inside:
            first_speech = min(_cue_start(c) for c in inside)
            last_speech = max(_cue_end(c) for c in inside)
            if first_speech - new_start > _SILENCE_GAP \
                    and first_speech - 0.3 <= peak:
                new_start = max(lo_bound, first_speech - 0.3)
                start_reason = "Trimmed leading silence to the first speech"
            if new_end - last_speech > _SILENCE_GAP \
                    and last_speech + 0.3 >= peak:
                new_end = last_speech + 0.3
                end_reason = "Trimmed trailing silence after the last speech"

        # --- Sentence completion at the edges (standing quality rule).
        # A clip must not cut while the speaker is still talking: if
        # the window ends inside a unit, or on a unit whose sentence
        # never finishes (no terminal punctuation, dangling word,
        # continuation next, no pause), extend through the following
        # units until one actually completes -- past the soft
        # max_seconds if needed, up to the hard 2-minute cap. If
        # completion is unreachable within the cap, trim back to the
        # last complete sentence end instead of cutting mid-thought.
        # The start gets the mirror treatment.
        def _inside_idx() -> List[int]:
            return [i for i, u in enumerate(sentences)
                    if u.end > new_start + 0.05
                    and u.start < new_end - 0.05]

        idxs = _inside_idx()
        if idxs:
            last_idx = idxs[-1]
            nxt = sentences[last_idx + 1] \
                if last_idx + 1 < len(sentences) else None
            ends_clean = new_end >= sentences[last_idx].end - 0.35 \
                and _unit_ends_sentence(sentences[last_idx], nxt)
            if not ends_clean:
                extended_end = None
                for k in range(last_idx, len(sentences)):
                    unit = sentences[k]
                    after = sentences[k + 1] \
                        if k + 1 < len(sentences) else None
                    if unit.end - new_start > hard_max_seconds:
                        break
                    if hi_bound is not None and unit.end > hi_bound:
                        break
                    if _unit_ends_sentence(unit, after):
                        extended_end = unit.end
                        break
                if extended_end is not None \
                        and extended_end > new_end - 0.35:
                    # Small tail into the following pause so the last
                    # word is not clipped by the cut itself.
                    after_end = next(
                        (u.start for u in sentences
                         if u.start >= extended_end - 0.05), None)
                    tail = 0.3
                    if after_end is not None:
                        tail = min(tail, max(
                            0.0, (after_end - extended_end) / 2.0))
                    new_end = extended_end + tail
                    end_reason = ("Extended end to sentence completion "
                                  "so the speaker finishes")
                else:
                    # Completion unreachable within the cap: end on the
                    # last complete sentence inside the window instead.
                    complete_ends = [
                        sentences[k].end for k in idxs
                        if sentences[k].end >= peak + 1.0
                        and _unit_ends_sentence(
                            sentences[k],
                            sentences[k + 1]
                            if k + 1 < len(sentences) else None)]
                    if complete_ends and max(complete_ends) < new_end:
                        new_end = max(complete_ends) + 0.3
                        end_reason = ("Trimmed end back to the last "
                                      "complete sentence")
        idxs = _inside_idx()
        if idxs:
            first_idx = idxs[0]
            prev = sentences[first_idx - 1] if first_idx > 0 else None
            starts_clean = new_start <= sentences[first_idx].start + 0.35 \
                and _unit_starts_sentence(sentences[first_idx], prev)
            if not starts_clean:
                extended_start = None
                for k in range(first_idx, -1, -1):
                    unit = sentences[k]
                    before = sentences[k - 1] if k > 0 else None
                    if new_end - unit.start > hard_max_seconds:
                        break
                    if _unit_starts_sentence(unit, before):
                        extended_start = unit.start
                        break
                if extended_start is not None \
                        and extended_start < new_start + 0.35:
                    new_start = max(lo_bound, extended_start - 0.15)
                    start_reason = ("Extended start back to the sentence "
                                    "beginning so the setup is complete")
    else:
        # No speech near the peak: clamp length around the peak.
        length = min(max(new_end - new_start, min_seconds), max_seconds)
        new_start = max(lo_bound, peak - length / 3.0)
        new_end = new_start + length
        start_reason = "No speech nearby; anchored the window on the peak"
        end_reason = "No speech nearby; anchored the window on the peak"

    # --- Bounds, peak containment and length invariants. ---
    new_start = max(lo_bound, new_start)
    if hi_bound is not None:
        new_end = min(new_end, hi_bound)
        new_start = min(new_start, max(lo_bound, hi_bound - 1.0))
    if not (new_start <= peak <= new_end):
        length = min(max(original_end - original_start, min_seconds),
                     max_seconds)
        new_start = max(lo_bound, peak - length / 3.0)
        new_end = new_start + length
        if hi_bound is not None and new_end > hi_bound:
            new_end = hi_bound
            new_start = max(lo_bound, new_end - length)
        start_reason = "Re-anchored the window on the peak"
        end_reason = "Re-anchored the window on the peak"
    if new_end - new_start > hard_max_seconds:
        # Only the hard cap may override sentence completion.
        new_start = max(lo_bound, min(new_start, peak))
        new_end = new_start + hard_max_seconds
        if new_end < peak:
            new_end = peak
            new_start = max(lo_bound, new_end - hard_max_seconds)
        if hi_bound is not None:
            new_end = min(new_end, hi_bound)
    # Minimum length where the VOD bounds allow it (silence trimming or
    # the duration bound may have shrunk the window below it). Pad into
    # silence/bounds only: padding into neighbouring speech would undo
    # the topic-boundary trim, and a clean topic that completes before
    # the minimum is left short for scoring to judge.
    if new_end - new_start < min_seconds:
        next_speech = next(
            (s.start for s in sentences if s.start >= new_end - 0.05),
            None)
        prev_speech_end = None
        for sentence in sentences:
            if sentence.end <= new_start + 0.05:
                prev_speech_end = sentence.end
        pad_end = new_start + min_seconds
        if next_speech is not None and sentences:
            pad_end = min(pad_end, next_speech)
        if hi_bound is not None:
            pad_end = min(pad_end, hi_bound)
        new_end = max(new_end, pad_end)
        if new_end - new_start < min_seconds:
            pad_start = new_end - min_seconds
            if prev_speech_end is not None and sentences:
                pad_start = max(pad_start, prev_speech_end)
            new_start = max(lo_bound, min(new_start, pad_start))
            if new_start > peak:  # shifting back must not lose the peak
                new_start = peak
    if new_end <= new_start:
        new_end = new_start + 1.0
        if hi_bound is not None and new_end > hi_bound:
            new_end = hi_bound
            new_start = max(lo_bound, new_end - 1.0)

    trimmed_leading = 0.0
    trimmed_trailing = 0.0
    if sentences and new_start > original_start:
        first = next((c for c in ordered if _cue_end(c) > original_start),
                     None)
        if first is not None and _cue_start(first) - original_start > _SILENCE_GAP:
            trimmed_leading = max(
                0.0, min(new_start, _cue_start(first)) - original_start)
    if sentences and new_end < original_end:
        last = None
        for cue in ordered:
            if _cue_start(cue) < original_end:
                last = cue
        if last is not None and original_end - _cue_end(last) > _SILENCE_GAP:
            trimmed_trailing = max(
                0.0, original_end - max(new_end, _cue_end(last)))

    final_context = _context_assessment(sentences, new_start, new_end)
    info = {
        "original_start": round(original_start, 3),
        "original_end": round(original_end, 3),
        "refined_start": round(new_start, 3),
        "refined_end": round(new_end, 3),
        "start_reason": start_reason,
        "end_reason": end_reason,
        "trimmed_leading_silence": round(trimmed_leading, 3),
        "trimmed_trailing_silence": round(trimmed_trailing, 3),
        "contains_peak": bool(new_start <= peak <= new_end),
        "starts_sentence_complete": not final_context.incomplete_start,
        "ends_sentence_complete": not final_context.incomplete_end,
        "topic_label": final_context.topic_label,
        "context_reason": final_context.reason,
        "context_score": round(final_context.score, 2),
    }
    return round(new_start, 3), round(new_end, 3), info


def _cue_boundary_before(cues: Sequence[Any], latest: float,
                         earliest: float) -> Optional[float]:
    """Cue start closest to latest-4s within [earliest, latest]."""
    candidates = [_cue_start(c) for c in cues if earliest <= _cue_start(c) <= latest]
    if not candidates:
        return None
    target = latest - 4.0
    return min(candidates, key=lambda t: abs(t - target))


def _cue_boundary_after(cues: Sequence[Any], earliest: float,
                        latest: float) -> Optional[float]:
    """Cue end closest to earliest+8s within [earliest, latest]."""
    candidates = [_cue_end(c) for c in cues
                  if earliest <= _cue_end(c) <= latest]
    if not candidates:
        return None
    target = earliest + 8.0
    return min(candidates, key=lambda t: abs(t - target))


# ---------------------------------------------------------------------------
# propose_transcript_windows
# ---------------------------------------------------------------------------

def _anchor_interest(cue: Any) -> float:
    """Semantic interest of a single cue, for anchoring proposals."""
    spoken = _spoken_text(_cue_text(cue))
    if not spoken:
        return 0.0
    f = _features(spoken, _markers(_cue_text(cue)))
    if f.production_occurrences:
        return -10.0 * f.production_occurrences
    score = 11.0 * len(f.hook_hits)
    score += 8.0 * f.questions + 5.0 * f.exclamations
    score += 10.0 if f.laughter else 0.0
    score += 10.0 if f.money_or_number else 0.0
    score += 6.0 * len(f.surprise_hits)
    score += 4.0 * len(f.named_entities)
    score += 6.0 if f.first_person_story else 0.0
    if len(f.tokens) >= 8 and f.unique_ratio >= 0.7:
        score += 3.0
    if f.filler_ratio > 0.35:
        score -= 8.0
    return score


def propose_transcript_windows(cues: Any, *,
                               duration: Optional[float] = None,
                               max_candidates: int = 40) -> List[Dict[str, Any]]:
    """Propose candidate windows anchored on interesting speech.

    Each semantically interesting cue (hook phrase, question, laughter,
    money/number, conflict/surprise, named person, first-person story)
    anchors a window that is then hook-first refined to 15-45s. Windows
    are returned best-first by internal semantic/retention score and
    deduped: no two returned windows have peaks within 20s of each other,
    heavily overlap (IoU >= 0.3), or near-contain each other (overlap
    >= 50% of the shorter window). Production-talk cues never anchor a
    proposal. Empty (or speech-free) cues return ``[]``.

    Performance on long transcripts: cues are deduped/indexed once
    (:class:`PreparedCues`), anchors are bucketed to the most
    interesting cue per 10s (proposals dedupe peaks <20s apart anyway),
    at most ``max(120, 6 * max_candidates)`` bucket winners are fully
    refined/scored, and each of those touches only a bisect slice of
    nearby cues. A synthetic 2h transcript with an interesting cue every
    3s previously took >2 minutes; it now completes in seconds.

    Each result is ``{"start", "end", "peak_time", "transcript",
    "topic_label", "context_reason", "context_score"}`` with times in
    source-VOD seconds and the deduped spoken transcript of the window.
    """
    if max_candidates <= 0:
        return []
    prepared = prepare_cues(cues)
    if not prepared or not prepared.has_speech:
        return []

    # Bucket anchors: best-interest cue per 10s bucket.
    buckets: Dict[int, Tuple[float, Any]] = {}
    for cue, spoken in zip(prepared.cues, prepared.spoken):
        if not spoken:
            continue
        interest = _anchor_interest(cue)
        if interest < 6.0:
            continue
        bucket = int(_cue_start(cue) // 10.0)
        if bucket not in buckets or interest > buckets[bucket][0]:
            buckets[bucket] = (interest, cue)
    anchors = sorted(buckets.values(),
                     key=lambda item: (-item[0], _cue_start(item[1])))
    anchors = anchors[:max(120, 6 * int(max_candidates))]

    proposals: List[Tuple[float, Dict[str, Any]]] = []
    for interest, cue in anchors:
        peak = _cue_start(cue) + min(1.0, max(0.0, _cue_end(cue)
                                               - _cue_start(cue)) / 2.0)
        start, end, _info = refine_window(
            peak - 8.0, peak + 18.0, peak, prepared, duration=duration)
        if not (start <= peak <= end):
            continue
        scored = score_candidate(
            start=start, end=end, peak_time=peak, cues=prepared, tier=3)
        if scored.word_count < _MIN_WORDS:
            continue
        # Anchor interest breaks the dilution of a long window; topic
        # context ranks complete setup-to-payoff windows above equally
        # interesting mid-topic fragments.
        rank = scored.total + min(15.0, interest * 0.4) \
            + 0.25 * scored.semantic + 0.15 * scored.context_score
        proposals.append((rank, {
            "start": round(start, 3),
            "end": round(end, 3),
            "peak_time": round(peak, 3),
            "transcript": _transcript_of(
                _window_cues(prepared, start, end)),
            "topic_label": scored.topic_label,
            "context_reason": scored.context_reason,
            "context_score": round(scored.context_score, 2),
        }))

    proposals.sort(key=lambda item: (-item[0], item[1]["peak_time"]))
    accepted: List[Dict[str, Any]] = []
    for _rank, proposal in proposals:
        duplicate = False
        for kept in accepted:
            if abs(proposal["peak_time"] - kept["peak_time"]) < 20.0:
                duplicate = True
                break
            overlap = max(0.0, min(proposal["end"], kept["end"])
                          - max(proposal["start"], kept["start"]))
            union = max(proposal["end"], kept["end"]) \
                - min(proposal["start"], kept["start"])
            shorter = min(proposal["end"] - proposal["start"],
                          kept["end"] - kept["start"])
            if (union > 0 and overlap / union >= 0.3) or (
                    shorter > 0 and overlap / shorter >= 0.5):
                duplicate = True
                break
        if not duplicate:
            accepted.append(proposal)
            if len(accepted) >= max_candidates:
                break
    return accepted
