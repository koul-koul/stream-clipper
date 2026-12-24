"""Instagram post caption + hook generation for cut clips.

Inspired by the principles in postzen-dev/instagram-agent-skill (MIT):
ig-reel (hooks scored against proven formulas), ig-caption (ready-to-post
caption, first 125 chars carry the hook), ig-human (strip AI-sounding
phrasing before anything goes out). The templates and scoring here are
original, written for Stream Clipper; no code or formula list was copied,
and nothing here talks to PostZen or any external API. Generation is
local, deterministic and key-free: it works from what the clipper already
measured (transcript excerpt, chat samples, tier/signals, spike size,
timestamp, source title/streamer when available) and never invents events
that are not in that data. Output is a draft for review; publishing stays
dry-run in the UI and manual/CLI elsewhere.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

__all__ = ["generate_post_caption", "humanize", "format_timestamp"]

# Stock AI/hype phrasing the humanizer removes or rewrites (ig-human spirit).
_AI_PHRASES = [
    (r"\bin this (?:video|clip|reel),?\s*", ""),
    (r"\bwatch (?:as|how)\s+", ""),
    (r"\byou won'?t believe (?:what happened(?: next)?|this)\b\.?", ""),
    (r"\bwait for it\b\.?", ""),
    (r"\bthe moment (?:that )?broke the internet\b", "the moment"),
    (r"\babsolute(?:ly)? (?:insane|crazy|wild|chaos|madness)\b", "chaos"),
    (r"\binsane\b", "wild"),
    (r"\bmind[- ]blowing\b", "wild"),
    (r"\bgame[- ]changer\b", "big moment"),
    (r"\bdelve into\b", "get into"),
    (r"\bdive into\b", "get into"),
    (r"\bcheck out\b", "watch"),
    (r"\bdon'?t forget to (?:like|follow|subscribe)[^.!\n]*[.!]?", ""),
    (r"\blike (?:and|&) (?:follow|subscribe)[^.!\n]*[.!]?", ""),
    (r"\bSMASH that\b", "hit"),
    (r"\bviral\b", "big"),
    (r"\bepic\b", "big"),
    (r"\blegendary\b", "big"),
    (r"\bunbelievable\b", "wild"),
]

_FILLER_WORDS = {
    "um", "uh", "erm", "like", "you know", "i mean", "basically",
    "actually", "literally", "just", "really", "very", "so",
}


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds or 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def humanize(text: str) -> str:
    """Strip stock AI phrasing, em-dash overuse and generic hype.

    Deterministic and conservative: it rewrites known tells, collapses
    repeated punctuation/whitespace, and leaves real wording alone.
    """
    if not text:
        return ""
    out = str(text)
    for pattern, repl in _AI_PHRASES:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    # Em dashes: keep at most one per line; the rest become commas.
    lines = []
    for line in out.split("\n"):
        parts = re.split(r"\s*[—–]\s*", line)
        if len(parts) > 2:
            line = parts[0] + " — " + ", ".join(p.strip() for p in parts[1:] if p.strip())
        elif len(parts) == 2:
            line = parts[0].rstrip() + " — " + parts[1].lstrip()
        lines.append(line)
    out = "\n".join(lines)
    out = re.sub(r"!{2,}", "!", out)
    out = re.sub(r"\?{2,}", "?", out)
    out = re.sub(r"\.{3,}", "…", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([,.!?])", r"\1", out)
    out = re.sub(r"^\s*[,;:]+\s*", "", out, flags=re.MULTILINE)
    # Capitalise sentence starts after removals may have orphaned lowercase.
    out = re.sub(r"(^|[.!?]\s+)([a-z])",
                 lambda m: m.group(1) + m.group(2).upper(), out)
    return out.strip()


def _clean_quote(text: str, max_words: int = 12) -> str:
    """Short, quotable excerpt from transcript/chat text."""
    text = re.sub(r"\[[^\]]*\]", " ", str(text or ""))       # [music], [laughter]
    text = re.sub(r"\s+", " ", text).strip(" \"'“”")
    text = re.sub(r"\b(\w+)( \1\b)+", r"\1", text, flags=re.IGNORECASE)
    words = [w for w in text.split() if w.lower().strip(".,!?") not in _FILLER_WORDS]
    quote = " ".join(words[:max_words]).strip(" ,;:")
    return quote


def _best_quote(transcript: str, sample_messages: Sequence[str]) -> str:
    """Prefer a punchy spoken line; fall back to a real chat message."""
    sentences = [s.strip() for s in re.split(r"[.!?\n]+", transcript or "") if s.strip()]
    scored = []
    for s in sentences:
        q = _clean_quote(s)
        n = len(q.split())
        if 3 <= n <= 14:
            # Short, exclamatory, second-person lines hook best.
            score = 10 - abs(n - 7)
            if "!" in s or "?" in s:
                score += 2
            if re.search(r"\b(you|we|i|no|wait|stop|look|what|why|how)\b", q, re.I):
                score += 2
            scored.append((score, q))
    if scored:
        return max(scored)[1]
    for msg in sample_messages or []:
        q = _clean_quote(str(msg), max_words=8)
        if len(q.split()) >= 2 and not re.fullmatch(r"[\W_]+", q):
            return q
    return ""


def _hashtags(streamer: str, platform: str, signals: Sequence[str],
              default_hashtags: str) -> List[str]:
    tags: List[str] = []

    def add(tag: str) -> None:
        tag = re.sub(r"[^A-Za-z0-9]", "", tag or "")
        if tag and f"#{tag.lower()}" not in [t.lower() for t in tags]:
            tags.append(f"#{tag}")

    for raw in (default_hashtags or "").split():
        add(raw)
    if streamer:
        add(streamer)
    if platform:
        add(platform)
    add("streamclips")
    add("clips")
    if "chat" in signals:
        add("chatwentwild")
    add("reels")
    return tags[:8]


def _long_paragraph(transcript: str, who: str, signals: Sequence[str],
                    sample_messages: Sequence[str]) -> str:
    """One long paragraph about the clip, from its own transcript.

    Setup -> build -> payoff in the streamer's own words where the
    transcript allows; streamer credited in prose; chat reaction in
    words, never stats. Falls back to an honest short paragraph when
    there is no usable transcript.
    """
    clean = re.sub(r"\[[^\]]*\]", " ", transcript or "")
    clean = re.sub(r"\s+", " ", clean).strip()
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", clean)
                 if len(x.split()) >= 3]
    credit = f"{who} " if who else "The streamer "
    if sentences:
        body = " ".join(sentences)
        words = body.split()
        if len(words) > 110:
            body = " ".join(words[:110]).rstrip(",;:") + "…"
        if not body.endswith((".", "!", "?", "…")):
            body += "."
        opening = (f"This is the part of the stream where "
                   f"{who or 'the streamer'} gets into it properly. ")
        closing = ""
        if "chat" in signals:
            closing = (" Chat was moving fast through the whole thing, "
                       "which tells you how it landed live.")
        return humanize(opening + body + closing)
    chat_note = (" Chat was flying while it happened."
                 if "chat" in signals else "")
    return humanize(
        f"{credit}hits the moment this clip is built around, and the "
        f"reaction is the whole point -- it builds, it lands, and it "
        f"does not need any extra context to work.{chat_note} "
        f"Full stream credit to {who or 'the streamer'}.")



def generate_post_caption(
    *,
    transcript: str = "",
    sample_messages: Optional[Sequence[str]] = None,
    tier: Optional[int] = None,
    signals: Optional[Sequence[str]] = None,
    multiplier: Optional[float] = None,
    peak_time: float = 0.0,
    source_title: str = "",
    streamer: str = "",
    platform: str = "",
    default_hashtags: str = "#clips #highlights",
    hook_text: str = "",
    topic_label: str = "",
) -> Dict[str, Any]:
    """Return {hooks, caption, hashtags, transcript_excerpt, generated_from}.

    Caption format (Tanishq, 2026-12-23): first line is only the clip's
    context/hook line, then a blank line, then one long paragraph about
    the clip -- setup, what happens, payoff, streamer credited
    naturally -- then a few hashtags. No stream title, no peak time,
    no chat-spike stats, no template filler. The paragraph is
    built from the actual transcript so it describes this clip, not a
    generic moment. Nothing is posted anywhere.
    """
    # Volume is not a signal (2026-12-24): strip it from legacy input.
    signals = [s for s in (signals or []) if s != "volume"]
    if not signals:
        signals = ["chat"] if tier == 1 else []
    if tier is None:
        tier = 1 if "chat" in signals else 2
    timestamp = format_timestamp(peak_time)
    who = (streamer or "").strip()
    title = re.sub(r"\s+", " ", (source_title or "")).strip()
    quote = _best_quote(transcript or "", sample_messages or [])
    mult = f"{float(multiplier):.1f}x" if multiplier else None

    # Hook/context line: retention hook wins, then topic, then quote.
    context_line = humanize(" ".join(str(hook_text or "").split()))
    if not context_line and topic_label:
        context_line = humanize(str(topic_label).strip())
    if not context_line and quote:
        context_line = f"“{quote}”"
    if not context_line:
        context_line = (f"{who} losing it on stream" if who
                        else "The moment everyone reacted to")

    hooks: List[Dict[str, Any]] = [
        {"text": context_line, "formula": "context", "score": 92}]
    if quote and quote.lower() not in context_line.lower():
        hooks.append({"text": f"“{quote}”", "formula": "quote", "score": 85})
    if topic_label and str(topic_label).lower() not in context_line.lower():
        hooks.append({"text": humanize(str(topic_label)),
                      "formula": "topic", "score": 80})
    seen, ranked = set(), []
    for hook in sorted(hooks, key=lambda h: -h["score"]):
        text = humanize(hook["text"])
        if text and text.lower() not in seen:
            seen.add(text.lower())
            ranked.append({**hook, "text": text})
        if len(ranked) == 3:
            break

    hashtags = _hashtags(who, platform, signals, default_hashtags)[:5]
    paragraph = _long_paragraph(transcript or "", who, signals,
                                sample_messages or [])
    caption = humanize(
        ranked[0]["text"] + "\n\n" + paragraph
        + "\n\n" + " ".join(hashtags))

    return {
        "hooks": ranked,
        "caption": caption,
        "hashtags": hashtags,
        "transcript_excerpt": _clean_quote(transcript or "", max_words=40),
        "generated_from": "transcript" if quote and transcript else
                          "chat" if quote else "signals",
    }
