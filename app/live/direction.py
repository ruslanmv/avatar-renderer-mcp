"""
direction.py — what the face should do while it says a sentence.

Motion that ignores the words is what makes an avatar read as an animated
photograph: a head that sways on a timer, a smile that never changes. People
move *because of* what they are saying — a nod on "yes", a small shake on "no",
raised brows and a tilt at the end of a question, a dip of the head on the
stressed word, a blink at the end of the thought, a face that drops its smile to
say "I'm sorry".

`direct(text, voice)` turns one sentence and its audio into a Direction:

    emotion + intensity   the tone held for the sentence
    cues                  timed gestures: nod, beat, shake, tilt, brow, blink

It is engine-neutral. Presence (app/live/presence.py) performs it on a still
portrait today. A generative engine receives the same Direction in `feed()` and
maps it onto its own controls — Ditto, for example, takes an emotion label and
gaze/pose offsets per frame.

Where the tone comes from, in order:
  1. a tag the language model writes at the start of the sentence — "[warm]",
     "[sorry]" … (the system prompt asks for it; it is never spoken). The model
     knows what it means to say; this works in any language and costs a token.
  2. otherwise punctuation and a small English word list. Crude, but it is the
     difference between some reaction and none when the model sends no tag.

Where the timing comes from: word boundaries from the voice service when it has
them, otherwise the words are spread over the voiced part of the audio by
length. Stress is the loudness peak inside a content word.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence, Tuple

EMOTIONS = ("neutral", "warm", "happy", "excited", "curious", "concerned", "sorry", "serious")

# Expression targets per tone, in Presence's units (see PresenceConfig):
#   smile  -1 … 1   mouth corners down / up        brow  -1 … 1  lowered / raised
#   lids    0 … 1   upper lids lowered             tilt  -1 … 1  head roll
#   dip     0 … 1   head lowered                   gain          size of gestures
TARGETS = {
    "neutral":   dict(smile=0.00, brow=0.00, lids=0.00, tilt=0.0, dip=0.0, gain=1.00),
    "warm":      dict(smile=0.45, brow=0.10, lids=0.10, tilt=0.0, dip=0.0, gain=1.00),
    "happy":     dict(smile=0.80, brow=0.20, lids=0.18, tilt=0.0, dip=0.0, gain=1.15),
    "excited":   dict(smile=0.60, brow=0.60, lids=0.00, tilt=0.0, dip=0.0, gain=1.35),
    "curious":   dict(smile=0.10, brow=0.50, lids=0.00, tilt=0.6, dip=0.0, gain=1.00),
    "concerned": dict(smile=-0.35, brow=-0.30, lids=0.08, tilt=-0.5, dip=0.3, gain=0.80),
    "sorry":     dict(smile=-0.45, brow=-0.20, lids=0.12, tilt=-0.6, dip=0.6, gain=0.70),
    "serious":   dict(smile=-0.30, brow=-0.35, lids=0.05, tilt=0.0, dip=0.0, gain=0.85),
}

TAG_PROMPT = (
    " Start every sentence with one tag for the look on your face while you say it: "
    + " ".join(f"[{e}]" for e in EMOTIONS)
    + ". The tag is never read aloud. Choose it from what the sentence means."
)

_TAG = re.compile(r"\[\s*([A-Za-z]+)\s*\]")
_WORD = re.compile(r"[^\W\d_][\w'’-]*", re.UNICODE)

_AFFIRM = {"yes", "yeah", "yep", "sure", "absolutely", "exactly", "right", "correct", "certainly",
           "definitely", "okay", "ok", "indeed", "agreed"}
_AFFIRM_PHRASES = ("of course", "got it", "no problem", "no worries", "that's right", "you're right")
_NEGATE = {"no", "not", "never", "cannot", "can't", "won't", "don't", "doesn't", "isn't", "aren't",
           "nothing", "neither", "nor", "nope"}
_POSITIVE = {"great", "glad", "happy", "love", "wonderful", "welcome", "thanks", "thank", "perfect",
             "congratulations", "excellent", "nice", "pleasure", "awesome", "fantastic", "enjoy",
             "delighted", "good", "amazing", "brilliant"}
_GREETING = {"hi", "hello", "hey", "welcome", "morning", "afternoon", "evening"}
_NEGATIVE = {"unfortunately", "afraid", "problem", "issue", "error", "failed", "fail", "wrong", "worry",
             "worried", "sad", "difficult", "bad", "lost", "broken", "trouble", "serious", "risk"}
_APOLOGY = {"sorry", "apologize", "apologise", "apologies", "regret"}
_FUNCTION = {"the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "is",
             "are", "was", "were", "be", "it", "this", "that", "i", "you", "we", "they", "he", "she",
             "can", "will", "would", "could", "do", "does", "have", "has", "as", "if", "so", "my",
             "your", "our", "me", "what", "how", "get", "like"}


@dataclass
class Cue:
    kind: str            # nod | beat | shake | tilt | brow | blink
    at: float            # seconds from the first audio sample of the sentence
    dur: float = 0.4
    amount: float = 1.0


@dataclass
class Direction:
    text: str
    emotion: str = "neutral"
    intensity: float = 0.7
    act: str = "statement"            # statement | question | exclaim
    duration: float = 0.0             # seconds of audio
    cues: List[Cue] = field(default_factory=list)
    source: str = "rules"             # tag (from the model) | rules (inferred here)

    def as_dict(self) -> dict:
        return asdict(self)


def split_tag(sentence: str) -> Tuple[Optional[str], str]:
    """("warm", "Sure.") from "[warm] Sure." — unknown or missing tag gives None.
    Every bracketed tag is removed from the text, so none is ever spoken."""
    found = [m.group(1).lower() for m in _TAG.finditer(sentence)]
    clean = re.sub(r"\s{2,}", " ", _TAG.sub(" ", sentence)).strip()
    emotion = next((f for f in found if f in EMOTIONS), None)
    return emotion, clean


def _infer(words: Sequence[str], text: str, act: str) -> Tuple[str, float]:
    w = set(words)
    low = text.lower()
    positive = len(w & _POSITIVE) + (1 if w & _GREETING and words and words[0] in _GREETING else 0)
    if w & _APOLOGY:
        return "sorry", 0.8
    if w & _NEGATIVE:
        return "concerned", 0.7
    if act == "question":
        return "curious", 0.7
    if act == "exclaim" and positive:
        return ("excited" if positive > 1 else "happy"), 0.9
    if positive or any(p in low for p in _AFFIRM_PHRASES):
        return "warm", 0.7
    if act == "exclaim":
        return "excited", 0.6
    return "neutral", 0.5


def _envelope(voice, rate: int, hop_s: float = 0.02):
    """Loudness per 20 ms, lightly smoothed. None without numpy/audio."""
    if voice is None or not len(voice):
        return None
    import numpy as np

    hop = max(1, int(rate * hop_s))
    n = len(voice) // hop
    if n < 3:
        return None
    env = np.sqrt((np.asarray(voice[:n * hop], np.float32).reshape(n, hop) ** 2).mean(axis=1))
    return np.convolve(env, [0.25, 0.5, 0.25], mode="same")


def _word_times(tokens: Sequence[str], duration: float, env, hop_s: float,
                timed: Optional[Sequence[Tuple[float, float, str]]]) -> List[Tuple[float, float]]:
    """(start, end) per token."""
    if timed:
        spans = [(float(a), float(a) + max(0.04, float(d))) for a, d, _ in timed]
        if len(spans) == len(tokens):
            return spans
        # The service tokenises differently (numbers, hyphens): map by position.
        return [spans[min(len(spans) - 1, int(i * len(spans) / max(1, len(tokens))))] for i in range(len(tokens))]
    start, end = 0.0, duration
    if env is not None and float(env.max()) > 0:
        loud = [i for i, v in enumerate(env) if v > 0.12 * float(env.max())]
        if loud:
            start, end = loud[0] * hop_s, (loud[-1] + 1) * hop_s
    weights = [len(t) + 1.5 for t in tokens]
    total, t, out = sum(weights) or 1.0, start, []
    for wgt in weights:
        d = (end - start) * wgt / total
        out.append((t, t + d))
        t += d
    return out


def direct(text: str, voice=None, rate: int = 24000,
           words: Optional[Sequence[Tuple[float, float, str]]] = None,
           emotion: Optional[str] = None, intensity: Optional[float] = None) -> Direction:
    """Plan the performance of one sentence.

    text    the sentence (a leading "[tag]" is honoured and removed)
    voice   its audio, float32 mono at `rate` — used for length and stress
    words   optional (start_s, duration_s, word) from the voice service
    """
    tagged, clean = split_tag(text)
    emotion = emotion if emotion in EMOTIONS else tagged
    tokens = [m.group(0) for m in _WORD.finditer(clean)]
    lower = [t.lower().replace("’", "'") for t in tokens]
    stripped = clean.rstrip("\"')] ")
    act = "question" if stripped.endswith("?") else "exclaim" if stripped.endswith("!") else "statement"

    source = "tag"
    if emotion is None:
        source = "rules"
        emotion, guessed = _infer(lower, clean, act)
        intensity = guessed if intensity is None else intensity
    elif intensity is None:
        intensity = 1.0 if act == "exclaim" else 0.85

    hop_s = 0.02
    env = _envelope(voice, rate, hop_s)
    duration = (len(voice) / float(rate)) if voice is not None and len(voice) else max(0.4, len(clean) / 14.0)
    d = Direction(clean, emotion, float(intensity), act, round(duration, 3), [], source)
    if not tokens:
        return d
    spans = _word_times(tokens, duration, env, hop_s, words)
    peak_all = float(env.max()) if env is not None and float(env.max()) > 0 else 0.0

    def stress(i: int) -> Tuple[float, float]:
        """(time of the loudest moment in word i, loudness 0…1)."""
        a, b = spans[i]
        if not peak_all:
            return (a + b) / 2.0, 0.6
        i0, i1 = int(a / hop_s), max(int(a / hop_s) + 1, int(math.ceil(b / hop_s)))
        seg = env[i0:i1]
        if not len(seg):
            return (a + b) / 2.0, 0.0
        k = int(seg.argmax())
        return (i0 + k) * hop_s, float(seg[k]) / peak_all

    cues: List[Cue] = []
    busy: List[Tuple[float, float]] = []      # head gestures must not overlap

    def free(a: float, b: float) -> bool:
        return all(b <= x or a >= y for x, y in busy)

    def add(kind: str, at: float, dur: float, amount: float, head: bool = True) -> bool:
        at = max(0.0, at)
        if head and not free(at, at + dur):
            return False
        cues.append(Cue(kind, round(at, 3), round(dur, 3), round(amount, 2)))
        if head:
            busy.append((at, at + dur))
        return True

    low_text = " " + " ".join(lower) + " "
    affirm_phrase = next((p for p in _AFFIRM_PHRASES if f" {p} " in low_text), None)
    negated = False
    for i, w in enumerate(lower):
        a, _ = spans[i]
        if (w in _AFFIRM and i < 3) or (affirm_phrase and affirm_phrase.split()[0] == w and i < 3):
            add("nod", a - 0.05, 0.6, 0.85)                       # "Yes." — the head agrees
        elif w in _NEGATE and not negated and not affirm_phrase:
            negated = add("shake", a - 0.12, 0.85, 0.7)           # "…not…" — a small shake

    # Beats: the head dips on the stressed syllable of the words that carry the sentence.
    scored = []
    for i, w in enumerate(lower):
        t, e = stress(i)
        content = w not in _FUNCTION and len(w) > 2
        score = e * (1.0 if content else 0.45)
        if score >= 0.5:
            scored.append((score, t, i))
    limit = max(1, int(round(duration / 1.5)))
    strongest, taken = None, []
    for score, t, i in sorted(scored, reverse=True):
        if len(taken) >= limit or any(abs(t - u) < 0.9 for u in taken):
            continue
        if add("beat", t - 0.14, 0.36, 0.5 + 0.5 * min(1.0, score)):   # the dip bottoms out on the vowel
            taken.append(t)
            strongest = t if strongest is None else strongest
    # A late stress accent would double the question's held brow raise.
    overlaps_question = act == "question" and strongest is not None and max(0.0, strongest - 0.18) + 0.55 > duration - 0.7
    if strongest is not None and not overlaps_question and emotion not in ("concerned", "sorry", "serious"):
        add("brow", strongest - 0.18, 0.55, 0.9 if act == "exclaim" else 0.5, head=False)

    if act == "question":
        # The end of a question: brows go up, the head tilts, and both are held
        # a moment past the last word — the look of waiting for the answer.
        # Presence already adds the sustained expression (half strength for roll).
        tone = TARGETS[emotion]
        strength = max(0.0, min(1.0, d.intensity))
        add("brow", duration - 0.7, 1.3, 0.8 - strength * max(0.0, tone["brow"]), head=False)
        add("tilt", duration - 0.9, 1.7, 0.8 - strength * 0.5 * max(0.0, tone["tilt"]), head=False)
    cues.append(Cue("blink", round(duration + 0.08, 3), 0.2, 1.0))     # people blink as a thought ends
    d.cues = sorted(cues, key=lambda c: c.at)
    return d
