"""
turn.py — whose turn is it?

Turn-taking decides how a voice conversation feels more than anything the avatar
draws: answer too early and it interrupts, too late and it feels slow, and if it
cannot be interrupted it feels like a recording.

TurnDetector watches the microphone and reports:

    speech_start   the user started talking
    pause          a short gap inside their speech (a good moment to nod)
    speech_end     they finished — carries the whole utterance
    
While the avatar is speaking the session raises `start_ms` (so a cough or the
avatar's own voice leaking into the mic does not count) and treats speech_start
as a barge-in.

Voice activity is energy against an adaptive noise floor — no model, a few
microseconds per chunk. `end_of_turn` is the hook for a learned detector: called
at each pause with the utterance so far, it returns the probability that the
user is done, and that moves the wait between `min_end_ms` and `max_end_ms`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .contract import SAMPLE_RATE

FRAME_MS = 20
_FRAME = SAMPLE_RATE * FRAME_MS // 1000   # 320 samples


@dataclass
class TurnEvent:
    kind: str                       # speech_start | pause | speech_end
    audio: "object" = None          # speech_end: the utterance (float32, 16 kHz)
    ms: int = 0                     # speech_end: its length; pause: silence so far


@dataclass
class TurnConfig:
    start_ms: int = 120             # voiced this long → the user is speaking
    pause_ms: int = 260             # silent this long inside speech → "pause"
    end_ms: int = 640               # silent this long → the turn is over
    min_end_ms: int = 320           # with end_of_turn: fastest / slowest hand-over
    max_end_ms: int = 1400
    preroll_ms: int = 240           # audio kept from before speech_start (word onsets)
    margin_db: float = 9.0          # speech must be this far above the noise floor
    min_db: float = -50.0           # …and above this absolute level
    max_utterance_s: float = 30.0


class TurnDetector:
    def __init__(self, config: Optional[TurnConfig] = None,
                 end_of_turn: Optional[Callable[["object"], float]] = None) -> None:
        import numpy as np

        self._np = np
        self.cfg = config or TurnConfig()
        self.end_of_turn = end_of_turn
        self.start_ms = self.cfg.start_ms          # the session raises this while the avatar speaks
        self._rest = np.zeros(0, np.float32)
        self._noise_db = -60.0
        self._voiced_ms = 0
        self._silent_ms = 0
        self._in_speech = False
        self._paused = False
        self._end_ms = self.cfg.end_ms
        self._utt: List["object"] = []
        self._pre: List["object"] = []

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        self._voiced_ms = self._silent_ms = 0
        self._in_speech = self._paused = False
        self._utt, self._pre = [], []

    def _is_voiced(self, frame) -> bool:
        np, c = self._np, self.cfg
        db = 20.0 * np.log10(float(np.sqrt(np.mean(frame ** 2))) + 1e-9)
        voiced = db > max(c.min_db, self._noise_db + c.margin_db)
        if not voiced:      # track the floor: fall quickly, rise slowly
            self._noise_db += (db - self._noise_db) * (0.20 if db < self._noise_db else 0.02)
            self._noise_db = max(-80.0, self._noise_db)
        return voiced

    def push(self, pcm16k) -> List[TurnEvent]:
        """Feed microphone audio (any length); get the events it caused."""
        np, c = self._np, self.cfg
        events: List[TurnEvent] = []
        data = np.concatenate([self._rest, np.asarray(pcm16k, np.float32).ravel()])
        n = len(data) // _FRAME
        self._rest = data[n * _FRAME:]
        for k in range(n):
            frame = data[k * _FRAME:(k + 1) * _FRAME]
            voiced = self._is_voiced(frame)

            if not self._in_speech:
                self._pre.append(frame)
                keep = max(1, (c.preroll_ms + self.start_ms) // FRAME_MS)
                self._pre = self._pre[-keep:]
                self._voiced_ms = self._voiced_ms + FRAME_MS if voiced else 0
                if self._voiced_ms >= self.start_ms:
                    self._in_speech, self._paused = True, False
                    self._silent_ms, self._end_ms = 0, c.end_ms
                    self._utt, self._pre = list(self._pre), []
                    events.append(TurnEvent("speech_start"))
                continue

            self._utt.append(frame)
            if voiced:
                self._silent_ms, self._paused = 0, False
            else:
                self._silent_ms += FRAME_MS
                if not self._paused and self._silent_ms >= c.pause_ms:
                    self._paused = True
                    events.append(TurnEvent("pause", ms=self._silent_ms))
                    if self.end_of_turn is not None:
                        try:
                            p = float(self.end_of_turn(np.concatenate(self._utt)))
                            p = min(1.0, max(0.0, p))
                            self._end_ms = int(c.max_end_ms + (c.min_end_ms - c.max_end_ms) * p)
                        except Exception:
                            self._end_ms = c.end_ms
            too_long = len(self._utt) * FRAME_MS >= c.max_utterance_s * 1000
            if self._silent_ms >= self._end_ms or too_long:
                audio = np.concatenate(self._utt)
                tail = min(len(audio) - 1, max(0, self._silent_ms - 200) * SAMPLE_RATE // 1000)
                if tail > 0:                      # drop the trailing silence, keep 200 ms
                    audio = audio[:len(audio) - tail]
                events.append(TurnEvent("speech_end", audio=audio, ms=len(audio) * 1000 // SAMPLE_RATE))
                self.reset()
        return events
