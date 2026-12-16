"""
session.py — one conversation: microphone in, talking avatar out.

    mic ──► TurnDetector ──► ASR ──► LLM ──► (sentence by sentence) TTS ──► avatar.feed
                                                                              │
    out ◄── avatar.present ◄── frame queue ◄──────────────────────────────────┘

`step(mic_chunk)` is the whole interface. The caller hands in whatever
microphone audio arrived (the browser sends ~40 ms pieces) and gets back exactly
that much output: the frames to show and, while the avatar is talking, the
matching audio. The microphone is the clock — there are no timers here — so the
same code runs in real time behind a socket and faster than real time in a test.

The reply (ASR → LLM → TTS → model) runs on a worker thread and may get ahead of
playback; `step` drains it at 25 fps. The voice of the next sentence is
synthesised while the model renders the current one.

Playout buffer: a sentence starts playing only once enough of it is rendered to
play through without stalling, given the engine's measured speed. An engine
faster than real time starts at once; a slower one (Wav2Lip on a CPU) leaves a
longer pause *between* sentences instead of freezing the mouth mid-word. A stall
inside a sentence is still possible and is counted as an underrun.

Barge-in: speech from the user while the avatar is thinking or talking cancels
the reply, drops what is queued and returns to listening.

Frame contract: for a sentence of n video frames of audio the engine must return
exactly n frames, numbered 0..n-1, all the same size. Anything else would shift
the mouth against the voice, so it is reported as an `error` event and the reply
stops there — it is never padded, trimmed or renumbered into looking fine.

Trace (`trace=True`): every step of a turn is recorded with a monotonic time
stamp — recognition, first token, each sentence's voice, planning and render
(first and last frame, cold or warm), and every frame shown (which sentence,
which frame, how long it waited in the queue, how long `present` took, and the
microphone and output sample positions). `scripts/live_demo.py --trace-dir`
writes it out. All durations in this file come from one monotonic clock.
"""

from __future__ import annotations

import collections
import logging
import math
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, List, Optional

from .contract import FPS, SAMPLE_RATE, SAMPLES_PER_FRAME, StreamFrame, StreamSession
from .direction import TAG_PROMPT, direct, split_tag
from .turn import TurnConfig, TurnDetector

log = logging.getLogger("avatar-renderer.live.session")

OUT_RATE = 24000                          # avatar voice sent to the listener
OUT_PER_FRAME = OUT_RATE // FPS           # 960 samples per video frame

DEFAULT_SYSTEM = (
    "You are a person in a live spoken video conversation. Everything you write is "
    "read aloud by a text-to-speech voice, so write the way people talk: short "
    "sentences, plain words, no lists, no markdown, no emoji, no stage directions. "
    "Answer in one to three sentences unless asked for more, and put the answer first. "
    "The user's words come from speech recognition and may contain mistakes; if a "
    "request is unclear, ask one short question."
    + TAG_PROMPT
)

_SENTENCE_END = re.compile(r"([.!?…]+[\"')\]]*)(\s+|$)")


def sentences(tokens: Iterable[str], max_chars: int = 140, on_first: Optional[Callable[[], None]] = None) -> Iterator[str]:
    """Regroup a token stream into speakable sentences, as early as possible.

    Speaking starts when the first sentence is complete, not when the reply is.
    A sentence longer than `max_chars` is cut at a comma or space so a long
    clause cannot hold the voice back.
    """
    buf, first = "", True
    for tok in tokens:
        if not tok:
            continue
        if first:
            first = False
            if on_first:
                on_first()
        buf += tok
        while True:
            m = _SENTENCE_END.search(buf)
            # "$" only counts once more text arrives (a number like "3." may continue).
            if m and (m.end() < len(buf) or m.group(2)):
                out, buf = buf[:m.end()].strip(), buf[m.end():]
            elif len(buf) > max_chars:
                cut = max(buf.rfind(", ", 0, max_chars), buf.rfind(" ", 0, max_chars))
                cut = cut if cut > 20 else max_chars
                out, buf = buf[:cut + 1].strip(), buf[cut + 1:]
            else:
                break
            if out:
                yield out
    if buf.strip():
        yield buf.strip()


@dataclass
class Tick:
    frames: List["object"]                 # images to show, in order
    audio: Optional["object"]              # float32 @ OUT_RATE, len(frames)*OUT_PER_FRAME; None = silent
    state: str                             # listening | thinking | speaking
    events: List[dict] = field(default_factory=list)


@dataclass
class _Out:
    epoch: int
    kind: str = "frame"                    # frame | eos (end of sentence) | end (end of reply)
    frame: Optional[StreamFrame] = None
    audio: "object" = None
    sentence: Optional[str] = None         # set on the first frame of each sentence…
    total: int = 0                         # …with the number of frames the sentence has
    direction: "object" = None             # …and how to perform it (app.live.direction)
    raw: Optional[str] = None              # …and the sentence as the model wrote it (with its tag)
    sid: int = -1                          # which sentence of the reply this frame belongs to
    made: float = 0.0                      # when the engine produced it (session clock, seconds)


class EngineFault(RuntimeError):
    """The engine broke the frame contract (count, order or size)."""


SPEED_SAFETY = 0.7                         # trust this much of the engine's measured speed


class LiveSession:
    def __init__(self, avatar: StreamSession, *, asr=None, llm=None, tts=None,
                 system: Optional[str] = None, turn: Optional[TurnConfig] = None,
                 end_of_turn=None, barge_in: bool = True, barge_ms: int = 300,
                 threaded: bool = True, max_history: int = 40,
                 trace: bool = False, trace_max: int = 400_000) -> None:
        import numpy as np

        self._np = np
        self.avatar, self.asr, self.llm, self.tts = avatar, asr, llm, tts
        self.system = system or DEFAULT_SYSTEM
        self.turn = TurnDetector(turn, end_of_turn=end_of_turn)
        self.barge_in, self.barge_ms, self.threaded = barge_in, barge_ms, threaded
        self.max_history = max_history
        self.history: List[dict] = []
        self.state = "listening"
        self.metrics: List[dict] = []      # one entry per avatar turn
        self._q: "queue.Queue[_Out]" = queue.Queue()
        self._buf: "collections.deque[_Out]" = collections.deque()   # rendered, not yet shown
        self._left = 0                     # frames of the sentence being played still to show
        self._speed: Optional[float] = None  # engine speed on the sentence being rendered, × real time
        self._speed_avg: Optional[float] = None  # …and averaged over finished sentences (includes
        #                                          the time playback takes away from the engine)
        self._epoch = 0
        self._acc = 0.0                    # fractional frames owed
        self._events: List[dict] = []
        self._lock = threading.Lock()
        self._m: Optional[dict] = None     # metrics of the turn in progress
        self._said: List[str] = []         # sentences whose playback has started
        self._said_raw: List[str] = []     # the same, as the model wrote them (tone tags included)
        self._last_nod = -1e9
        self._frames_out = 0
        self._mic_samples = 0              # microphone samples received (16 kHz)
        self._clock0 = time.perf_counter() # every time in metrics and the trace counts from here
        self._renders = 0                  # sentences the engine has rendered (0 = the next one is cold)
        self._shape = None                 # frame size the engine committed to with its first frame
        self.tracing = bool(trace)
        self.trace: List[dict] = []        # see the module docstring
        self.trace_max, self.trace_dropped = int(trace_max), 0

    # ── helpers ─────────────────────────────────────────────────────────────
    def _emit(self, **ev) -> None:
        with self._lock:
            self._events.append(ev)

    def now(self) -> float:
        """Seconds on the session's monotonic clock."""
        return time.perf_counter() - self._clock0

    def _rec(self, kind: str, **fields) -> None:
        """One trace record. Called from the reply thread and from `step`."""
        if not self.tracing:
            return
        if len(self.trace) >= self.trace_max:
            self.trace_dropped += 1        # said in the export; a full trace is not a complete one
            return
        fields.setdefault("t", round(self.now(), 4))
        self.trace.append(dict(kind=kind, **fields))

    def _check(self, frame, k: int, n: int) -> None:
        """Frame k of a sentence of n: the right one, and the same size as the others?"""
        if k >= n:
            raise EngineFault(f"the avatar engine returned more than the {n} frames its audio covers")
        image, index = getattr(frame, "image", None), getattr(frame, "index", None)
        if image is None or getattr(image, "ndim", 0) != 3:
            raise EngineFault(f"the avatar engine returned no image for frame {k} of {n}")
        if index != k:
            raise EngineFault(f"the avatar engine returned frame {index} where frame {k} of {n} was due")
        shape = tuple(image.shape)
        if self._shape is None:
            self._shape = shape
        elif shape != self._shape:
            raise EngineFault(f"the avatar engine changed frame size from {self._shape} to {shape}")

    def _resample(self, pcm, src: int, dst: int):
        np = self._np
        pcm = np.asarray(pcm, np.float32).ravel()
        if src == dst or not len(pcm):
            return pcm
        try:
            import librosa
            return librosa.resample(pcm, orig_sr=src, target_sr=dst).astype(np.float32)
        except Exception:
            n = int(round(len(pcm) * dst / float(src)))
            return np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)

    def _trim(self, voice, lead_ms: int = 40, tail_ms: int = 180):
        """Cut the silence a TTS pads its clips with, so sentences follow each other
        at speaking pace. Returns (voice, seconds removed from the start)."""
        np = self._np
        if not len(voice):
            return voice, 0.0
        loud = np.flatnonzero(np.abs(voice) > max(0.01, 0.02 * float(np.abs(voice).max())))
        if not len(loud):
            return voice[:0], 0.0
        a = max(0, int(loud[0]) - OUT_RATE * lead_ms // 1000)
        b = min(len(voice), int(loud[-1]) + 1 + OUT_RATE * tail_ms // 1000)
        return voice[a:b], a / float(OUT_RATE)

    def _voices(self, parts: Iterator[str], live: Callable[[], bool], m: dict):
        """(spoken text, sentence as written, voice@OUT_RATE, Direction). Threaded:
        runs one sentence ahead of the avatar."""
        np = self._np

        carried = [None]                                   # a tone tag holds until the next one

        def synth(sentence: str):
            tone, spoken = split_tag(sentence)             # "[warm] Sure." → the tag is not read out
            tone = carried[0] = tone or carried[0]
            if not spoken:
                return spoken, sentence, np.zeros(0, np.float32), None
            words, t_tts = None, self.now()
            if hasattr(self.tts, "synthesize_timed"):      # the voice knows when each word starts
                voice, words = self.tts.synthesize_timed(spoken)
            else:
                voice = self.tts.synthesize(spoken)
            voice, cut = self._trim(np.asarray(voice, np.float32).ravel())
            if words:
                words = [(max(0.0, a - cut), d, w) for a, d, w in words]
            t_voice = self.now()
            m.setdefault("tts_first_audio_ms", int((t_voice - m["t0"]) * 1000))
            log.debug("voice for %r: %.2fs of audio in %.2fs", spoken[:40], len(voice) / float(OUT_RATE),
                      t_voice - t_tts)
            direction = direct(spoken, voice, OUT_RATE, words, emotion=tone)
            self._rec("tts", epoch=m["epoch"], text=spoken, start=round(t_tts, 4), end=round(t_voice, 4),
                      samples=int(len(voice)), rate=OUT_RATE, word_times=bool(words),
                      planning_ms=round((self.now() - t_voice) * 1000, 2))
            return spoken, sentence, voice, direction

        if not self.threaded:
            for sentence in parts:
                yield synth(sentence)
            return

        ahead: "queue.Queue" = queue.Queue(maxsize=2)
        end = object()

        def put(item) -> None:
            while live():
                try:
                    ahead.put(item, timeout=0.2)
                    return
                except queue.Full:
                    continue

        def run() -> None:
            try:
                for sentence in parts:
                    if not live():
                        break
                    put(synth(sentence))
            except Exception as exc:  # noqa: BLE001 — re-raised on the reply thread
                put(exc)
            put(end)

        threading.Thread(target=run, daemon=True).start()
        while live():
            try:
                item = ahead.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is end:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    # ── the reply, on a worker thread ───────────────────────────────────────
    def _reply(self, epoch: int, m: dict, audio=None, text: Optional[str] = None, say: Optional[str] = None) -> None:
        np = self._np
        live = lambda: self._epoch == epoch   # noqa: E731
        t0 = m["t0"]
        try:
            if say is None:
                if text is None:
                    if self.asr is None:
                        raise RuntimeError("no speech recogniser is configured")
                    t = self.now()
                    text = (self.asr.transcribe(audio) or "").strip()
                    m["asr_ms"] = int((self.now() - t) * 1000)
                    self._rec("asr", epoch=epoch, start=round(t, 4), ms=m["asr_ms"],
                              samples=int(len(audio)) if audio is not None else 0, text=text)
                self._emit(type="transcript", text=text)
                if not text or not live():
                    return
                if self.llm is None:
                    raise RuntimeError("no language model is configured")
                self.history.append({"role": "user", "content": text})
                del self.history[:-self.max_history]
                if self.history and self.history[0]["role"] != "user":
                    del self.history[0]

                def _first():
                    if "llm_first_token_ms" not in m:
                        m["llm_first_token_ms"] = int((self.now() - t0) * 1000)
                        self._rec("llm_first_token", epoch=epoch)

                parts = sentences(self.llm.reply(list(self.history), self.system), on_first=_first)
            else:
                parts = iter([say])

            if self.tts is None:
                raise RuntimeError("no text-to-speech voice is configured")
            for sentence, raw, voice, direction in self._voices(parts, live, m):
                if not live():
                    return
                if not len(voice):
                    continue
                n = int(np.ceil(len(voice) / float(OUT_PER_FRAME)))
                voice = np.concatenate([voice, np.zeros(n * OUT_PER_FRAME - len(voice), np.float32)])
                pcm16 = self._resample(voice, OUT_RATE, SAMPLE_RATE)
                pcm16 = np.concatenate([pcm16, np.zeros(max(0, n * SAMPLES_PER_FRAME - len(pcm16)), np.float32)])
                sid, cold = m["sentences"], self._renders == 0
                m["sentences"] += 1
                m["frames_expected"] += n
                m["voice_samples"] += n * OUT_PER_FRAME
                k, t = 0, self.now()
                t_first = t_last = None
                waits = []                 # time between one frame and the next, as the engine delivered them
                self._speed = None
                fault = None
                try:
                    for frame in self.avatar.feed(pcm16[:n * SAMPLES_PER_FRAME], final=True, direction=direction):
                        if not live():
                            break
                        self._check(frame, k, n)
                        waits.append(self.now() - (t if t_last is None else t_last))
                        t_last = self.now()
                        t_first = t_last if t_first is None else t_first
                        first = k == 0
                        self._q.put(_Out(epoch, "frame", frame, voice[k * OUT_PER_FRAME:(k + 1) * OUT_PER_FRAME],
                                         sentence if first else None, n if first else 0,
                                         direction if first else None, raw if first else None,
                                         sid=sid, made=t_last))
                        k += 1
                        if k >= 8:             # one model batch: enough to time the engine
                            self._speed = k / (max(t_last - t, 1e-3) * FPS)
                    if live() and k != n:
                        raise EngineFault(f"the avatar engine returned {k} frames for {n} frames of audio")
                except EngineFault as exc:
                    fault = exc
                took = self.now() - t
                m["frames_rendered"] += k
                self._renders += 1
                if t_first is not None:
                    m.setdefault("render_first_frame_ms", int((t_first - t) * 1000))
                    m.setdefault("cold", cold)
                if k:
                    self._speed = k / (max(took, 1e-3) * FPS)
                    self._speed_avg = self._speed if self._speed_avg is None else (
                        0.5 * self._speed_avg + 0.5 * self._speed)
                    log.debug("rendered %r: %d frames in %.2fs (%.2fx real time)", sentence[:40], k,
                              took, self._speed)
                self._rec("render", epoch=epoch, sentence=sid, text=sentence, start=round(t, 4),
                          frames_expected=n, frames=k, cold=cold, complete=bool(k == n and fault is None),
                          interrupted=not live(),
                          first_frame_ms=None if t_first is None else round((t_first - t) * 1000, 2),
                          last_frame_ms=None if t_last is None else round((t_last - t) * 1000, 2),
                          ms=round(took * 1000, 3), ms_per_frame=round(took * 1000 / k, 2) if k else None,
                          frame_wait_ms_p95=round(float(np.percentile(waits, 95)) * 1000, 2) if waits else None,
                          frame_wait_ms_max=round(max(waits) * 1000, 2) if waits else None,
                          speed=round(self._speed, 3) if k else None,
                          samples_16k=n * SAMPLES_PER_FRAME, samples_out=n * OUT_PER_FRAME,
                          tone=getattr(direction, "emotion", None), tone_from=getattr(direction, "source", None),
                          cues=[[c.kind, round(float(c.at), 3)] for c in getattr(direction, "cues", None) or []],
                          error=str(fault) if fault else None)
                if fault is not None:
                    raise fault
                self._q.put(_Out(epoch, "eos"))
        except Exception as exc:
            log.exception("reply failed")
            if live():
                m["error"] = str(exc)
            self._rec("error", epoch=epoch, message=str(exc))
            self._emit(type="error", message=str(exc))
        finally:
            self._q.put(_Out(epoch, "end"))

    def _start(self, **kw) -> None:
        self._epoch += 1
        self._m = {"t0": self.now(), "epoch": self._epoch, "frames": 0, "underruns": 0, "gap_frames": 0,
                   "interrupted": False, "sentences": 0, "frames_expected": 0, "frames_rendered": 0,
                   "voice_samples": 0,
                   "end_of_turn_wait_ms": self.turn.cfg.end_ms if kw.get("audio") is not None else 0}
        self._rec("turn_start", epoch=self._epoch, mic_sample=self._mic_samples, out_frame=self._frames_out,
                  source="audio" if kw.get("audio") is not None else ("say" if kw.get("say") is not None else "text"),
                  heard_samples=int(len(kw["audio"])) if kw.get("audio") is not None else 0)
        self._said, self._said_raw = [], []
        self._buf.clear()
        self._left = 0
        self.state = "thinking"
        self._emit(type="state", state="thinking")
        args = (self._epoch, self._m)
        if self.threaded:
            threading.Thread(target=self._reply, args=args, kwargs=kw, daemon=True).start()
        else:
            self._reply(*args, **kw)

    def _finish(self, interrupted: bool = False) -> None:
        m, self._m = self._m, None
        if m is not None:
            m["interrupted"] = interrupted
            m["reply"] = " ".join(self._said)
            m["engine_speed"] = round(self._speed_avg, 2) if self._speed_avg else None
            m.pop("t0", None)
            self.metrics.append(m)
            self._rec("turn_end", epoch=m["epoch"], interrupted=interrupted, out_frame=self._frames_out,
                      frames=m["frames"], underruns=m["underruns"], gap_frames=m["gap_frames"])
            if self._said:
                # The model sees its own sentences as it wrote them, tone tags
                # included, so it keeps writing them.
                self.history.append({"role": "assistant", "content": " ".join(self._said_raw)})
            self._emit(type="turn", **m)
        self.state = "listening"
        self.turn.start_ms = self.turn.cfg.start_ms
        self._emit(type="state", state="listening")

    def interrupt(self) -> None:
        """Stop the avatar now (barge-in, or the caller's stop button)."""
        if self.state == "listening":
            return
        self._epoch += 1                   # the worker and queued frames go stale
        self._buf.clear()
        self._left = 0
        self.avatar.reset()
        self._finish(interrupted=True)

    # ── public ──────────────────────────────────────────────────────────────
    def say(self, text: str) -> None:
        """Make the avatar speak `text` (a greeting, or a scripted line)."""
        if self.state != "listening":
            self.interrupt()
        self._start(say=text)

    def user_text(self, text: str) -> None:
        """A typed message instead of a spoken one."""
        if self.state != "listening":
            self.interrupt()
        self._start(text=text)

    def _ready(self) -> bool:
        """May the sentence at the head of the buffer start playing now?"""
        head, have = self._buf[0], 0
        for i, o in enumerate(self._buf):
            if o.kind != "frame" or (i and o.total):
                return True                       # fully rendered
            have += 1
        if have >= head.total:
            return True
        known = [v for v in (self._speed, self._speed_avg) if v]
        if not known:
            return False                          # not timed yet: wait for the first batch
        need = math.ceil(head.total - SPEED_SAFETY * min(known) * (head.total - 1)) + 1
        return have >= max(2, min(head.total, need))

    def step(self, mic=None, frames: Optional[int] = None) -> Tick:
        """Advance by the duration of `mic` (16 kHz float32), or by `frames`."""
        np = self._np
        if mic is not None and len(mic):
            self._mic_samples += len(mic)
            for ev in self.turn.push(mic):
                if ev.kind == "speech_start":
                    if self.state != "listening":
                        if self.barge_in:
                            self._rec("barge_in", epoch=self._epoch, out_frame=self._frames_out,
                                      mic_sample=self._mic_samples)
                            self.interrupt()
                            self._emit(type="barge_in")
                    else:
                        self._emit(type="user_speaking")
                elif ev.kind == "pause":
                    now = self._frames_out / float(FPS)
                    if self.state == "listening" and now - self._last_nod > 2.5:
                        self.avatar.nod()
                        self._last_nod = now
                elif ev.kind == "speech_end" and self.state == "listening":
                    self._start(audio=ev.audio)
            self._acc += len(mic) / float(SAMPLES_PER_FRAME)
        if frames is not None:
            self._acc += frames
        n = int(self._acc)
        self._acc -= n

        images, voice, talking = [], [], False
        for _ in range(n):
            while True:                           # rendered frames → playout buffer
                try:
                    cand = self._q.get_nowait()
                except queue.Empty:
                    break
                if cand.epoch == self._epoch:     # else: left over from an interrupted reply
                    self._buf.append(cand)
            item = None
            while self.state != "listening" and self._buf and item is None:
                head = self._buf[0]
                if head.kind == "end":
                    self._buf.popleft()
                    self._finish()
                elif head.kind == "eos":
                    self._buf.popleft()
                    self._left = 0
                elif head.total and not self._ready():
                    break                         # hold the sentence until it can play through
                else:
                    item = self._buf.popleft()
                    self._left = head.total - 1 if head.total else max(0, self._left - 1)
            if item is not None:
                if self.state == "thinking":
                    self.state = "speaking"
                    self.turn.start_ms = max(self.turn.cfg.start_ms, self.barge_ms)
                    self._m["response_ms"] = int((self.now() - self._m["t0"]) * 1000)
                    self._emit(type="state", state="speaking")
                if item.sentence:
                    self._said.append(item.sentence)
                    self._said_raw.append(item.raw or item.sentence)
                    d = item.direction
                    self.avatar.perform(d)             # gestures and tone start with the first frame
                    self._emit(type="say", text=item.sentence, emotion=getattr(d, "emotion", None),
                               tone_from=getattr(d, "source", None))
                self._m["frames"] += 1
                t_show = self.now()
                images.append(self.avatar.present(item.frame, mode="speaking"))
                voice.append(item.audio)
                talking = True
                if self.tracing:
                    self._rec("present", t=round(t_show, 4), out_frame=self._frames_out, epoch=item.epoch,
                              state="speaking", mode="speaking", sentence=item.sid, queued=len(self._buf),
                              frame=getattr(item.frame, "index", None), voiced=True,
                              queue_ms=round((t_show - item.made) * 1000, 2) if item.made else None,
                              present_ms=round((self.now() - t_show) * 1000, 2),
                              out_sample=self._frames_out * OUT_PER_FRAME, mic_sample=self._mic_samples)
            else:
                stall = None
                if self.state == "speaking":
                    # mid-sentence = the engine fell behind playback; otherwise a pause between sentences
                    stall = "underrun" if self._left > 0 else "gap"
                    self._m["underruns" if self._left > 0 else "gap_frames"] += 1
                mode = self.state if self.state != "listening" else (
                    "listening" if self.turn.in_speech else "idle")
                mode = "idle" if mode == "speaking" else mode
                t_show = self.now()
                images.append(self.avatar.present(None, mode=mode))
                voice.append(np.zeros(OUT_PER_FRAME, np.float32))
                if self.tracing:
                    self._rec("present", t=round(t_show, 4), out_frame=self._frames_out, epoch=self._epoch,
                              state=self.state, mode=mode, sentence=None, frame=None, voiced=False, stall=stall,
                              queued=len(self._buf),
                              queue_ms=None, present_ms=round((self.now() - t_show) * 1000, 2),
                              out_sample=self._frames_out * OUT_PER_FRAME, mic_sample=self._mic_samples)
            self._frames_out += 1

        with self._lock:
            events, self._events = self._events, []
        return Tick(images, np.concatenate(voice) if talking else None, self.state, events)

    def close(self) -> None:
        self._epoch += 1
        self.avatar.close()
