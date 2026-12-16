"""
contract.py — what a real-time avatar engine has to provide.

An offline engine is a function (image, audio file) → mp4. A live engine is a
session: it is opened once on a portrait and then fed speech audio as it arrives.

    session = live_registry.get("wav2lip_stream").open("portrait.png")
    for frame in session.feed(pcm16k, final=True, direction=d):   # may run ahead of playback
        queue.put(frame)
    session.perform(d)                               # when that sentence starts playing
    shown = session.present(frame, mode="speaking", energy=0.4)   # at playback time
    shown = session.present(None, mode="listening")               # nothing to say

`feed` and `present` are split on purpose. `feed` is the expensive model call and
runs ahead of playback on a worker thread. `present` is called on the output
clock, once per displayed frame, in display order — so anything that must be
continuous across speaking and silence (head motion, blinks) lives there and
never jumps when the avatar starts or stops talking.

Audio is always mono float32 in [-1, 1] at SAMPLE_RATE. One video frame covers
SAMPLES_PER_FRAME samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional

from ..compliance import license_info

FPS = 25
SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS  # 640

MODES = ("idle", "listening", "thinking", "speaking")


@dataclass
class StreamFrame:
    """One generated video frame and the audio position it belongs to."""
    image: "object"            # HxWx3 uint8 BGR
    index: int                 # frame index inside the current utterance
    energy: float = 0.0        # 0..1 loudness of this frame's audio (drives head motion)


class StreamSession:
    """One avatar, opened on one portrait. Subclass per engine."""

    fps: int = FPS
    size: tuple = (0, 0)       # (width, height) of the frames

    def feed(self, pcm16k, final: bool = False, direction=None) -> Iterator[StreamFrame]:
        """Speech audio in, frames out. Frames may lag the audio by the engine's
        look-ahead until `final=True` flushes the utterance.

        `direction` (app.live.direction.Direction) says how the sentence should
        be performed — tone and timed gestures. An engine that generates its own
        head and expression uses it here, as conditioning; one that does not
        ignores it here and acts on `perform()`."""
        raise NotImplementedError

    def perform(self, direction) -> None:
        """The first frame of a sentence is about to be shown: start performing
        its Direction on the display clock. Default: nothing."""

    def cancel(self) -> None:
        """The sentence being performed was interrupted."""

    def present(self, frame: Optional[StreamFrame], *, mode: str = "idle", energy: float = 0.0):
        """Return the image to display now: `frame` finished for display, or an
        idle/listening/thinking frame when `frame` is None. Called once per
        output frame, in order."""
        raise NotImplementedError

    def nod(self) -> None:
        """Ask for a small acknowledging nod (backchannel while listening)."""

    def reset(self) -> None:
        """Drop any buffered audio (the utterance was interrupted)."""

    def close(self) -> None:
        """Release the model."""


@dataclass
class StreamingEngine:
    name: str
    description: str
    requires_gpu: bool
    _open: Callable[..., StreamSession]
    _available: Callable[[], bool]
    # How much audio the model needs beyond the frame it is drawing. This is the
    # floor on mouth-to-audio delay the engine adds to a conversation.
    lookahead_ms: int = 0
    own_motion: bool = False      # the model generates head/eye motion itself
    note: str = ""
    license_key: str = ""
    extra: Dict[str, object] = field(default_factory=dict)

    def is_available(self) -> bool:
        try:
            return bool(self._available())
        except Exception:
            return False

    def open(self, portrait: str, **opts) -> StreamSession:
        if not self.is_available():
            raise RuntimeError(
                f"Live engine '{self.name}' is not available here"
                + (f" ({self.note})" if self.note else "") + "."
            )
        return self._open(portrait, **opts)

    def info(self) -> dict:
        lic = license_info(self.license_key or self.name)
        return {
            "name": self.name,
            "available": self.is_available(),
            "requires_gpu": self.requires_gpu,
            "lookahead_ms": self.lookahead_ms,
            "own_motion": self.own_motion,
            "commercial_ok": lic.get("commercial_ok"),
            "license": lic.get("license"),
            "description": self.description,
            "note": self.note,
        }


class LiveRegistry:
    def __init__(self) -> None:
        self._engines: Dict[str, StreamingEngine] = {}

    def register(self, e: StreamingEngine) -> None:
        self._engines[e.name] = e

    def get(self, name: str) -> StreamingEngine:
        if name not in self._engines:
            raise KeyError(f"Unknown live engine: {name}")
        return self._engines[name]

    def names(self) -> List[str]:
        return list(self._engines)

    def list_available(self) -> List[str]:
        return [n for n, e in self._engines.items() if e.is_available()]

    def info_all(self) -> List[dict]:
        return [e.info() for e in self._engines.values()]

    def pick(self, preferred: Optional[List[str]] = None) -> StreamingEngine:
        """First available engine in `preferred` order (default: registration order)."""
        for n in (preferred or self.names()):
            if n in self._engines and self._engines[n].is_available():
                return self._engines[n]
        raise RuntimeError("No live avatar engine is available on this machine.")


live_registry = LiveRegistry()


def _register_builtin() -> None:
    def _torch_ok() -> bool:
        try:
            import torch  # noqa: F401
            return True
        except Exception:
            return False

    def _open_wav2lip(portrait: str, **opts) -> StreamSession:
        from .wav2lip_stream import Wav2LipStream
        return Wav2LipStream(portrait, **opts)

    live_registry.register(StreamingEngine(
        "wav2lip_stream",
        "In-process Wav2Lip mouth on the portrait + procedural head motion and blinks. "
        "Runs on CPU or any GPU; the mouth is the 96px model's.",
        False, _open_wav2lip, _torch_ok, lookahead_ms=200, own_motion=False,
        license_key="wav2lip_raw",
    ))

    # Generative engines: listed so clients can see what is coming and why it is
    # not selectable yet. They are bake-off candidates first (scripts/bakeoff.py);
    # a streaming adapter is written for the one that wins.
    def _pending(name: str) -> Callable[..., StreamSession]:
        def _open(portrait: str, **opts) -> StreamSession:
            raise RuntimeError(f"Live engine '{name}' has no streaming adapter yet.")
        return _open

    live_registry.register(StreamingEngine(
        "flashhead",
        "SoulX-FlashHead (1.3B video diffusion): generates the whole head — motion, blinks, "
        "expression — from audio, in chunks of about one second. Needs a GPU.",
        True, _pending("flashhead"), lambda: False, lookahead_ms=960, own_motion=True,
        note="streaming adapter pending the bake-off (candidates flashhead_lite / flashhead_pro)",
        license_key="flashhead_lite",
    ))
    live_registry.register(StreamingEngine(
        "ditto",
        "Ditto (motion-space diffusion): generates head motion and expression from audio "
        "in 0.2 s steps and keeps the portrait's resolution. Needs a GPU.",
        True, _pending("ditto"), lambda: False, lookahead_ms=200, own_motion=True,
        note="streaming adapter pending the bake-off (candidate ditto)",
        license_key="ditto",
    ))


_register_builtin()
