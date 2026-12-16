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
SAMPLES_PER_FRAME samples. `feed` returns exactly one frame per SAMPLES_PER_FRAME
of audio, numbered from 0 within the utterance, all the same size; the session
treats anything else as an error.

An engine also states what it can do — what it is given (`inputs`), what part of
the person its model actually generates (`motion_scope`), at what native rate and
size — and `live_registry.select()` picks by that. A request the installed
engines cannot meet is refused with the reason for each engine; it is never
answered with a lesser engine. A head on a warped photograph is not an upper
body, and a licence that is not known to allow commercial use does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional

from ..compliance import license_info

FPS = 25
SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS  # 640

MODES = ("idle", "listening", "thinking", "speaking")

# What the model itself generates, least to most. Motion painted on afterwards
# (app.live.presence warps the photograph) does not raise an engine's scope.
MOTION_SCOPES = ("face", "head", "upper_body")
INPUTS = ("portrait", "reference_video")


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
    # Capabilities. The defaults describe the least capable engine, so an engine
    # that does not say otherwise can never be picked for more than it does.
    motion_scope: str = "face"            # one of MOTION_SCOPES: what the model generates
    inputs: tuple = ("portrait",)         # of INPUTS: what it is opened on
    native_fps: Optional[float] = FPS     # frames the model really produces per second of audio
    native_size: Optional[int] = None     # side of the picture the model draws, px (None: the portrait's)
    # Warm figures from a real run on named hardware ({"hardware", "fps", "vram_gib", "source"}).
    # None = not measured; never filled from a paper or a README.
    measured: Optional[Dict[str, object]] = None

    def is_available(self) -> bool:
        try:
            return bool(self._available())
        except Exception:
            return False

    def readiness(self) -> str:
        """"ready", or why this engine cannot be opened here."""
        if self.is_available():
            return "ready"
        return self.note or "its model or a package it needs is not installed"

    def unmet(self, *, motion_scope: str = "face", input_type: str = "portrait", commercial: bool = False) -> List[str]:
        """Why this engine cannot serve the request — an empty list if it can."""
        if motion_scope not in MOTION_SCOPES:
            raise ValueError(f"unknown motion scope '{motion_scope}' (one of {', '.join(MOTION_SCOPES)})")
        if input_type not in INPUTS:
            raise ValueError(f"unknown input type '{input_type}' (one of {', '.join(INPUTS)})")
        why = []
        if not self.is_available():
            why.append(f"not available here ({self.readiness()})")
        if MOTION_SCOPES.index(self.motion_scope) < MOTION_SCOPES.index(motion_scope):
            why.append(f"its model generates the {self.motion_scope} only, not the {motion_scope.replace('_', ' ')}")
        if input_type not in self.inputs:
            why.append(f"it is opened on a {' or '.join(self.inputs).replace('_', ' ')}, not a {input_type.replace('_', ' ')}")
        if commercial:
            lic = license_info(self.license_key or self.name)
            if lic.get("commercial_ok") is not True:      # False, "verify" and unknown all block
                why.append(f"not cleared for commercial use ({lic.get('license')})")
        return why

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
            "motion_scope": self.motion_scope,
            "inputs": list(self.inputs),
            "native_fps": self.native_fps,
            "native_size": self.native_size,
            "measured": self.measured,
            "readiness": self.readiness(),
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

    def select(self, engine: Optional[str] = None, *, motion_scope: str = "face", input_type: str = "portrait",
               commercial: bool = False) -> StreamingEngine:
        """The engine for a request, or an error that says why there is none.

        With `engine` that one is checked; without, the first registered engine
        that meets the request. There is no fallback to a lesser engine: asking
        for an upper body and getting a talking head would be a silent downgrade.
        """
        if engine is not None:
            candidates = [self.get(engine)]
        else:
            candidates = list(self._engines.values())
        reasons = []
        for e in candidates:
            why = e.unmet(motion_scope=motion_scope, input_type=input_type, commercial=commercial)
            if not why:
                return e
            reasons.append(f"{e.name}: {'; '.join(why)}")
        asked = f"{motion_scope.replace('_', ' ')} motion from a {input_type.replace('_', ' ')}" + (
            ", cleared for commercial use" if commercial else "")
        raise RuntimeError(f"No live engine can provide {asked}. " + " | ".join(reasons))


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
        # The model draws a 96 px mouth. Head and shoulder motion is the photograph
        # being warped (presence.py), which is why the scope is "face".
        motion_scope="face", native_size=96,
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
        motion_scope="head", native_size=512,
    ))
    live_registry.register(StreamingEngine(
        "ditto",
        "Ditto (motion-space diffusion): generates head motion and expression from audio "
        "in 0.2 s steps and keeps the portrait's resolution. Needs a GPU.",
        True, _pending("ditto"), lambda: False, lookahead_ms=200, own_motion=True,
        note="streaming adapter pending the bake-off (candidate ditto)",
        license_key="ditto",
        motion_scope="head",
    ))


_register_builtin()
