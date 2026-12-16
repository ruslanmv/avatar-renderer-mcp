"""
providers.py — the three services a conversation needs besides the avatar.

    ASR   transcribe(pcm16k: float32 array) -> str
    LLM   reply(history: [{"role", "content"}], system: str) -> iterator of text pieces
    TTS   synthesize(text) -> float32 array at session.OUT_RATE (24 kHz mono)

Anything with those methods works; these are the defaults. Each one imports its
dependency lazily and fails with a message that says what to install.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from typing import Iterator, List, Optional

from .session import OUT_RATE

log = logging.getLogger("avatar-renderer.live.providers")

# Models that accept the server-side refusal fallback (see ClaudeLLM.reply).
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
                    "claude-sonnet-5-5"}


_CREDENTIALS_HELP = "Run `ant auth login` or set ANTHROPIC_API_KEY, then reconnect."


# ── speech recognition ──────────────────────────────────────────────────────
class FasterWhisperASR:
    """Local Whisper via faster-whisper (CTranslate2). `pip install faster-whisper`.

    `device="auto"` uses the GPU only if a transcription actually runs there:
    CTranslate2 reports a CUDA device as soon as a driver is present, and then
    fails at the first call when the cuBLAS/cuDNN libraries are missing.
    """

    def __init__(self, model: Optional[str] = None, language: Optional[str] = None,
                 device: Optional[str] = None, compute_type: Optional[str] = None) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Speech recognition needs faster-whisper: pip install faster-whisper") from exc
        import numpy as np

        self.language = language or os.getenv("LIVE_ASR_LANGUAGE") or None
        self.name = model or os.getenv("LIVE_ASR_MODEL", "base")
        device = (device or os.getenv("LIVE_ASR_DEVICE", "auto")).lower()
        attempts = [("cuda", compute_type or "float16"), ("cpu", compute_type or "int8")] \
            if device == "auto" else [(device, compute_type or ("int8" if device == "cpu" else "float16"))]
        if device == "auto":
            try:
                import ctranslate2
                if ctranslate2.get_cuda_device_count() < 1:
                    attempts = attempts[1:]
            except Exception:  # noqa: BLE001
                attempts = attempts[1:]
        last: Optional[BaseException] = None
        for dev, ctype in attempts:
            try:
                self._model = WhisperModel(self.name, device=dev, compute_type=ctype)
                self.device = dev
                self.transcribe(np.zeros(8000, np.float32))      # proves the device works, and warms it up
                log.info("ASR ready: faster-whisper %s on %s (%s)", self.name, dev, ctype)
                return
            except Exception as exc:  # noqa: BLE001
                last = exc
                if dev != attempts[-1][0]:
                    log.warning("faster-whisper cannot run on %s (%s); trying %s", dev, exc, attempts[-1][0])
        raise RuntimeError(f"faster-whisper could not start: {last}") from last

    def transcribe(self, pcm16k) -> str:
        segments, _ = self._model.transcribe(
            pcm16k, language=self.language, beam_size=1, vad_filter=False,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()


# ── language model ──────────────────────────────────────────────────────────
class ClaudeLLM:
    """Claude through the Anthropic SDK, streamed. `pip install anthropic`.

    Credentials come from the environment (ANTHROPIC_API_KEY, or an
    `ant auth login` profile). Effort is "low" because a spoken reply is a
    sentence or two and every 100 ms before the first word is felt.
    """

    def __init__(self, model: Optional[str] = None, effort: Optional[str] = None,
                 max_tokens: int = 2048) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("The Claude provider needs the SDK: pip install anthropic") from exc
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()
        self.model = model or os.getenv("LIVE_LLM_MODEL", "claude-opus-5-5")
        self.effort = effort or os.getenv("LIVE_LLM_EFFORT", "low")
        self.max_tokens = max_tokens

    def reply(self, history: List[dict], system: str) -> Iterator[str]:
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system,
                      messages=history, output_config={"effort": self.effort})
        if self.model in _FALLBACK_MODELS:
            # If the model's safety classifiers decline, the API re-runs the request
            # on the recommended fallback model instead of returning a refusal.
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            stream_cm = self._client.beta.messages.stream(**kwargs)
        else:
            stream_cm = self._client.messages.stream(**kwargs)
        try:
            with stream_cm as stream:
                for text in stream.text_stream:
                    yield text
                final = stream.get_final_message()
        except self._anthropic.AuthenticationError as exc:
            raise RuntimeError(f"Claude rejected the credentials ({exc}). {_CREDENTIALS_HELP}") from exc
        except TypeError as exc:           # the SDK's "could not resolve authentication method"
            if "authentication" not in str(exc).lower():
                raise
            raise RuntimeError(f"No Claude credentials found. {_CREDENTIALS_HELP}") from exc
        if final.stop_reason == "refusal":
            yield " Sorry, I can't help with that."
        elif final.stop_reason == "max_tokens":
            log.warning("Claude reply hit max_tokens (%d) and was cut short.", self.max_tokens)


class EchoLLM:
    """No model: repeats what it heard. Lets the loop run with no credentials."""

    def reply(self, history: List[dict], system: str) -> Iterator[str]:
        said = history[-1]["content"] if history else ""
        yield f"You said: {said}"


class ScriptedLLM:
    """Fixed replies, in order — for demos and tests."""

    def __init__(self, replies: List[str]) -> None:
        self._replies, self._i = list(replies), 0

    def reply(self, history: List[dict], system: str) -> Iterator[str]:
        text = self._replies[min(self._i, len(self._replies) - 1)]
        self._i += 1
        for word in text.split(" "):       # arrive in pieces, like a real stream
            yield word + " "


# ── text to speech ──────────────────────────────────────────────────────────
class EdgeTTS:
    """Microsoft Edge neural voices via edge-tts (online, no key). `pip install edge-tts`."""

    def __init__(self, voice: Optional[str] = None, rate: str = "+0%") -> None:
        try:
            import edge_tts  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("The Edge voice needs edge-tts: pip install edge-tts") from exc
        self.voice = voice or os.getenv("LIVE_TTS_VOICE", "en-US-AndrewNeural")
        self.rate = rate

    def synthesize(self, text: str):
        return self.synthesize_timed(text)[0]

    def synthesize_timed(self, text: str):
        """(audio, [(start_s, duration_s, word), …]) — the service reports when
        each word starts, which is what lets a gesture land on the right word."""
        import asyncio

        import edge_tts
        import numpy as np

        words: list = []

        async def _mp3() -> bytes:
            out = bytearray()
            words.clear()
            stream = edge_tts.Communicate(text, self.voice, rate=self.rate, boundary="WordBoundary").stream()
            async for chunk in stream:
                if chunk["type"] == "audio":
                    out.extend(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    words.append((chunk["offset"] / 1e7, chunk["duration"] / 1e7, chunk["text"]))
            return bytes(out)

        mp3, last = b"", None
        for attempt in range(3):           # the service now and then closes before sending audio
            try:
                mp3 = asyncio.run(_mp3())  # called on the reply thread, which has no loop
                break
            except Exception as exc:  # noqa: BLE001
                last = exc
                log.warning("edge-tts attempt %d failed: %s", attempt + 1, str(exc).split(".")[0])
                time.sleep(0.3 * (attempt + 1))
        else:
            raise RuntimeError(f"The voice service failed three times: {last}") from last
        if not mp3:
            return np.zeros(0, np.float32), []
        pcm = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "mp3", "-i", "pipe:0",
             "-f", "f32le", "-ac", "1", "-ar", str(OUT_RATE), "pipe:1"],
            input=mp3, stdout=subprocess.PIPE, check=True,
        ).stdout
        return np.frombuffer(pcm, np.float32).copy(), words


class FrozenTTS:
    """A voice whose audio is kept on disk, for benches.

    The first time a sentence is asked for, the real voice makes it; from then
    on — later in the run, in the next run, for another engine — the very same
    samples and word times come back. Two engines can only be compared on
    identical audio, and a service voice is not guaranteed to say a sentence
    the same way twice. `used` records the SHA-256 of what each sentence
    sounded like, so a report can prove which audio it was measured on.

    Not for conversations: a cached sentence has no synthesis delay, so
    time-to-first-voice measured through it says nothing about the voice.
    """

    def __init__(self, folder, voice: Optional[str] = None, make=None) -> None:
        from pathlib import Path

        self.folder, self.voice = Path(folder), voice
        self._make = make or (lambda: EdgeTTS(voice))
        self._inner = None
        self.used: dict = {}               # sentence → {"sha256", "samples", "from_cache"}

    def synthesize(self, text: str):
        return self.synthesize_timed(text)[0]

    def synthesize_timed(self, text: str):
        import hashlib
        import json

        import numpy as np

        self.folder.mkdir(parents=True, exist_ok=True)
        f = self.folder / (hashlib.sha1(f"{self.voice}|{text}".encode()).hexdigest()[:16] + ".npz")
        cached = f.exists()
        if cached:
            z = np.load(f)
            audio, words = np.asarray(z["audio"], np.float32), json.loads(str(z["words"]))
        else:
            self._inner = self._inner or self._make()
            if hasattr(self._inner, "synthesize_timed"):
                audio, words = self._inner.synthesize_timed(text)
            else:
                audio, words = self._inner.synthesize(text), []
            audio = np.asarray(audio, np.float32).ravel()
            if len(audio):                 # a failed synthesis is not worth keeping
                np.savez(f, audio=audio, words=json.dumps([list(w) for w in words]))
        self.used[text] = {"sha256": hashlib.sha256(np.ascontiguousarray(audio).tobytes()).hexdigest(),
                           "samples": int(len(audio)), "from_cache": cached}
        return audio, [(float(a), float(d), str(w)) for a, d, w in words]


def default_providers(voice: Optional[str] = None) -> dict:
    """Build what is installed; report what is not. Returns
    {"asr", "llm", "tts", "notes": [...]} with None for anything unavailable.

    LIVE_LLM=echo selects the stand-in that repeats the user (no model, no credentials)."""
    out = {"asr": None, "llm": None, "tts": None, "notes": []}
    want_echo = os.getenv("LIVE_LLM", "claude").lower() == "echo"
    for key, make, label in (
        ("asr", FasterWhisperASR, "speech recognition"),
        ("llm", EchoLLM if want_echo else ClaudeLLM, "Claude"),
        ("tts", lambda: EdgeTTS(voice), "voice"),
    ):
        try:
            out[key] = make()
        except Exception as exc:
            out["notes"].append(f"{label} unavailable: {exc}")
    if out["llm"] is None:
        out["llm"] = EchoLLM()
    if isinstance(out["llm"], EchoLLM):
        out["notes"].append("no language model: the avatar repeats what it hears (echo stand-in)")
    return out
