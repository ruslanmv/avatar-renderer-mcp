"""
server.py — the live avatar over one WebSocket.

    GET  /live                      the browser page (microphone in, avatar out)
    GET  /live/config               engines, portraits, whether a token is needed
    GET  /live/portraits/{name}     a portrait image (allowlisted names only)
    WS   /live/ws?portrait=&engine=&voice=&token=&scope=&commercial=
                                    scope: face | head | upper_body — what the engine's model must
                                    generate; commercial=1: only engines cleared for commercial use.
                                    A request no engine can meet is refused with the reasons.

Wire format (deliberately small — a browser, a phone app or a test can speak it):

    client → server   binary   int16 LE mono 16 kHz microphone audio, any length.
                               Send it continuously, silence included: the
                               microphone is the session's clock, and each 40 ms
                               received is answered with one video frame.
                      text     {"type": "text", "text": "…"}    a typed message
                               {"type": "interrupt"}            stop the avatar

    server → client   binary   0x01 | u32 LE jpeg length | jpeg | pcm
                               one video frame; `pcm` is that frame's 40 ms of
                               voice (int16 LE mono 24 kHz, 960 samples) or empty
                               when the avatar is silent.
                      text     JSON events: loading, ready, state, transcript,
                               say, turn (latency metrics), barge_in,
                               user_speaking, error

This is a WebSocket, not WebRTC: it is right for a LAN, a tunnel or a demo, and
it has no congestion control or packet-loss concealment. docs/LIVE_AVATAR.md
says what a production transport needs.

Run it alone:  python -m app.live.server --port 8765     (binds 127.0.0.1)

Environment: LIVE_TOKEN (require ?token=), LIVE_PORTRAIT_DIR, LIVE_MAX_SESSIONS (2),
LIVE_MAX_SIDE (512, frame size sent), LIVE_JPEG_QUALITY (80), LIVE_GREETING,
LIVE_ENGINE, LIVE_MOTION_SCOPE (face; the least a session may ask for), LIVE_COMMERCIAL
(1 = every session must use an engine cleared for commercial use), plus the provider
variables in providers.py.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import struct
import threading
from pathlib import Path
from typing import Dict, Optional

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse

from .contract import FPS, MOTION_SCOPES, SAMPLE_RATE, live_registry

log = logging.getLogger("avatar-renderer.live.server")

router = APIRouter(tags=["live"])

_ROOT = Path(__file__).resolve().parents[2]
_PAGE = Path(__file__).resolve().parent / "static" / "live.html"
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
MAX_CHUNK_SAMPLES = SAMPLE_RATE            # one message may carry at most 1 s of audio
MAX_TEXT_CHARS = 2000

_slots_lock = threading.Lock()
_slots_used = 0
_shared: Dict[str, object] = {}
_shared_lock = threading.Lock()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def portraits() -> Dict[str, Path]:
    """name → file. Only these can be opened; a client never sends a path."""
    folder = Path(os.getenv("LIVE_PORTRAIT_DIR") or (_ROOT / "notebook_assets" / "avatars"))
    if not folder.is_dir():
        return {}
    return {p.stem: p for p in sorted(folder.iterdir()) if p.suffix.lower() in _IMAGE_EXT}


def _token_ok(given: Optional[str]) -> bool:
    want = os.getenv("LIVE_TOKEN")
    if not want:
        return True
    return bool(given) and hmac.compare_digest(given.encode(), want.encode())


def _providers(voice: Optional[str]) -> dict:
    """Speech recognition and the language model are loaded once and shared;
    the voice is per session."""
    from .providers import EdgeTTS, default_providers

    with _shared_lock:
        if not _shared:
            _shared.update(default_providers())
        out = dict(_shared)
    if voice and out.get("tts") is not None:
        out["tts"] = EdgeTTS(voice)
    return out


def _truthy(value: Optional[str]) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _open_session(engine_name: Optional[str], portrait: Path, voice: Optional[str],
                  motion_scope: str = "face", commercial: bool = False):
    from .session import LiveSession

    # Strict: an engine that cannot do what was asked — the body, the licence —
    # is refused with the reason, not replaced by one that can do less.
    engine = live_registry.select(engine_name, motion_scope=motion_scope, commercial=commercial)
    avatar = engine.open(str(portrait))
    p = _providers(voice)
    session = LiveSession(avatar, asr=p["asr"], llm=p["llm"], tts=p["tts"])
    return session, engine, p["notes"]


def _encode(session, tick) -> list:
    """Tick → wire messages (JPEG + that frame's audio). Runs off the event loop."""
    import cv2
    import numpy as np

    from .session import OUT_PER_FRAME

    side = _env_int("LIVE_MAX_SIDE", 512)
    quality = [int(cv2.IMWRITE_JPEG_QUALITY), _env_int("LIVE_JPEG_QUALITY", 80)]
    out = []
    for i, img in enumerate(tick.frames):
        h, w = img.shape[:2]
        if side and max(h, w) > side:
            s = side / float(max(h, w))
            img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", img, quality)
        if not ok:
            continue
        jpg = jpg.tobytes()
        pcm = b""
        if tick.audio is not None:
            a = tick.audio[i * OUT_PER_FRAME:(i + 1) * OUT_PER_FRAME]
            pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        out.append(b"\x01" + struct.pack("<I", len(jpg)) + jpg + pcm)
    return out


def _step(session, pcm):
    tick = session.step(pcm) if pcm is not None else session.step(None, 0)
    return _encode(session, tick), tick.events


# ── HTTP ────────────────────────────────────────────────────────────────────
@router.get("/live", response_class=HTMLResponse, include_in_schema=False)
def live_page():
    if not _PAGE.exists():
        raise HTTPException(404, "live page not installed")
    return HTMLResponse(_PAGE.read_text(encoding="utf-8"))


@router.get("/live/config")
def live_config():
    names = list(portraits())
    return {
        "engines": live_registry.info_all(),
        "default_engine": os.getenv("LIVE_ENGINE") or (live_registry.list_available() or [None])[0],
        "motion_scope": os.getenv("LIVE_MOTION_SCOPE", "face"),
        "commercial": _truthy(os.getenv("LIVE_COMMERCIAL")),
        "portraits": names,
        "default_portrait": "professional" if "professional" in names else (names[0] if names else None),
        "auth_required": bool(os.getenv("LIVE_TOKEN")),
        "fps": FPS,
        "sample_rate_in": SAMPLE_RATE,
        "sample_rate_out": 24000,
    }


@router.get("/live/portraits/{name}")
def live_portrait(name: str):
    path = portraits().get(name)
    if path is None:
        raise HTTPException(404, "unknown portrait")
    return FileResponse(str(path))


# ── WebSocket ───────────────────────────────────────────────────────────────
@router.websocket("/live/ws")
async def live_ws(ws: WebSocket):
    global _slots_used
    await ws.accept()
    q = ws.query_params

    async def refuse(message: str, code: int) -> None:
        await ws.send_text(json.dumps({"type": "error", "message": message}))
        await ws.close(code=code)

    if not _token_ok(q.get("token")):
        return await refuse("invalid or missing token", 4401)
    known = portraits()
    name = q.get("portrait") or ("professional" if "professional" in known else next(iter(known), ""))
    if name not in known:
        return await refuse(f"unknown portrait '{name}'", 4404)
    engine_name = q.get("engine") or os.getenv("LIVE_ENGINE") or None
    if engine_name and engine_name not in live_registry.names():
        return await refuse(f"unknown live engine '{engine_name}'", 4404)
    # What the deployment requires can be raised by a client, never lowered.
    scope = q.get("scope") or os.getenv("LIVE_MOTION_SCOPE", "face")
    if scope not in MOTION_SCOPES:
        return await refuse(f"unknown motion scope '{scope}' (one of {', '.join(MOTION_SCOPES)})", 4404)
    floor = os.getenv("LIVE_MOTION_SCOPE", "face")
    if floor in MOTION_SCOPES and MOTION_SCOPES.index(scope) < MOTION_SCOPES.index(floor):
        scope = floor
    commercial = _truthy(os.getenv("LIVE_COMMERCIAL")) or _truthy(q.get("commercial"))

    with _slots_lock:
        if _slots_used >= _env_int("LIVE_MAX_SESSIONS", 2):
            busy = True
        else:
            busy, _slots_used = False, _slots_used + 1
    if busy:
        return await refuse("all live sessions are in use; try again shortly", 1013)

    session = None
    try:
        await ws.send_text(json.dumps({"type": "loading", "portrait": name}))
        try:
            session, engine, notes = await asyncio.to_thread(_open_session, engine_name, known[name], q.get("voice"),
                                                             scope, commercial)
        except Exception as exc:  # noqa: BLE001 — told to the client, honestly
            log.exception("could not open a live session")
            return await refuse(str(exc), 1011)
        w, h = session.avatar.size
        await ws.send_text(json.dumps({
            "type": "ready", "engine": engine.info(), "portrait": name, "fps": FPS,
            "width": w, "height": h, "sample_rate_in": SAMPLE_RATE, "sample_rate_out": 24000,
            "notes": notes,
        }))
        greeting = os.getenv("LIVE_GREETING")
        if greeting:
            session.say(greeting)

        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            pcm = None
            if msg.get("bytes") is not None:
                import numpy as np

                raw = msg["bytes"]
                pcm = np.frombuffer(raw[:len(raw) // 2 * 2], "<i2")[:MAX_CHUNK_SAMPLES].astype(np.float32) / 32768.0
            elif msg.get("text"):
                try:
                    data = json.loads(msg["text"])
                except ValueError:
                    continue
                kind = data.get("type") if isinstance(data, dict) else None
                if kind == "text" and str(data.get("text") or "").strip():
                    session.user_text(str(data["text"])[:MAX_TEXT_CHARS].strip())
                elif kind == "interrupt":
                    session.interrupt()
            frames, events = await asyncio.to_thread(_step, session, pcm)
            for ev in events:
                await ws.send_text(json.dumps(ev))
            for payload in frames:
                await ws.send_bytes(payload)
    except WebSocketDisconnect:
        pass
    except RuntimeError as exc:           # send on a socket the client already closed
        log.debug("live socket ended: %s", exc)
    finally:
        if session is not None:
            session.close()
        with _slots_lock:
            _slots_used -= 1


# ── standalone ──────────────────────────────────────────────────────────────
def create_app():
    from fastapi import FastAPI

    app = FastAPI(title="avatar-renderer live", description="Talk to the avatar over a WebSocket")
    app.include_router(router)
    return app


def main() -> int:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Live talking-avatar server")
    ap.add_argument("--host", default="127.0.0.1",
                    help="default 127.0.0.1; set LIVE_TOKEN before binding anything public")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if a.host not in ("127.0.0.1", "localhost", "::1") and not os.getenv("LIVE_TOKEN"):
        log.warning("Listening on %s without LIVE_TOKEN: anyone who can reach this port can use the avatar.", a.host)
    print(f"Open http://{a.host}:{a.port}/live")
    uvicorn.run(create_app(), host=a.host, port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
