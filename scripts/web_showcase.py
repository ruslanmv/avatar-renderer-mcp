#!/usr/bin/env python3
"""
web_showcase.py — render the clips the Vercel page shows, from this repository's own engine.

Each clip is one sample portrait speaking a short script: the voice comes from
edge-tts, the picture from the live engine (`wav2lip_stream`: lips from the
audio, posture, breathing, blinks and gestures from the words). Nothing is
filmed and nothing is retouched afterwards, so the page shows what the code does.

    python scripts/web_showcase.py                       # all clips
    python scripts/web_showcase.py --only welcome lesson # some of them
    python scripts/web_showcase.py --restore off         # fast preview (no GFPGAN on the mouth)

Writes, per clip, `frontend/public/showcase/<id>.mp4` and `<id>.jpg` (poster), and
`frontend/lib/showcase.json`, which the page imports: titles, scripts and how
each clip was made. The spoken audio is cached in `output/showcase/` so a rerun
does not ask the voice service again. Needs ffmpeg and `requirements-live.txt`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AVATARS = ROOT / "notebook_assets" / "avatars"
PUBLIC = ROOT / "frontend" / "public" / "showcase"
MANIFEST = ROOT / "frontend" / "lib" / "showcase.json"
CACHE = ROOT / "output" / "showcase"

# The portraits are generated images, not photographs of real people.
CLIPS = [
    {
        "id": "welcome", "portrait": "professional.png", "voice": "en-US-AndrewNeural",
        "title": "Product welcome", "language": "English (US)",
        "lines": ["Hello, and welcome.",
                  "I was made from a single picture and a few lines of text.",
                  "My voice, my lips and the way I move were all generated."],
    },
    {
        "id": "lesson", "portrait": "educator.png", "voice": "en-GB-SoniaNeural",
        "title": "Lesson intro", "language": "English (UK)",
        "lines": ["Today we'll look at how plants make their own food.",
                  "They take in light, water and air, and turn them into the sugar they need to grow."],
    },
    {
        "id": "creator", "portrait": "creator.png", "voice": "es-ES-AlvaroNeural",
        "title": "Creator update", "language": "Spanish (Spain)",
        "lines": ["¡Hola! ¿Qué tal?",
                  "Hoy te enseño tres trucos para grabar mejores vídeos con tu móvil.",
                  "¿Empezamos?"],
    },
    {
        "id": "brand", "portrait": "brand.png", "voice": "de-DE-ConradNeural",
        "title": "Brand announcement", "language": "German",
        "lines": ["Guten Tag, und herzlich willkommen!",
                  "Unsere neue Kollektion ist ab heute erhältlich, online und in allen Filialen.",
                  "Wir freuen uns auf Ihren Besuch."],
    },
]

LEAD_S, GAP_S, TAIL_S = 0.48, 0.24, 0.72     # silence before, between sentences, after
WEB_SIZE = 720                               # the page never shows a clip larger than this


def spoken(text: str, voice: str, tries: int = 6):
    """(audio float32 @ 24 kHz, word timings) for one sentence, cached on disk."""
    import numpy as np

    from app.live.providers import EdgeTTS

    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (hashlib.sha1(f"{voice}|{text}".encode("utf-8")).hexdigest()[:16] + ".npz")
    if f.exists():
        z = np.load(f, allow_pickle=False)
        words = [(float(a), float(b), str(w)) for a, b, w in zip(z["start"], z["dur"], z["word"])]
        return z["pcm"].astype(np.float32), words
    last = None
    for attempt in range(tries):               # the free voice service refuses now and then
        try:
            pcm, words = EdgeTTS(voice).synthesize_timed(text)
            if len(pcm):
                break
            last = RuntimeError("the voice service returned no audio")
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(4.0 * (attempt + 1))
    else:
        raise RuntimeError(f"No voice for {text!r} after {tries} tries: {last}")
    np.savez(f, pcm=pcm, start=np.float32([w[0] for w in words]), dur=np.float32([w[1] for w in words]),
             word=np.array([w[2] for w in words], dtype=str))
    return pcm, words


def render(clip: dict, restore: str) -> dict:
    import numpy as np

    from app.live import live_registry
    from app.live.contract import FPS, SAMPLE_RATE, SAMPLES_PER_FRAME
    from app.live.direction import direct
    from app.live.session import OUT_PER_FRAME, OUT_RATE, LiveSession

    resample = lambda pcm: LiveSession._resample(type("R", (), {"_np": np})(), pcm, OUT_RATE, SAMPLE_RATE)  # noqa: E731
    portrait = AVATARS / clip["portrait"]
    engine = live_registry.get("wav2lip_stream")
    avatar = engine.open(str(portrait), restore=restore)
    width, height = avatar.size
    PUBLIC.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    wav_path = CACHE / f"{clip['id']}.wav"
    mp4, poster = PUBLIC / f"{clip['id']}.mp4", PUBLIC / f"{clip['id']}.jpg"

    scale = f"scale={WEB_SIZE}:-2:flags=lanczos" if width > WEB_SIZE else "null"
    pipe = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "pipe:0", "-an", "-vf", scale, "-c:v", "libx264", "-preset", "slow", "-crf", "23",
         "-pix_fmt", "yuv420p", str(CACHE / f"{clip['id']}.video.mp4")], stdin=subprocess.PIPE)
    audio, frames, started = [], 0, time.time()

    def silence(seconds: float) -> None:
        nonlocal frames
        for _ in range(int(round(seconds * FPS))):
            pipe.stdin.write(np.ascontiguousarray(avatar.present(None, mode="idle")).tobytes())
            audio.append(np.zeros(OUT_PER_FRAME, np.float32))
            frames += 1

    silence(LEAD_S)
    for n, line in enumerate(clip["lines"]):
        voice, words = spoken(line, clip["voice"])
        direction = direct(line, voice, OUT_RATE, words)
        count = int(np.ceil(len(voice) / OUT_PER_FRAME))
        voice = np.concatenate([voice, np.zeros(count * OUT_PER_FRAME - len(voice), np.float32)])
        pcm16 = resample(voice)
        pcm16 = np.concatenate([pcm16, np.zeros(max(0, count * SAMPLES_PER_FRAME - len(pcm16)), np.float32)])
        made = 0
        for frame in avatar.feed(pcm16[:count * SAMPLES_PER_FRAME], final=True, direction=direction):
            if made == 0:
                avatar.perform(direction)          # gestures and tone start with the first frame
            pipe.stdin.write(np.ascontiguousarray(avatar.present(frame, mode="speaking")).tobytes())
            made += 1
        if made != count:                          # a clip whose picture and sound disagree is not published
            raise RuntimeError(f"{clip['id']}: sentence {n + 1} gave {made} frames for {count} frames of audio")
        audio.append(voice)
        frames += made
        if n + 1 < len(clip["lines"]):
            silence(GAP_S)
    silence(TAIL_S)
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg could not encode the picture")
    took = time.time() - started

    pcm = np.clip(np.concatenate(audio), -1.0, 1.0)
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(OUT_RATE)
        w.writeframes((pcm * 32767.0).astype("<i2").tobytes())
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(CACHE / f"{clip['id']}.video.mp4"), "-i", str(wav_path),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(mp4)], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{LEAD_S + 0.6:.2f}", "-i", str(mp4), "-frames:v", "1",
                    "-q:v", "4", str(poster)], check=True)
    (CACHE / f"{clip['id']}.video.mp4").unlink()
    info = {
        "id": clip["id"], "title": clip["title"], "language": clip["language"], "voice": clip["voice"],
        "script": " ".join(clip["lines"]), "avatar": Path(clip["portrait"]).stem,
        "video": f"/showcase/{clip['id']}.mp4", "poster": f"/showcase/{clip['id']}.jpg",
        "seconds": round(frames / FPS, 2), "size": min(width, WEB_SIZE),
        "engine": engine.name, "restore": avatar.restore, "device": avatar.device,
        "render_ms_per_frame": round(1000.0 * took / frames, 1),
    }
    avatar.close()
    print(f"{clip['id']}: {info['seconds']} s, {frames} frames, {info['render_ms_per_frame']} ms/frame "
          f"on {info['device']} (restore={info['restore']}), {mp4.stat().st_size // 1024} kB")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="clip ids to render (default: all)")
    ap.add_argument("--restore", default="gfpgan", choices=["off", "auto", "gfpgan"],
                    help="mouth restoration; gfpgan is about 1.5 s per frame on a CPU")
    a = ap.parse_args()

    known = {c["id"] for c in CLIPS}
    if a.only and set(a.only) - known:
        ap.error(f"unknown clip: {sorted(set(a.only) - known)} (have {sorted(known)})")
    done = {}
    if MANIFEST.exists():
        done = {c["id"]: c for c in json.loads(MANIFEST.read_text(encoding="utf-8"))}
    for clip in CLIPS:
        if not a.only or clip["id"] in a.only:
            done[clip["id"]] = render(clip, a.restore)
            # After every clip, so a long run that is stopped keeps what it finished.
            listed = [done[c["id"]] for c in CLIPS if c["id"] in done]
            MANIFEST.write_text(json.dumps(listed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
