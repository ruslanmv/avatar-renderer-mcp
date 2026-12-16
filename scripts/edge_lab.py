#!/usr/bin/env python3
"""
edge_lab.py — a bench for the part of the avatar people notice first: edges.

It renders (or loads) the same short performance through several *connectors*
and measures each result against the portrait it was made from:

    live:<engine>[?option=value&…]   a live engine from app.live, with options
                                     passed to engine.open(), e.g.
                                       live:wav2lip_stream?restore=off
                                       live:wav2lip_stream?restore=gfpgan
    offline:<method>                 an offline method of app.render.render_method
                                     (wav2lip_fast, fullface, musetalk, …)
    video:<file>[?source=<image>]    any recording: an older demo, another
                                     product's output, a generated reference.
                                     Without source= its first frame is taken as
                                     the still it is compared with.
                                       &trace=<dir>   the folder live_demo.py --trace-dir wrote for it:
                                                      the avatar's and the user's audio, separately,
                                                      and the sentence starts
                                       &audio=<wav>   the avatar's voice alone   &user=<wav>  the user's
                                     Without any of these the recording's own sound track says when
                                     somebody speaks — it cannot say who, and the report says so.

    python scripts/edge_lab.py                                   # baseline against restored
    python scripts/edge_lab.py --clip v3=live:wav2lip_stream?restore=off \\
                               --clip v4=live:wav2lip_stream?restore=gfpgan \\
                               --clip reference=video:output/live_demo/demo_fixed.mp4

Live and offline clips are rendered as fast as the machine goes, not in real
time: this measures how the picture looks. How long an answer takes is measured
by scripts/live_demo.py.

What is measured (every frame is first aligned to the still, so head motion
does not count as a difference):

    lip edge        how crisp the mouth is: its fine detail against the broader shapes it
                    sits on, × the still                                         (1 = as crisp)
    texture         fine skin detail kept on the upper lip, chin and cheeks, × the still
    patch           lower-face detail against forehead detail, × the still: below 1 the
                    mouth region reads as a smooth patch on a sharp face
    flicker         frame-to-frame change of fine detail on skin that is not the mouth
    mouth jitter    frame-to-frame jerk inside the mouth (second difference)
    background      how much the wall moves (top corners and beside the head)
    magenta         share of dark mouth pixels that are purple (a lip-model artefact)
    ms/frame        cost of the engine (live and offline connectors)

Then the conversation checks of app/live/qa.py, over the whole recording, with
"speaking" taken from the audio and not from how the mouth looks: do the lips
move with the avatar's voice (and how late), do they rest while the user talks,
does anything move relative to the torso or is the picture only being slid
about, does the background stay put, is there a jump between sentences. What
cannot be measured on this machine is printed as n/a with the reason — joints
need MediaPipe and POSE_LANDMARKER_TASK=<pose_landmarker.task>, identity needs a
face-embedding model, preference needs people (--ratings).

Output, in --out (default output/edge_lab): <name>.mp4 for rendered clips,
crops.png (mouth close-ups, one row per clip), report.json, report.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qsl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FPS = 25
DEFAULT_LINES = [
    "[warm] Sure, happy to help.",
    "[neutral] I can answer questions, explain things and help you get tasks done.",
    "[sorry] I'm sorry, I can not make phone calls yet.",
    "[curious] What would you like to start with?",
]
DEFAULT_CLIPS = ["baseline=live:wav2lip_stream?restore=off", "restored=live:wav2lip_stream?restore=gfpgan"]
# Regions, as fractions of the face rectangle (x0, x1, y0, y1).
ZONES = {
    "mouth": (0.25, 0.75, 0.68, 0.92),
    "upper_lip": (0.30, 0.70, 0.60, 0.69),
    "chin": (0.30, 0.70, 0.92, 1.03),
    "cheek_l": (0.08, 0.24, 0.55, 0.80),
    "cheek_r": (0.76, 0.92, 0.55, 0.80),
    "forehead": (0.25, 0.75, 0.05, 0.22),
}
TALK = [  # conversation checks: key, heading
    ("lips", "lips"), ("mouth_activity_speech", "mouth, avatar speaking"), ("lip_audio_corr", "lip↔voice r"),
    ("lip_audio_lag_ms", "lag ms"), ("listening", "listening"), ("mouth_activity_listening", "mouth, user speaking"),
    ("head_vs_torso_pct", "head vs torso %"), ("torso_nonrigid_pct", "torso bends %"),
    ("global_motion_pct", "slides %"), ("limb_travel_pct", "limb travel %"), ("body_articulation", "body"),
    ("background_drift_pct", "background %"), ("seam_jump_ratio", "seam"), ("sharpness_last_vs_first", "last/first"),
]
COLUMNS = [  # key, heading, better
    ("lip_edge", "lip edge", "→1"), ("texture_upper_lip", "upper lip", "→1"), ("texture_chin", "chin", "→1"),
    ("texture_cheeks", "cheeks", "→1"), ("patch", "patch", "→1"), ("flicker", "flicker", "↓"),
    ("mouth_jitter", "mouth jitter", "↓"), ("background", "background", "↓"), ("magenta_pct", "magenta %", "↓"),
    ("ms_per_frame", "ms/frame", "↓"),
]


def _value(text: str):
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_clip(spec: str):
    """'name=kind:target?opt=val' → (name, kind, target, options)."""
    name, _, rest = spec.partition("=")
    kind, _, rest = rest.partition(":")
    target, _, query = rest.partition("?")
    if not name or kind not in ("live", "offline", "video") or not target:
        raise SystemExit(f"bad --clip {spec!r}: expected name=live:<engine> | offline:<method> | video:<file>")
    return name, kind, target, {k: _value(v) for k, v in parse_qsl(query)}


# ── the performance every engine is given ────────────────────────────────────
def voices(lines, voice, cache: Path):
    """[(spoken text, audio@24k, Direction)] — synthesised once, then kept."""
    import numpy as np

    from app.live.direction import direct, split_tag
    from app.live.providers import FrozenTTS
    from app.live.session import OUT_RATE

    tts, out = FrozenTTS(cache, voice), []                # the same samples for every clip and every run
    for line in lines:
        tone, spoken = split_tag(line)
        audio, words = tts.synthesize_timed(spoken)
        out.append((spoken, np.asarray(audio, np.float32), direct(spoken, audio, OUT_RATE, words, emotion=tone)))
    return out


def read_audio(path, rate: int = 16000):
    """Mono float32 at `rate` from a sound or video file; None if it has no sound."""
    import numpy as np

    done = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate),
                           "-f", "f32le", "pipe:1"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    pcm = np.frombuffer(done.stdout, np.float32)
    return pcm.copy() if done.returncode == 0 and len(pcm) else None


def resample(pcm, src: int, dst: int):
    import numpy as np

    if src == dst or not len(pcm):
        return pcm
    try:
        import librosa
        return librosa.resample(pcm, orig_sr=src, target_sr=dst).astype(np.float32)
    except ImportError:
        n = int(round(len(pcm) * dst / float(src)))
        return np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)


def encode(frames, audio, rate, path: Path) -> None:
    import numpy as np

    h, w = frames[0].shape[:2]
    wav = path.with_suffix(".wav")
    import wave
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    p = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
         "-i", "pipe:0", "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg could not write {path}")
    wav.unlink(missing_ok=True)


# ── connectors ───────────────────────────────────────────────────────────────
def render_live(engine_name, options, portrait, script, out_path: Path):
    """The script through a live engine: idle, each sentence performed, idle."""
    import numpy as np

    from app.live import live_registry
    from app.live.session import OUT_PER_FRAME, OUT_RATE

    session = live_registry.get(engine_name).open(str(portrait), **options)
    frames, speaking, track, starts = [], [], [], []

    def idle(n):
        for _ in range(n):
            frames.append(session.present(None, mode="idle"))
            speaking.append(False)
            track.append(np.zeros(OUT_PER_FRAME, np.float32))

    idle(FPS)
    spent = count = 0
    for _, voice, direction in script:
        n = int(np.ceil(len(voice) / float(OUT_PER_FRAME)))
        voice = np.concatenate([voice, np.zeros(n * OUT_PER_FRAME - len(voice), np.float32)])
        pcm16 = resample(voice, OUT_RATE, 16000)
        t = time.time()
        rendered = list(session.feed(pcm16, final=True, direction=direction))
        spent, count = spent + time.time() - t, count + len(rendered)
        if [f.index for f in rendered] != list(range(n)):  # the mouth would not belong to the voice
            session.close()
            raise RuntimeError(f"the engine returned {len(rendered)} frames for {n} frames of audio "
                               f"(numbered {[f.index for f in rendered][:3]}…)")
        session.perform(direction)
        starts.append(len(frames))
        for k, fr in enumerate(rendered):
            frames.append(session.present(fr, mode="speaking"))
            speaking.append(True)
            track.append(voice[k * OUT_PER_FRAME:(k + 1) * OUT_PER_FRAME])
        idle(10)
    idle(FPS)
    audio = np.concatenate(track)
    info = {"ms_per_frame": round(1000.0 * spent / max(1, count), 1), "running": getattr(session, "restore", None),
            "avatar_audio": resample(audio, OUT_RATE, 16000), "seams": starts, "speech_from": "avatar_audio"}
    session.close()
    encode(frames, audio, OUT_RATE, out_path)
    return frames, speaking, info


def render_offline(method, options, portrait, script, out_path: Path):
    import numpy as np
    import wave

    from app.live.session import OUT_RATE
    from app.render import render_method

    audio = np.concatenate([np.concatenate([v, np.zeros(OUT_RATE // 3, np.float32)]) for _, v, _ in script])
    wav = out_path.with_suffix(".in.wav")
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(OUT_RATE)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    t = time.time()
    render_method(method, face_image=str(portrait), audio=str(wav), out_path=str(out_path), **options)
    frames = load_video(out_path)
    wav.unlink(missing_ok=True)
    return frames, None, {"ms_per_frame": round(1000.0 * (time.time() - t) / max(1, len(frames)), 1),
                          "avatar_audio": resample(audio, OUT_RATE, 16000), "speech_from": "avatar_audio"}


def video_sources(path: Path, options: dict) -> dict:
    """Whose voice is where, for a recording: from its trace folder, from separate
    files, or — last resort, and labelled — from its own mixed sound track."""
    if options.get("trace"):
        from app.live import trace as tracing

        t = tracing.load(find(options["trace"]))
        return {"avatar_audio": read_audio(t["avatar_wav"]), "user_audio": read_audio(t["user_wav"]),
                "seams": t["sentence_starts"], "speech_from": "avatar_audio",
                "summary": t["run"].get("summary"), "run": {k: t["run"].get(k) for k in (
                    "engine", "engine_options", "variant", "fixture", "commit", "paced_to_real_time")}}
    if options.get("audio"):
        user = read_audio(find(options["user"])) if options.get("user") else None
        return {"avatar_audio": read_audio(find(options["audio"])), "user_audio": user, "speech_from": "avatar_audio"}
    own = read_audio(path)
    if own is None:
        return {}
    return {"avatar_audio": own, "speech_from": "sound track of the video (cannot tell the user's voice from the avatar's)"}


def find(path) -> Path:
    """A path as given, or — if that does not exist — relative to the repository."""
    p = Path(path)
    return p if p.exists() or p.is_absolute() else ROOT / p


def load_video(path: Path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[:f.shape[1]] if f.shape[0] > f.shape[1] else f)   # a caption strip under a square picture
    if not frames:
        raise SystemExit(f"no frames in {path}")
    return frames


# ── measurement ──────────────────────────────────────────────────────────────
def measure(frames, still, speaking=None):
    """Edge metrics of `frames` against `still` (same framing). Returns (metrics, mouth crops)."""
    import cv2
    import numpy as np

    from app.lipsync import _detect_face_rect

    h, w = frames[0].shape[:2]
    if still.shape[:2] != (h, w):
        still = cv2.resize(still, (w, h), interpolation=cv2.INTER_AREA)
    rect = _detect_face_rect(still)
    if rect is None:
        raise RuntimeError("no face found in the still")
    fx, fy, fw, fh = rect
    # Only the face is kept per frame (every zone and the close-up lie inside it):
    # a minute of full frames, aligned, does not fit in memory.
    top, left = max(0, fy), max(0, fx)
    face = (slice(top, min(h, fy + int(1.08 * fh))), slice(left, min(w, fx + fw)))

    def zone(name):                               # within the face region
        x0, x1, y0, y1 = ZONES[name]
        return (slice(max(0, fy + int(y0 * fh)) - top, min(h, fy + int(y1 * fh)) - top),
                slice(max(0, fx + int(x0 * fw)) - left, min(w, fx + int(x1 * fw)) - left))

    g0 = cv2.cvtColor(still, cv2.COLOR_BGR2GRAY)
    seed = np.zeros((h, w), np.uint8)
    seed[fy + int(0.15 * fh):fy + int(0.58 * fh), fx + int(0.08 * fw):fx + int(0.92 * fw)] = 255
    p0 = cv2.goodFeaturesToTrack(g0, 150, 0.01, 6, mask=seed)
    fine = max(1.0, fw / 200.0)

    def detail(img):                              # fine detail of the brightness
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g - cv2.GaussianBlur(g, (0, 0), fine)

    def edges(img):
        """Crispness of the mouth: fine detail (borders, lip texture) against the
        broader shapes it sits on. A ratio of the two, so a dark open mouth does
        not count as sharp for being dark, and a redrawn mouth is not marked down
        for having a different shape — only for being soft."""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mid = cv2.GaussianBlur(g, (0, 0), fine)
        broad = cv2.GaussianBlur(g, (0, 0), 4.0 * fine)
        return float((g - mid)[zone("mouth")].std() / max(1e-6, (mid - broad)[zone("mouth")].std()))

    k = max(8, int(0.06 * w))                     # wall patches: top corners, and beside the head
    spots = [(slice(0, k), slice(0, k)), (slice(0, k), slice(w - k, w))]
    for x0 in (fx - int(0.75 * fw), fx + int(1.45 * fw)):
        if 0 <= x0 and x0 + int(0.3 * fw) <= w:
            spots.append((slice(fy, fy + int(0.6 * fh)), slice(x0, x0 + int(0.3 * fw))))
    walls = [[] for _ in spots]
    still_face = still[face]
    aligned, rolls, shifts = [], [], []
    for f in frames:
        p, st, _ = cv2.calcOpticalFlowPyrLK(g0, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), p0, None,
                                            winSize=(31, 31), maxLevel=4)
        ok = st.ravel() == 1
        m = cv2.estimateAffinePartial2D(p[ok], p0[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)[0] \
            if ok.sum() >= 6 else None
        if m is None:
            m = np.float32([[1, 0, 0], [0, 1, 0]])
        aligned.append(cv2.warpAffine(f, m, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)[face].copy())
        rolls.append(float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))))
        shifts.append(float(m[0, 2]))
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for patch, spot in zip(walls, spots):
            patch.append(gray[spot])

    low0 = cv2.GaussianBlur(still_face.astype(np.float32), (0, 0), 3)[zone("mouth")]
    moved = [float(np.abs(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 3)[zone("mouth")] - low0).mean())
             for a in aligned]
    if speaking is None:                          # a mouth that differs from the still is a mouth in use
        speaking = [m > max(4.0, 0.5 * float(np.percentile(moved, 90))) for m in moved]
    idx = [i for i, s in enumerate(speaking) if s]
    if len(idx) < 3:
        raise RuntimeError("no speaking frames found")

    d0 = detail(still_face)
    tex0 = {z: float(d0[zone(z)].std()) for z in ZONES}
    det = {i: detail(aligned[i]) for i in idx}
    tex = {z: float(np.mean([det[i][zone(z)].std() for i in idx])) / max(1e-6, tex0[z]) for z in ZONES}
    cheeks = (tex["cheek_l"] + tex["cheek_r"]) / 2.0
    lower = (tex["upper_lip"] + tex["chin"]) / 2.0
    pairs = [(i, j) for i, j in zip(idx, idx[1:]) if j == i + 1]
    skin = ("upper_lip", "chin", "cheek_l", "cheek_r")
    flicker = float(np.mean([np.mean([np.abs(det[j][zone(z)] - det[i][zone(z)]).mean() for z in skin])
                             for i, j in pairs])) if pairs else 0.0
    gray = {i: cv2.cvtColor(aligned[i], cv2.COLOR_BGR2GRAY).astype(np.float32)[zone("mouth")] for i in idx}
    triples = [(i, i + 1, i + 2) for i in idx if i + 1 in gray and i + 2 in gray]
    jitter = float(np.mean([np.abs(gray[a] - 2 * gray[b] + gray[c]).mean() for a, b, c in triples])) if triples else 0.0

    background = float(np.mean([np.stack(p).astype(np.float32).std(axis=0).mean() for p in walls]))

    purple = []
    for i in idx:
        b, g, r = [aligned[i][zone("mouth")][..., c].astype(np.int16) for c in range(3)]
        dark = np.maximum(np.maximum(b, g), r) < 140
        purple.append(100.0 * float(((b > g + 20) & (r > g + 20) & dark).mean()))

    metrics = {
        "frames": len(frames), "speaking_frames": len(idx), "face_px": int(fw),
        "lip_edge": round(float(np.mean([edges(aligned[i]) for i in idx])) / max(1e-6, edges(still_face)), 3),
        "texture_upper_lip": round(tex["upper_lip"], 3), "texture_chin": round(tex["chin"], 3),
        "texture_cheeks": round(cheeks, 3), "texture_forehead": round(tex["forehead"], 3),
        "patch": round(lower / max(1e-6, tex["forehead"]), 3),
        "flicker": round(flicker, 3), "mouth_jitter": round(jitter, 3), "background": round(background, 3),
        "magenta_pct": round(float(np.mean(purple)), 2),
        "head_roll_range_deg": round(float(np.percentile(rolls, 98) - np.percentile(rolls, 2)), 2),
        "head_shift_range_pct": round(100.0 * float(np.percentile(shifts, 98) - np.percentile(shifts, 2)) / fw, 2),
    }
    box = (slice(max(0, fy + int(0.58 * fh)) - top, min(h, fy + int(1.06 * fh)) - top),
           slice(max(0, fx + int(0.16 * fw)) - left, min(w, fx + int(0.84 * fw)) - left))
    show = [idx[int(round(q * (len(idx) - 1)))] for q in (0.1, 0.3, 0.5, 0.7, 0.9)]
    crops = [still_face[box]] + [aligned[i][box] for i in show]
    return metrics, crops


def report(results, out: Path, portrait, lines) -> None:
    import cv2
    import numpy as np

    rows = []
    for name, r in results.items():
        tiles = [cv2.resize(c, (300, 212), interpolation=cv2.INTER_CUBIC) for c in r["crops"]]
        strip = np.hstack(tiles)
        cv2.putText(strip, f"{name}   (left: the still)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(strip, f"{name}   (left: the still)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(strip)
    cv2.imwrite(str(out / "crops.png"), np.vstack(rows))
    data = {name: {k: v for k, v in r.items() if k != "crops"} for name, r in results.items()}
    try:                                          # inside the repository: relative, so a report names no home folder
        portrait = Path(portrait).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        portrait = Path(portrait).name
    (out / "report.json").write_text(json.dumps({"portrait": str(portrait), "lines": lines, "clips": data}, indent=1),
                                     encoding="utf-8")
    md = ["# Edge lab", "", f"Portrait: `{portrait}`", "",
          "| clip | " + " | ".join(f"{h} {b}" for _, h, b in COLUMNS) + " |", "|---|" + "---|" * len(COLUMNS)]
    for name, r in data.items():
        m = r["metrics"]
        md.append(f"| {name} | " + " | ".join("–" if m.get(k) is None else str(m[k]) for k, _, _ in COLUMNS) + " |")
    md += ["", "→1: the closer to 1 the more it looks like the still. ↓: lower is better. Texture columns are "
               "fine-detail energy relative to the still; `patch` is lower-face detail relative to forehead detail.", ""]
    for name, r in data.items():
        md.append(f"- **{name}** — `{r['spec']}`" + (f", running: {r['running']}" if r.get("running") else "")
                  + f", {r['metrics']['speaking_frames']} speaking frames of {r['metrics']['frames']}"
                  + (f", compared with {r['still']}" if r.get("still") else ""))
    md += ["", "Mouth close-ups, aligned to the still: `crops.png`."]

    show = lambda v: "n/a" if v is None else str(v)       # noqa: E731
    md += ["", "## Conversation checks", "",
           "Whole recording. Speech is taken from the audio named under each clip. `n/a` = not measured here "
           "(reason below) — it is not a pass.", "",
           "| clip | " + " | ".join(h for _, h in TALK) + " |", "|---|" + "---|" * len(TALK)]
    for name, r in data.items():
        c = r.get("conversation") or {}
        v = c.get("verdicts") or {}
        md.append(f"| {name} | " + " | ".join(
            ("**fail**" if v.get(k) == "fail" else show(v.get(k))) if k in ("lips", "listening", "body_articulation")
            else show(c.get(k)) for k, _ in TALK) + " |")
    md += ["", "lips: the mouth moves with the avatar's own voice (mouth activity is grey levels of change per frame "
               "beyond the forehead's; r and lag are mouth opening against loudness — a proxy, not SyncNet, and an "
               "opening mouth naturally leads its sound, so compare lags between clips, not with 0). listening: the "
               "mouth rests while the user talks. head vs torso / torso bends / slides: motion relative to the torso, "
               "deformation of the torso, and motion of the whole person, in % of face width. body: fails when "
               "nothing moves relative to the torso; passes only on joints seen by a pose model.", ""]
    for name, r in data.items():
        c = r.get("conversation")
        if not c:
            md.append(f"- **{name}** — conversation checks failed: {r.get('conversation_error') or r.get('error')}")
            continue
        md.append(f"- **{name}** — speech from: {c['speech_mask_source']}; {c['speaking_frames']} avatar-speech frames"
                  + (f", {c['user_speaking_frames']} user-speech frames" if c.get("user_speaking_frames") is not None else "")
                  + f" of {c['frames']}. Not measured: "
                  + "; ".join(f"{k} ({why})" for k, why in sorted(c["unavailable"].items())) + ".")
        if r.get("latency"):
            s = r["latency"]
            warm = (s.get("render_ms_per_frame") or {}).get("warm") or {}
            first = (s.get("audio_to_first_frame_ms") or {}).get("warm") or {}
            md.append(f"  - live path: render warm {show(warm.get('mean'))} ms/frame ({show(s.get('render_fps_warm'))} fps), "
                      f"audio ready → first frame warm p95 {show(first.get('p95'))} ms, end of user speech → reply "
                      f"{show(s.get('end_of_speech_to_reply_each_ms'))} ms, stalled mid-sentence {s.get('stalled_mid_sentence')}, "
                      f"frames paired with their audio: {s.get('frames_paired_with_their_audio')}")
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", action="append", help="name=connector (repeat). Default: baseline and restored.")
    ap.add_argument("--portrait", default=str(ROOT / "notebook_assets" / "avatars" / "professional.png"))
    ap.add_argument("--line", action="append", help="a sentence to perform (repeat); may start with a tone tag")
    ap.add_argument("--fixture", default=None,
                    help="perform the avatar's answer of a fixture from app/live/fixtures.py, on its frozen audio")
    ap.add_argument("--voice", default=None)
    ap.add_argument("--audio-cache", default=None, help="folder of frozen synthesised audio (default: <out>/cache)")
    ap.add_argument("--out", default=str(ROOT / "output" / "edge_lab"))
    ap.add_argument("--ratings", default=None,
                    help="json of human ratings per clip name, copied into the report as human_rating")
    a = ap.parse_args()

    import cv2

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    portrait = find(a.portrait)
    still = cv2.imread(str(portrait))
    if still is None:
        raise SystemExit(f"cannot read {portrait}")
    lines, cache = a.line or DEFAULT_LINES, Path(a.audio_cache) if a.audio_cache else out / "cache"
    if a.fixture:                                 # the same sentences, voice and samples as live_demo.py --fixture
        from app.live import fixtures
        from app.live.session import sentences

        lines = list(sentences([fixtures.turn(a.fixture)["reply"]]))
        a.voice, cache = a.voice or fixtures.AVATAR_VOICE, Path(a.audio_cache) if a.audio_cache else fixtures.CACHE
    clips = [parse_clip(c) for c in (a.clip or DEFAULT_CLIPS)]
    script = voices(lines, a.voice, cache) if any(k != "video" for _, k, _, _ in clips) else None
    ratings = json.loads(find(a.ratings).read_text(encoding="utf-8")) if a.ratings else {}
    from app.live import qa

    results = {}
    for name, kind, target, options in clips:
        print(f"[{name}] {kind}:{target} {options or ''}", flush=True)
        info, speaking, ref, ref_name = {}, None, still, None
        try:
            if kind == "live":
                frames, speaking, info = render_live(target, options, portrait, script, out / f"{name}.mp4")
            elif kind == "offline":
                frames, speaking, info = render_offline(target, options, portrait, script, out / f"{name}.mp4")
            else:
                frames = load_video(find(target))
                info = video_sources(find(target), options)
                if info.get("speech_from") == "avatar_audio":     # who speaks is known: no guessing from the mouth
                    speaking = list(qa.speech_mask(info["avatar_audio"], 16000, len(frames), FPS)[0])
                source = options.get("source")
                if source:
                    ref, ref_name = cv2.imread(str(find(source))), str(source)
                    if ref is None:
                        raise RuntimeError(f"cannot read {source}")
                else:
                    ref, ref_name = frames[0], "its own first frame"
            metrics, crops = measure(frames, ref, speaking)
        except Exception as exc:  # noqa: BLE001 — one connector failing must not hide the others; it is reported
            print(f"[{name}] FAILED: {exc}", flush=True)
            results[name] = {"spec": f"{kind}:{target}", "error": str(exc), "metrics": {"frames": 0, "speaking_frames": 0},
                             "crops": [still[:8, :8]] * 6}
            continue
        metrics["ms_per_frame"] = info.get("ms_per_frame")
        metrics["speaking_from"] = ("avatar audio" if kind == "video" and speaking is not None else
                                    "the engine's sentence frames" if speaking is not None else
                                    "mouth differs from the still (a guess)")
        results[name] = {"spec": f"{kind}:{target}" + ("?" + "&".join(f"{k}={v}" for k, v in options.items()) if options else ""),
                         "running": info.get("running"), "still": ref_name, "metrics": metrics, "crops": crops,
                         "latency": info.get("summary"), "run": info.get("run")}
        print("   " + "  ".join(f"{h}={metrics.get(k)}" for k, h, _ in COLUMNS), flush=True)
        try:
            talk = qa.conversation_metrics(
                frames, ref, fps=FPS, avatar_audio=info.get("avatar_audio"), user_audio=info.get("user_audio"),
                speaking_source=info.get("speech_from"), seams=info.get("seams"), keypoints=qa.pose_keypoints(frames))
            if name in ratings:
                talk["human_rating"] = ratings[name]
                talk["unavailable"].pop("human_rating", None)
            results[name]["conversation"] = talk
            print("   " + "  ".join(f"{h}={talk['verdicts'].get(k, talk.get(k))}" for k, h in TALK), flush=True)
        except Exception as exc:  # noqa: BLE001 — reported in the table, and the run exits non-zero
            print(f"[{name}] conversation checks FAILED: {exc}", flush=True)
            results[name]["conversation_error"] = str(exc)

    report(results, out, portrait, lines)
    print(f"\n{out / 'report.md'}\n{out / 'crops.png'}")
    return 1 if any("error" in r or "conversation_error" in r for r in results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
