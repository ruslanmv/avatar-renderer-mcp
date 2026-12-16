"""
colab/bakeoff_metrics.py — model-free metrics for the engine bake-off.

These compare talking-avatar renders WITHOUT extra model weights, so they run
anywhere OpenCV + ffmpeg exist. They are PROXIES that rank the obvious failure
modes of the old pipeline (frozen head, mouth not following speech, blur, drift
over long clips, jumps at chunk seams). They do not replace watching the videos,
and `lip_audio_corr` is not SyncNet — treat it as "does the mouth move when
there is speech", not as phoneme accuracy.

All motion values are mean absolute grey-level change per frame (0..255 scale)
inside a region fixed from the first detected face box:

    upper_face_motion   eyes/forehead band. ~0 = frozen head (old Wav2Lip path).
    mouth_motion        mouth band.
    lip_audio_corr      Pearson r between mouth motion and the audio RMS
                        envelope, best over a ±5 frame lag (lag reported).
    speech_silence_ratio mouth motion in speech frames / in silent frames.
                        ≫1 = mouth rests in pauses; ~1 = moves regardless.
    sharpness           median Laplacian variance of the face crop at 256 px.
    identity_drift      mean abs difference between the average face crop of the
                        first and the last second (crude; pose changes add to it).
    seam_jump_ratio     frame change AT chunk boundaries / typical frame change.
                        ~1 = seamless; ≫1 = visible jump every chunk.
"""
from __future__ import annotations

import subprocess
from typing import Optional

SR = 16000


def _face_box(cv2, frame):
    """Largest Haar face as (x, y, w, h), or None."""
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    side = min(frame.shape[:2])
    faces = casc.detectMultiScale(gray, 1.1, 5, minSize=(max(40, side // 8),) * 2)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return int(x), int(y), int(w), int(h)


def _audio_envelope(np, audio_path: str, n_frames: int, fps: float):
    """Per-video-frame RMS of the audio (decoded by ffmpeg) + its duration."""
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", audio_path, "-vn", "-ac", "1",
         "-ar", str(SR), "-f", "s16le", "-"],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    spf = SR / fps
    env = np.zeros(n_frames, np.float32)
    for i in range(n_frames):
        seg = pcm[int(i * spf):int((i + 1) * spf)]
        if len(seg):
            env[i] = float(np.sqrt(np.mean(seg ** 2)))
    return env, len(pcm) / SR


def _best_lag_corr(np, a, b, max_lag: int = 5):
    """Best Pearson r of a[t] vs b[t - lag]; positive lag = video trails audio."""
    best = (None, 0)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = a[lag:], b[:len(b) - lag]
        else:
            x, y = a[:lag], b[-lag:]
        n = min(len(x), len(y))
        if n < 10:
            continue
        x, y = x[:n], y[:n]
        if float(x.std()) < 1e-6 or float(y.std()) < 1e-9:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if best[0] is None or r > best[0]:
            best = (r, lag)
    return best


def video_metrics(video_path: str, audio_path: Optional[str] = None,
                  seam_frames: Optional[list] = None) -> dict:
    """Compute the bake-off metrics for one rendered video. Raises on unreadable input.

    seam_frames: indices of the first frame of every generation window after the
    first (only for candidates rendered as several windows)."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    box = None
    rois = None            # (mouth, upper, face) slices once a face is found
    prev = None
    mouth, upper, whole = [], [], []
    sharp, face_seen, face_checked = [], 0, 0
    first_faces, last_faces = [], []
    one_sec = max(1, int(round(fps)))
    n = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

        sample = n % 5 == 0
        if box is None or sample:
            found = _face_box(cv2, frame)
            if sample:
                face_checked += 1
                face_seen += found is not None
            if box is None and found is not None:
                box = found
                x, y, w, h = box
                rois = (
                    (slice(y + int(h * 0.62), y + int(h * 0.95)), slice(x + int(w * 0.25), x + int(w * 0.75))),
                    (slice(y + int(h * 0.05), y + int(h * 0.50)), slice(x + int(w * 0.10), x + int(w * 0.90))),
                    (slice(y, y + h), slice(x, x + w)),
                )

        if prev is not None:
            diff = np.abs(gray - prev)
            whole.append(float(diff.mean()))
            if rois is not None:
                mouth.append(float(diff[rois[0]].mean()))
                upper.append(float(diff[rois[1]].mean()))
            else:
                mouth.append(0.0)
                upper.append(0.0)
        prev = gray

        if rois is not None:
            crop = gray[rois[2]]
            if crop.size:
                if sample:
                    c256 = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
                    sharp.append(float(cv2.Laplacian(c256, cv2.CV_32F).var()))
                small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
                if len(first_faces) < one_sec:
                    first_faces.append(small)
                last_faces.append(small)
                if len(last_faces) > one_sec:
                    last_faces.pop(0)
        n += 1
    cap.release()
    if n == 0:
        raise RuntimeError(f"no frames decoded from {video_path}")

    mouth_a, upper_a, whole_a = (np.asarray(v, np.float32) for v in (mouth, upper, whole))
    out = {
        "width": width, "height": height, "fps": round(fps, 3), "frames": n,
        "duration_s": round(n / fps, 3),
        "face_found": box is not None,
        "face_visible_ratio": round(face_seen / max(1, face_checked), 3),
        "upper_face_motion": round(float(upper_a.mean()), 4) if len(upper_a) else None,
        "mouth_motion": round(float(mouth_a.mean()), 4) if len(mouth_a) else None,
        "sharpness": round(float(np.median(sharp)), 2) if sharp else None,
        "identity_drift": None, "lip_audio_corr": None, "lip_audio_lag_frames": None,
        "speech_silence_ratio": None, "av_duration_delta_s": None, "seam_jump_ratio": None,
    }
    if box is None:
        out["upper_face_motion"] = out["mouth_motion"] = None

    if first_faces and len(last_faces) and n >= 2 * one_sec:
        out["identity_drift"] = round(float(np.abs(
            np.mean(first_faces, axis=0) - np.mean(last_faces, axis=0)).mean()), 3)

    # whole_a[i] is the change from frame i to i+1, so a window starting at
    # frame s shows up at index s-1.
    seams = [s - 1 for s in (seam_frames or []) if 1 <= s <= len(whole_a)]
    if seams:
        typical = max(float(np.median(whole_a)), 1e-6)
        out["seam_jump_ratio"] = round(float(np.mean(whole_a[seams])) / typical, 2)

    if audio_path:
        env, audio_dur = _audio_envelope(np, audio_path, n, fps)
        out["av_duration_delta_s"] = round(n / fps - audio_dur, 3)
        if box is not None and len(mouth_a) >= 10:
            # mouth_a[i] is the change INTO frame i+1 → align with env[1:].
            r, lag = _best_lag_corr(np, mouth_a, env[1:])
            if r is not None:
                out["lip_audio_corr"] = round(r, 3)
                out["lip_audio_lag_frames"] = int(lag)
            e = env[1:]
            peak = float(e.max()) if len(e) else 0.0
            if peak > 0:
                speech, silent = e >= 0.12 * peak, e < 0.05 * peak
                if speech.sum() >= 5 and silent.sum() >= 5:
                    out["speech_silence_ratio"] = round(
                        float(mouth_a[speech].mean()) / max(float(mouth_a[silent].mean()), 1e-3), 2)
    return out
