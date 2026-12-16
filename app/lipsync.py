"""
lipsync.py — In-process Wav2Lip lip-sync (GPU-friendly, for the ZeroGPU Space).

Produces a *talking* face (mouth motion synced to audio) from a single portrait
image + an audio clip, WITHOUT FOMM/SadTalker and without subprocesses (so it
actually uses the GPU that ZeroGPU attaches inside @spaces.GPU).

Approach (adapted from Rudrabha/Wav2Lip inference):
  1. Lazily set up Wav2Lip: clone the repo (for its `audio` + model defs) and
     download `wav2lip_gan.pth` from the ruslanmv/avatar-renderer model repo.
  2. Detect the face box once with OpenCV's bundled Haar cascade (no s3fd weights).
  3. Build mel chunks (one per output frame) using Wav2Lip's own audio module so
     the spectrogram matches training.
  4. Run the Wav2Lip model in-process (GPU if available) on a tight face crop
     and blend only the predicted mouth region back into the portrait through a
     feathered mask, frame by frame.
  5. Encode frames + original audio to MP4 via ffmpeg.

Any failure raises, and the caller (app.render.render) falls back to the safe
ffmpeg renderer so the product never hard-fails.
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .wav2lip_compat import patch_wav2lip_audio_for_librosa

log = logging.getLogger("avatar-renderer.lipsync")

WAV2LIP_REPO = os.getenv("WAV2LIP_REPO", "https://github.com/Rudrabha/Wav2Lip")
WAV2LIP_DIR = Path(os.getenv("WAV2LIP_DIR", "/tmp/Wav2Lip"))
LIPSYNC_CACHE = Path(os.getenv("LIPSYNC_CACHE", "/tmp/lipsync_models"))
MODEL_HF_REPO = os.getenv("LIPSYNC_HF_REPO", "ruslanmv/avatar-renderer")
MODEL_HF_FILE = os.getenv("LIPSYNC_HF_FILE", "wav2lip/wav2lip_gan.pth")

IMG_SIZE = 96            # Wav2Lip face crop size
MEL_STEP_SIZE = 16
FPS = 25

# Geometry, all as fractions of the Haar face rect (x, y, w, h).
# Model crop = the rect plus (top, bottom, left, right) padding. Extended at the
# bottom so the chin is inside the crop, trimmed at the sides (the Haar rect is
# wider than the detector crops Wav2Lip was trained on).
CROP_PAD = (0.0, 0.12, -0.08, -0.08)
# Mouth blend region (left, top, right, bottom): the feathered area and the hard
# core that is always 100% generated. The core sits 2.5 feather-sigmas inside the
# region, where the feather has already reached ~1, so it adds no visible edge.
MOUTH_REGION = (0.20, 0.60, 0.80, 1.04)
MOUTH_CORE = (0.30, 0.70, 0.70, 0.94)
MOUTH_FEATHER = 0.04      # Gaussian sigma of the feather
CROP_EDGE_FEATHER = 0.08  # the mask ramps to 0 over this distance from the crop border

# Remove "mouth-within-a-mouth" remnants before restoration. Default OFF: the
# hard mouth-core mask already prevents the double-lip artifact, and the cleanup
# darkening can smudge lips/chin. Enable only for problematic smiley sources.
_MOUTH_CLEANUP = os.getenv("LIPSYNC_MOUTH_CLEANUP", "0") == "1"


def _cleanup_frame(frame, face_box=None):
    """Lazy wrapper around the mouth-artifact cleanup (avoids import cost upfront)."""
    from .enhancements.mouth_artifact_cleanup import cleanup_frame as _cf

    return _cf(frame, face_box=face_box)


def _setup() -> Path:
    """Clone Wav2Lip code + fetch the checkpoint. Returns the checkpoint path."""
    if not (WAV2LIP_DIR / "models" / "wav2lip.py").exists():
        log.info("Cloning Wav2Lip into %s", WAV2LIP_DIR)
        subprocess.run(
            ["git", "clone", "--depth=1", WAV2LIP_REPO, str(WAV2LIP_DIR)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
    if str(WAV2LIP_DIR) not in sys.path:
        sys.path.insert(0, str(WAV2LIP_DIR))

    # Make Wav2Lip's audio.py compatible with modern librosa (>=0.10), which made
    # librosa.filters.mel keyword-only. The repo calls it positionally.
    patch_wav2lip_audio_for_librosa(WAV2LIP_DIR)

    LIPSYNC_CACHE.mkdir(parents=True, exist_ok=True)
    ckpt = LIPSYNC_CACHE / "wav2lip_gan.pth"
    if not ckpt.exists():
        from huggingface_hub import hf_hub_download
        log.info("Downloading %s from %s", MODEL_HF_FILE, MODEL_HF_REPO)
        p = hf_hub_download(repo_id=MODEL_HF_REPO, filename=MODEL_HF_FILE, repo_type="model")
        import shutil
        shutil.copy(p, ckpt)
    return ckpt


def ensure_setup() -> bool:
    """Pre-clone the repo + download weights (call at startup, outside the GPU
    window) so the first GPU inference doesn't spend its budget downloading."""
    try:
        _setup()
        return True
    except Exception as exc:
        log.warning("Wav2Lip setup not ready: %s", exc)
        return False


def _detect_face_rect(img):
    """Largest Haar face as (x, y, w, h), or None when no face is found."""
    import cv2

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    # Cast to plain python ints — numpy ints break cv2 geometry calls
    # (cv2.ellipse / getRotationMatrix2D raise "Can't parse 'center'").
    return int(x), int(y), int(fw), int(fh)


def _detect_face_box(img, pad: float = 0.25):
    """Return (x1, y1, x2, y2) padded face box via OpenCV Haar; whole image if none.

    This is the loose box (25% padding) used by reports/overlays. The lip-sync
    model does NOT get this box — see _model_crop_box.
    """
    h, w = img.shape[:2]
    rect = _detect_face_rect(img)
    if rect is None:
        return 0, 0, w, h
    x, y, fw, fh = rect
    px, py = int(fw * pad), int(fh * pad)
    return max(0, x - px), max(0, y - py), min(w, x + fw + px), min(h, y + fh + py)


def _model_crop_box(rect, shape, pad=None):
    """Tight crop fed to Wav2Lip: the Haar face rect plus CROP_PAD, clipped.

    Wav2Lip was trained on tight detector crops, so the face has to fill the
    96px input. A loose box makes the model draw a mouth that is too large for
    the face and spends most of the 96px on hair and background.
    """
    h, w = shape[:2]
    x, y, fw, fh = rect
    top, bottom, left, right = CROP_PAD if pad is None else pad
    return (
        max(0, x - int(round(fw * left))), max(0, y - int(round(fh * top))),
        min(w, x + fw + int(round(fw * right))), min(h, y + fh + int(round(fh * bottom))),
    )


def _mouth_blend_mask(shape, rect, crop):
    """Full-image float mask (H, W, 1) for blending the generated mouth in.

    1.0 over the mouth (a hard core, so the source's closed mouth can never show
    through — the "mouth-within-a-mouth" artifact), feathered into the
    surrounding skin, 0.0 everywhere else. A ramp forces it to exactly 0 at the
    crop border, so no rectangular seam can appear whatever the crop is.
    Everything outside the mask (eyes, glasses, hair, background) stays the
    original pixels.
    """
    import cv2
    import numpy as np

    h, w = shape[:2]
    fx, fy, fw, fh = rect
    x1, y1, x2, y2 = crop

    def _box(left, top, right, bottom):
        m = np.zeros((h, w), np.float32)
        xa, xb = max(x1, fx + int(fw * left)), min(x2, fx + int(fw * right))
        ya, yb = max(y1, fy + int(fh * top)), min(y2, fy + int(fh * bottom))
        if xb > xa and yb > ya:
            m[ya:yb, xa:xb] = 1.0
        return m

    soft = cv2.GaussianBlur(
        _box(*MOUTH_REGION), (0, 0),
        sigmaX=max(2.0, fw * MOUTH_FEATHER), sigmaY=max(2.0, fh * MOUTH_FEATHER),
    )
    mask = np.clip(np.maximum(soft, _box(*MOUTH_CORE)), 0.0, 1.0)  # blur can overshoot 1 by float error

    edge = max(4.0, fw * CROP_EDGE_FEATHER)
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    dist = np.minimum(np.minimum(xs - x1, (x2 - 1) - xs), np.minimum(ys - y1, (y2 - 1) - ys))
    t = np.clip(dist / edge, 0.0, 1.0)
    mask = mask * (t * t * (3.0 - 2.0 * t))
    # Drop the far Gaussian tail (under one grey level of effect) so pixels away
    # from the mouth are bit-identical to the source.
    mask[mask < 1.0 / 255.0] = 0.0
    return mask[..., None]


def _speech_gate(silent, min_pause: int = 4, ramp: int = 2):
    """Per-frame weight of the generated mouth: 1.0 while speaking, 0.0 in pauses.

    A "pause" shorter than min_pause frames inside speech is a quiet consonant,
    not a pause: dropping to the source mouth for it makes the mouth flicker, so
    it counts as speech. Around real pauses the weight ramps over `ramp` frames,
    so the mouth cross-fades to the resting face instead of popping.
    """
    n = len(silent)
    speak = [not s for s in silent]
    i = 0
    while i < n:
        if speak[i]:
            i += 1
            continue
        j = i
        while j < n and not speak[j]:
            j += 1
        if 0 < i and j < n and j - i < min_pause:
            speak[i:j] = [True] * (j - i)
        i = j

    gate = [1.0 if sp else 0.0 for sp in speak]
    spoken = [k for k, sp in enumerate(speak) if sp]
    if ramp > 0 and spoken:
        for k in range(n):
            if not speak[k]:
                dist = min(abs(k - q) for q in spoken)
                gate[k] = max(0.0, 1.0 - dist / float(ramp + 1))
    return gate


def _get_gfpgan(device: str):
    """Return a GFPGAN restorer (sharpens the Wav2Lip mouth/face), or None."""
    try:
        # basicsr (a GFPGAN dep) imports torchvision.transforms.functional_tensor,
        # removed in torchvision>=0.17. Alias it to functional before importing.
        import sys
        try:
            import torchvision.transforms.functional_tensor  # noqa: F401
        except Exception:
            import torchvision.transforms.functional as _F
            sys.modules["torchvision.transforms.functional_tensor"] = _F

        from gfpgan import GFPGANer
        from huggingface_hub import hf_hub_download

        weights = LIPSYNC_CACHE / "GFPGANv1.3.pth"
        if not weights.exists():
            p = hf_hub_download(repo_id=MODEL_HF_REPO, filename="gfpgan/GFPGANv1.3.pth", repo_type="model")
            import shutil
            shutil.copy(p, weights)
        restorer = GFPGANer(
            model_path=str(weights), upscale=1, arch="clean",
            channel_multiplier=2, bg_upsampler=None, device=device,
        )
        log.info("GFPGAN restorer ready.")
        return restorer
    except Exception as exc:
        log.warning("GFPGAN unavailable (%s); skipping face restoration.", exc)
        return None


def _load_model(ckpt: Path, device: str):
    import torch

    from models import Wav2Lip  # from the cloned repo

    model = Wav2Lip()
    checkpoint = torch.load(str(ckpt), map_location=device)
    state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    return model.to(device).eval()


def wav2lip_render(
    *,
    face_image: str,
    audio: str,
    out_path: str,
    enhancements: "list | None" = None,
    use_gfpgan: "bool | None" = None,
    head_motion: bool = False,
    full_face: "bool | None" = None,
    video_args: "list | None" = None,
    strict: bool = False,
    report: "dict | None" = None,
) -> str:
    """Render a lip-synced talking-face MP4. Raises on failure (caller falls back).

    video_args: ffmpeg output args for the final encode (the tier's resolution/
    fps/crf from app.modes.video_encode_args). None keeps the legacy encode.
    strict: raise instead of delivering without a requested stage (GFPGAN
    restoration). Non-strict keeps going and records it in report["degraded"].
    report: optional dict filled with what actually ran.

    The model sees a tight face crop (_model_crop_box) and only its mouth region
    is blended back into the portrait through a feathered mask
    (_mouth_blend_mask); eyes, hair and background stay the source pixels.

    Two compositing modes (they differ only in how GFPGAN is applied):
      • full_face=True  — GFPGAN restores the whole frame, every frame (default
        unless explicitly disabled). Sharpest face, but restored skin can shimmer.
      • full_face=False — GFPGAN the portrait once into a static base and
        composite only the per-frame mouth region onto it (anti-flicker).
    """
    import cv2
    import numpy as np
    import torch

    ckpt = _setup()
    import audio as w2l_audio  # Wav2Lip's audio module (mel matches training)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Wav2Lip running on %s", device)

    # Default to per-frame restoration of the whole frame. The static-base path
    # is opt-in (LIPSYNC_FULL_FACE=0).
    if full_face is None:
        full_face = os.getenv("LIPSYNC_FULL_FACE", "1") == "1"

    full = cv2.imread(face_image)
    if full is None:
        raise RuntimeError(f"Could not read image: {face_image}")
    rect = _detect_face_rect(full)
    face_found = rect is not None
    if not face_found:
        rect = (0, 0, full.shape[1], full.shape[0])
    fx, fy, fw, fh = rect
    # Tight model crop (see _model_crop_box): the face fills the 96px input.
    x1, y1, x2, y2 = _model_crop_box(rect, full.shape)
    log.info("Face rect: (%d,%d) %dx%d, model crop: (%d,%d,%d,%d) of image %dx%d",
             fx, fy, fw, fh, x1, y1, x2, y2, full.shape[1], full.shape[0])
    face = full[y1:y2, x1:x2]
    face_resized = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

    # Audio → mel → per-frame chunks
    tmp = Path(tempfile.mkdtemp(prefix="w2l_"))
    wav_path = tmp / "audio16k.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", audio, "-ar", "16000", "-ac", "1", str(wav_path)],
        check=True,
    )
    wav = w2l_audio.load_wav(str(wav_path), 16000)

    # Trim leading/trailing silence so the mouth doesn't keep moving after the
    # speech ends. The SAME trimmed span is used for the final audio mux, so
    # video and audio start/end together.
    import librosa

    audio_for_mux = audio
    try:
        _, idx = librosa.effects.trim(wav, top_db=30)
        s0, s1 = int(idx[0]), int(idx[1])
        if s1 - s0 > 16000 * 0.2:  # keep only if >0.2s of speech remains
            wav = wav[s0:s1]
            start_sec = s0 / 16000.0
            dur_sec = (s1 - s0) / 16000.0
            trimmed = tmp / "trimmed_audio.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start_sec:.3f}",
                 "-t", f"{dur_sec:.3f}", "-i", audio, str(trimmed)],
                check=True,
            )
            audio_for_mux = str(trimmed)
            log.info("Trimmed silence: %.2fs..%.2fs (%.2fs of speech)", start_sec, s1 / 16000.0, dur_sec)
    except Exception as exc:
        log.warning("Silence trim skipped: %s", exc)

    mel = w2l_audio.melspectrogram(wav)
    if np.isnan(mel.reshape(-1)).sum() > 0:
        raise RuntimeError("Mel contains NaN; check audio.")

    mel_chunks = []
    mel_idx_multiplier = 80.0 / FPS
    i = 0
    while True:
        start = int(i * mel_idx_multiplier)
        if start + MEL_STEP_SIZE > mel.shape[1]:
            mel_chunks.append(mel[:, mel.shape[1] - MEL_STEP_SIZE:])
            break
        mel_chunks.append(mel[:, start:start + MEL_STEP_SIZE])
        i += 1

    # Per-frame silence gating: freeze the mouth (keep the original resting face)
    # during quiet frames, so the mouth doesn't keep moving when there's no speech.
    spf = 16000.0 / FPS
    rms = []
    for i in range(len(mel_chunks)):
        seg = wav[int(i * spf):int((i + 1) * spf)]
        rms.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    peak = max(rms) if rms else 0.0
    sil_thr = peak * 0.12
    silent = [r < sil_thr for r in rms] if peak > 0 else [False] * len(mel_chunks)
    gate = _speech_gate(silent)

    model = _load_model(ckpt, device)
    want_gfpgan = use_gfpgan if use_gfpgan is not None else (os.getenv("LIPSYNC_GFPGAN", "1") == "1")
    restorer = _get_gfpgan(device) if want_gfpgan else None

    rep = report if report is not None else {}
    rep.update({"strict": strict, "motion": "head_warp" if head_motion else None,
                "lip_sync": "wav2lip", "face_restore": None})
    rep.setdefault("degraded", [])

    def _degrade(msg: str) -> None:
        if strict:
            raise RuntimeError(f"[strict] {msg}")
        log.warning("DEGRADED: %s", msg)
        rep["degraded"].append(msg)

    if not face_found:
        _degrade("no face detected in the portrait — the whole image was treated as the "
                 "face, so the mouth is unlikely to be lip-synced")
    if want_gfpgan and restorer is None:
        _degrade("GFPGAN restoration requested but unavailable — raw 96px Wav2Lip output")

    frames_dir = tmp / "frames"
    frames_dir.mkdir()
    img_masked = face_resized.copy()
    img_masked[IMG_SIZE // 2:] = 0  # mask lower half (Wav2Lip convention)

    # Only the mouth region of the model output is used, in BOTH compositing
    # modes: the 96px crop is upscaled several times, so pasting all of it would
    # blur eyes/glasses/hair and leave a rectangular seam. The mask is 1 over the
    # mouth (hard core → no "mouth-within-a-mouth"), feathered into the skin and
    # exactly 0 at the crop border.
    bw, bh = x2 - x1, y2 - y1
    comp_mask = _mouth_blend_mask(full.shape, rect, (x1, y1, x2, y2))
    blend_mask = comp_mask[y1:y2, x1:x2]
    orig_region = full[y1:y2, x1:x2].astype(np.float32)

    # The GFPGAN'd static base is only needed for the anti-flicker
    # (non-full-face) path, so skip its one-off GFPGAN pass otherwise.
    base_still = head_mask = None
    if not full_face:
        # Anti-flicker: GFPGAN the portrait ONCE → a static sharp base. We then
        # update ONLY the mouth band from each per-frame result, so forehead/
        # eyes/cheeks stay pixel-stable (no "boiling"/shimmer) and only the mouth moves.
        base_still = full.copy()
        if restorer is not None:
            try:
                _, _, base_still = restorer.enhance(
                    full, has_aligned=False, only_center_face=True, paste_back=True
                )
            except Exception as exc:
                log.warning("GFPGAN base enhance failed (%s).", exc)

    # Whole-head motion mask (feathered ellipse over the head). When head_motion
    # is on, the head moves subtly while the BACKGROUND stays static (the head is
    # warped and composited back over the static base only inside this mask).
    # Sized from the face rect (not the model crop), so it covers the whole head.
    head_cx, head_cy = fx + fw // 2, fy + fh // 2
    if head_motion:
        hm = np.zeros(full.shape[:2], np.float32)
        cv2.ellipse(hm, (head_cx, head_cy), (int(fw * 1.35), int(fh * 1.65)), 0, 0, 360, 1.0, -1)
        head_mask = cv2.GaussianBlur(hm, (0, 0), sigmaX=fw * 0.105, sigmaY=fh * 0.105)[..., None]

    batch = 64
    written = 0
    # Wav2Lip channel order is [masked, reference] (lower half of the masked copy
    # is zeroed; the model inpaints the mouth from the audio).
    face6 = np.concatenate([img_masked, face_resized], axis=2)
    for b in range(0, len(mel_chunks), batch):
        chunk = mel_chunks[b:b + batch]
        img_in = np.concatenate([face6[None]] * len(chunk), axis=0) / 255.0
        mel_in = np.array([m for m in chunk])[..., None]
        img_t = torch.FloatTensor(np.transpose(img_in, (0, 3, 1, 2))).to(device)
        mel_t = torch.FloatTensor(np.transpose(mel_in, (0, 3, 1, 2))).to(device)
        with torch.no_grad():
            pred = model(mel_t, img_t)
        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.0
        for p in pred:
            gen = cv2.resize(p.astype(np.uint8), (bw, bh)).astype(np.float32)
            frame = full.copy()
            weight = gate[written] if written < len(gate) else 1.0
            open_mouth = weight > 0.0

            # Blend ONLY the mouth region of the model output into the portrait.
            # During silence keep the original resting face (no blend) so the
            # mouth doesn't drift when there's nothing to say; `weight` ramps
            # between the two so the mouth doesn't pop at a pause.
            if open_mouth:
                m = blend_mask if weight >= 1.0 else blend_mask * weight
                blended = orig_region * (1.0 - m) + gen * m
                frame[y1:y2, x1:x2] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)

            if full_face:
                # ── Per-frame path: GFPGAN the whole frame, every frame ────────
                if restorer is not None:
                    try:
                        _, _, frame = restorer.enhance(
                            frame, has_aligned=False, only_center_face=True, paste_back=True
                        )
                    except Exception as exc:
                        if written == 0:
                            log.warning("GFPGAN enhance failed (%s); using unrestored frames.", exc)
                        restorer = None
                out_frame = frame
                cv2.imwrite(str(frames_dir / f"{written:05d}.png"), out_frame)
                written += 1
                continue

            # ── Static-base path (anti-flicker) ───────────────────────────────
            # Remove any double-lip remnant BEFORE restoration (so GFPGAN
            # doesn't sharpen a bad mouth texture).
            if open_mouth and _MOUTH_CLEANUP:
                try:
                    frame = _cleanup_frame(frame, face_box=(fx, fy, fx + fw, fy + fh))
                except Exception:
                    pass
            if restorer is not None:
                try:
                    _, _, frame = restorer.enhance(
                        frame, has_aligned=False, only_center_face=True, paste_back=True
                    )
                except Exception as exc:
                    if written == 0:
                        log.warning("GFPGAN enhance failed (%s); using unrestored frames.", exc)
                    restorer = None
            # Composite ONLY the mouth region onto the static base → kills flicker.
            if frame.shape[:2] != base_still.shape[:2]:
                frame = cv2.resize(frame, (base_still.shape[1], base_still.shape[0]))
            out_frame = (base_still.astype(np.float32) * (1.0 - comp_mask)
                         + frame.astype(np.float32) * comp_mask).astype(np.uint8)

            # Whole-head motion on a STATIC background: warp the head and
            # composite it back over the static base only inside the head mask.
            if head_mask is not None:
                t = written / float(FPS)
                dx = 3.0 * math.sin(2 * math.pi * 0.25 * t)
                dy = 2.0 * math.sin(2 * math.pi * 0.18 * t + 1.0)
                ang = 0.8 * math.sin(2 * math.pi * 0.20 * t)
                sc = 1.0 + 0.006 * math.sin(2 * math.pi * 0.15 * t)
                M = cv2.getRotationMatrix2D((float(head_cx), float(head_cy)), ang, sc)
                M[0, 2] += dx
                M[1, 2] += dy
                warped = cv2.warpAffine(
                    out_frame, M, (out_frame.shape[1], out_frame.shape[0]),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )
                out_frame = (base_still.astype(np.float32) * (1.0 - head_mask)
                             + warped.astype(np.float32) * head_mask).astype(np.uint8)

            cv2.imwrite(str(frames_dir / f"{written:05d}.png"), out_frame)
            written += 1

    if written == 0:
        raise RuntimeError("Wav2Lip produced no frames.")
    if want_gfpgan:
        if restorer is not None:
            rep["face_restore"] = "gfpgan"
        elif not any("GFPGAN" in d for d in rep["degraded"]):
            _degrade("GFPGAN failed mid-render — some frames are unrestored")

    # Optional naturalness add-ons (eye blink/gaze, head motion, emotion) applied
    # as frame post-processing so users can toggle and compare them.
    final_dir = frames_dir
    if enhancements:
        try:
            from .enhancements import EnhancementContext, registry

            ctx = EnhancementContext(
                face_image=face_image, audio_path=audio_for_mux,
                frames_dir=frames_dir, tmp_dir=tmp, fps=FPS, device=device,
            )
            enabled = set(enhancements)
            ctx = registry.apply_stage(ctx, "pre_motion", enabled)
            ctx = registry.apply_stage(ctx, "post_process", enabled)
            if ctx.frames_dir and ctx.frames_dir.exists():
                final_dir = ctx.frames_dir
            if ctx.applied_enhancements:
                log.info("Applied add-ons: %s", ", ".join(ctx.applied_enhancements))
            rep["enhancements_applied"] = list(ctx.applied_enhancements)
            failed = {n: v for n, v in ctx.enhancement_logs.items() if str(v).startswith("error")}
            if failed:
                rep["enhancements_failed"] = failed
        except Exception as exc:
            log.warning("Add-on enhancements failed (%s); using base frames.", exc)
            rep.setdefault("notes", []).append(f"add-on enhancements failed: {exc}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    v_args = list(video_args) if video_args else ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20"]
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(FPS), "-i", str(final_dir / "%05d.png"),
            "-i", audio_for_mux,
            "-map", "0:v:0", "-map", "1:a:0",
            *v_args,
            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
            out_path,
        ],
        check=True,
    )
    log.info("Wav2Lip wrote %d frames -> %s", written, out_path)
    return str(Path(out_path).resolve())
