"""
wav2lip_stream.py — the live engine that runs today, on CPU or any GPU.

Same model as the offline renderer (tight face crop, mouth-only feathered mask —
see app.lipsync), restructured for a conversation:

  • audio is fed in pieces as the TTS produces it; frames come out as soon as the
    model has the 200 ms of audio it needs beyond each frame;
  • the model is loaded once per session, not once per clip;
  • head motion and blinks are applied at display time by Presence, so they are
    continuous across speaking and silence.

Compositing is frequency-split (see `_compose`): the model decides shape and
shading, the photograph keeps its skin texture wherever the picture did not
really change. Without that the whole lower face turns into a smooth patch with
a visible border against the sharp upper face.

Restoration (`restore=`, since v4): the model draws the mouth at 96 pixels, so
upscaled three times its lips have no crisp border and there are no teeth. A
face-restoration network (GFPGAN) redraws the composed face at 512 pixels, and
only the part of it where the mouth step changed the picture is kept — the rest
of the face stays the photograph. The alignment it needs is fixed per portrait
and computed once, so there is no face detection per frame. It costs about a
second per frame on a laptop CPU: live it is for a GPU ("auto" turns it on only
there); on a CPU it is for recordings and for `scripts/edge_lab.py`.

The mouth is still the 96px Wav2Lip mouth underneath. This engine exists so the
whole conversation loop works end to end now; the generative engines from the
bake-off replace it behind the same contract.
"""

from __future__ import annotations

import logging
import os
from typing import Iterator, List, Optional

from .contract import FPS, SAMPLE_RATE, SAMPLES_PER_FRAME, StreamFrame, StreamSession
from .presence import Presence, PresenceConfig

log = logging.getLogger("avatar-renderer.live.wav2lip")

_MEL_PER_FRAME = 80.0 / FPS     # Wav2Lip mel columns per video frame
_MEL_WINDOW = 16                # columns the model sees per frame (200 ms)
_SILENCE_REL = 0.12             # a frame is silent below this fraction of the loudest so far
_SILENCE_ABS = 0.004            # …or below this absolute RMS (room noise)
# Change gates, in grey levels of low-pass difference between model output and photo.
_SHAPE_GATE = (3.0, 10.0)       # below: keep the photo; above: take the model's shape/shading
_DETAIL_GATE = (10.0, 26.0)     # above: take the model's fine detail too (lips, teeth, mouth interior)
# Eye centres in the 512px face layout the restoration network was trained on (FFHQ alignment).
_FFHQ_EYES = ((192.98, 239.95), (318.90, 240.19))
_FFHQ_SIZE = 512
RESTORE_MODES = ("off", "auto", "gfpgan")
# Where the restored face is used: only where the mouth step changed the photo this much
# (lips, their border, the opening). Measured with scripts/edge_lab.py: a wider gate (3–10)
# smooths chin and upper-lip skin that the photo's own texture covers better (chin detail
# 0.67 → 0.59 of the still); this one leaves it alone (0.66) with the same gain on the lips.
_RESTORE_GATE = _DETAIL_GATE


class Wav2LipStream(StreamSession):
    def __init__(self, portrait: str, *, seed: int = 7, batch: int = 8, sharpen: float = 0.6,
                 presence: bool = True, presence_config: Optional[PresenceConfig] = None,
                 device: Optional[str] = None, restore: Optional[str] = None,
                 restore_strength: float = 1.0, restore_lo: float = _RESTORE_GATE[0],
                 restore_hi: float = _RESTORE_GATE[1]) -> None:
        import cv2
        import numpy as np
        import torch

        from .. import lipsync as L

        ckpt = L._setup()
        import audio as w2l_audio   # Wav2Lip's audio module (mel matches training)

        self._np, self._cv2, self._torch, self._L = np, cv2, torch, L
        self._mel = w2l_audio.melspectrogram
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        full = cv2.imread(portrait)
        if full is None:
            raise RuntimeError(f"Could not read image: {portrait}")
        rect = L._detect_face_rect(full)
        if rect is None:
            # Offline this is reported as degraded; live there is nothing useful to show.
            raise RuntimeError("No face detected in the portrait — a live avatar needs a "
                               "clear, front-facing face.")
        self.full, self.rect = full, rect
        self.size = (full.shape[1], full.shape[0])
        self.fps = FPS
        x1, y1, x2, y2 = L._model_crop_box(rect, full.shape)
        self._box = (x1, y1, x2, y2)
        self._mask = L._mouth_blend_mask(full.shape, rect, self._box)[y1:y2, x1:x2]
        self._orig = full[y1:y2, x1:x2].astype(np.float32)
        self._sigma = max(1.5, (x2 - x1) / float(L.IMG_SIZE) * 1.5)   # ≈ 1.5 model pixels
        self._orig_low = cv2.GaussianBlur(self._orig, (0, 0), self._sigma)
        self._orig_high = self._orig - self._orig_low

        face = cv2.resize(full[y1:y2, x1:x2], (L.IMG_SIZE, L.IMG_SIZE))
        masked = face.copy()
        masked[L.IMG_SIZE // 2:] = 0
        face6 = np.concatenate([masked, face], axis=2).astype(np.float32) / 255.0
        self._face6 = torch.from_numpy(np.transpose(face6, (2, 0, 1))).to(self.device)

        self._model = L._load_model(ckpt, self.device)
        self._batch = max(1, int(batch))
        self._sharpen = float(sharpen)
        self._presence = Presence(full, rect, fps=FPS, seed=seed, config=presence_config) if presence else None
        self._restorer = None
        self.restore = "off"                  # what is actually running, not what was asked for
        self._restore_strength = max(0.0, min(1.0, float(restore_strength)))
        self._restore_gate = (float(restore_lo), max(float(restore_lo) + 1.0, float(restore_hi)))
        self._setup_restore((restore or os.getenv("LIVE_RESTORE", "auto")).strip().lower())

        self._buf = np.zeros(0, np.float32)   # audio of the utterance in progress
        self._emitted = 0                     # frames already produced for it
        self._peak = 0.0
        self._epoch = 0                       # bumped by reset(); feed() stops when it changes
        self._buf_epoch = 0
        log.info("Wav2Lip live session on %s, face %dx%d in %dx%d", self.device, rect[2], rect[3], *self.size)

    # ── restoration ─────────────────────────────────────────────────────────
    def _setup_restore(self, mode: str) -> None:
        """off | auto (only on a GPU) | gfpgan. Asked for by name and not
        available is an error; "auto" that cannot load says so in the log and
        in `self.restore`."""
        np, cv2 = self._np, self._cv2
        if mode not in RESTORE_MODES:
            raise ValueError(f"restore must be one of {RESTORE_MODES}, not {mode!r}")
        if mode == "off" or (mode == "auto" and self.device != "cuda"):
            return
        restorer = self._L._get_gfpgan(self.device)
        if restorer is None:
            if mode == "gfpgan":
                raise RuntimeError("restore='gfpgan' was asked for but GFPGAN could not be loaded "
                                   "(pip install gfpgan; see the log for the cause).")
            log.warning("mouth restoration is off: GFPGAN could not be loaded")
            return
        self._restorer = restorer.gfpgan.eval()
        # Portrait → the network's 512px layout: a similarity that puts the eyes
        # where it expects them. Eyes from the eye detector, else from where they
        # sit in a face rectangle.
        fx, fy, fw, fh = self.rect
        eyes = self._presence._eyes if self._presence is not None else []
        if len(eyes) == 2:
            a, b = (eyes[0][0], eyes[0][1]), (eyes[1][0], eyes[1][1])
        else:
            a, b = (fx + 0.31 * fw, fy + 0.40 * fh), (fx + 0.68 * fw, fy + 0.40 * fh)
        a, b = np.float32(a), np.float32(b)
        ta, tb = np.float32(_FFHQ_EYES[0]), np.float32(_FFHQ_EYES[1])
        d0, d1 = b - a, tb - ta
        k = float(np.linalg.norm(d1) / max(1e-6, np.linalg.norm(d0)))
        ang = float(np.arctan2(d1[1], d1[0]) - np.arctan2(d0[1], d0[0]))
        rot = k * np.float32([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        self._to_ffhq = np.hstack([rot, (ta - rot @ a)[:, None]]).astype(np.float32)
        back = cv2.invertAffineTransform(self._to_ffhq)
        x1, y1, _, _ = self._box
        back[:, 2] -= (x1, y1)                # straight into the crop's coordinates
        self._from_ffhq = back
        self.restore = "gfpgan"
        log.info("mouth restoration: GFPGAN on %s (face is %.0f px wide in its 512 px input)",
                 self.device, fw * k)

    def _restore(self, frames: List, weights: List[float]) -> List:
        """Redraw the mouth of composed frames with the restoration network.

        Only frames that speak (weight > 0) go through it, in one batch. Of its
        output only the part where the mouth step changed the photograph is
        used, through the same mask and at the same weight.
        """
        np, cv2, torch = self._np, self._cv2, self._torch
        todo = [i for i, w in enumerate(weights) if w > 0.0]
        if self._restorer is None or not todo:
            return frames
        x1, y1, x2, y2 = self._box
        faces = [cv2.warpAffine(frames[i], self._to_ffhq, (_FFHQ_SIZE, _FFHQ_SIZE), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REFLECT) for i in todo]
        t = torch.from_numpy(np.stack(faces)[..., ::-1].copy()).to(self.device)
        t = t.permute(0, 3, 1, 2).contiguous().float().div(255.0).sub(0.5).div(0.5)
        with torch.no_grad():
            pred = self._restorer(t, return_rgb=False)[0]
        pred = (pred.clamp(-1, 1) * 0.5 + 0.5).mul(255.0).permute(0, 2, 3, 1).cpu().numpy()[..., ::-1]
        for i, face in zip(todo, pred):
            new = cv2.warpAffine(np.ascontiguousarray(face, dtype=np.float32), self._from_ffhq, (x2 - x1, y2 - y1),
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            cur = frames[i][y1:y2, x1:x2].astype(np.float32)
            change = np.abs(cv2.GaussianBlur(cur, (0, 0), self._sigma) - self._orig_low).max(axis=2)
            lo, hi = self._restore_gate
            g = np.clip((change - lo) / (hi - lo), 0.0, 1.0)
            g = cv2.GaussianBlur(g * g * (3.0 - 2.0 * g), (0, 0), 0.6 * self._sigma)[..., None]
            m = self._mask * (min(1.0, weights[i]) * self._restore_strength)
            frames[i][y1:y2, x1:x2] = np.clip(cur + m * g * (new - cur) + 0.5, 0, 255).astype(np.uint8)
        return frames

    # ── model ───────────────────────────────────────────────────────────────
    def _mouths(self, mel_chunks):
        np, torch = self._np, self._torch
        mel_t = torch.from_numpy(np.stack(mel_chunks)[:, None].astype(np.float32)).to(self.device)
        img_t = self._face6[None].expand(len(mel_chunks), -1, -1, -1)
        with torch.no_grad():
            pred = self._model(mel_t, img_t)
        return (pred.clamp(0, 1) * 255.0).permute(0, 2, 3, 1).cpu().numpy()

    def _compose(self, mouth, weight: float):
        """Put the generated mouth into the portrait without a visible patch.

        The model's output is a 96px image upscaled about 3×: right about where
        the lips and jaw are, but with no skin texture. So the two are split by
        frequency. Low frequencies (shape, shading) follow the model wherever it
        changed anything. High frequencies (pores, stubble, lip edges) come from
        the model only where the picture changed a lot — the lips and the inside
        of the mouth — and stay the photograph's everywhere else.
        """
        np, cv2 = self._np, self._cv2
        x1, y1, x2, y2 = self._box
        out = self.full.copy()
        if weight <= 0.0:
            return out
        # The model sometimes paints the mouth opening magenta (blue ≈ red, hardly
        # any green). Lips, teeth, skin and the shadow inside a mouth all have
        # blue well below red, so cap blue there; real mouth colours are untouched.
        lower = mouth[mouth.shape[0] // 2:]
        b, g, r = lower[..., 0], lower[..., 1], lower[..., 2]
        lower[..., 0] = np.minimum(b, g + 0.35 * np.maximum(r - g, 0.0))
        gen = cv2.resize(mouth, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
        gen_low = cv2.GaussianBlur(gen, (0, 0), self._sigma)
        gen_high = gen - gen_low
        if self._sharpen > 0.0:
            # Put some edge back, on brightness only: sharpening each colour
            # channel separately overshoots unevenly and leaves purple fringes
            # on the lip line.
            gen_high = gen_high + self._sharpen * gen_high.mean(axis=2, keepdims=True)

        change = np.abs(gen_low - self._orig_low).max(axis=2)

        def gate(lo_hi):
            lo, hi = lo_hi
            t = np.clip((change - lo) / (hi - lo), 0.0, 1.0)
            return cv2.GaussianBlur(t * t * (3.0 - 2.0 * t), (0, 0), self._sigma)[..., None]

        m = self._mask if weight >= 1.0 else self._mask * weight
        blended = (self._orig
                   + m * gate(_SHAPE_GATE) * (gen_low - self._orig_low)
                   + m * gate(_DETAIL_GATE) * (gen_high - self._orig_high))
        out[y1:y2, x1:x2] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
        return out

    def _gates(self, wav, n_frames: int):
        """(loudness per frame, weight of the generated mouth per frame).

        The mouth is drawn while there is speech and eased back to the photograph
        in pauses. A frame counts as silent below 12 % of the loudest frame so far
        (or below room noise), and a silence shorter than four frames inside
        speech is a quiet consonant, not a pause — so quiet words and sentence
        tails keep their mouth (tests/test_edge_lab.py pins this down)."""
        np = self._np
        rms = []
        for i in range(n_frames):
            seg = wav[i * SAMPLES_PER_FRAME:(i + 1) * SAMPLES_PER_FRAME]
            rms.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
        self._peak = max(self._peak, max(rms) if rms else 0.0)
        thr = max(_SILENCE_ABS, self._peak * _SILENCE_REL)
        # The mouth eases in and out of speech over 4 frames (160 ms), not 2.
        return rms, self._L._speech_gate([r < thr for r in rms], ramp=4)

    # ── contract ────────────────────────────────────────────────────────────
    def feed(self, pcm16k, final: bool = False, direction=None) -> Iterator[StreamFrame]:
        np = self._np
        epoch = self._epoch
        if self._buf_epoch != epoch:          # the previous utterance was interrupted
            self._buf, self._emitted, self._peak, self._buf_epoch = np.zeros(0, np.float32), 0, 0.0, epoch
        if pcm16k is not None and len(pcm16k):
            self._buf = np.concatenate([self._buf, np.asarray(pcm16k, np.float32).ravel()])

        wav = self._buf
        if final and 0 < len(wav) < SAMPLE_RATE // 4:     # too short for one mel window
            wav = np.concatenate([wav, np.zeros(SAMPLE_RATE // 4 - len(wav), np.float32)])
        n_frames = int(np.ceil(len(self._buf) / SAMPLES_PER_FRAME)) if final else len(self._buf) // SAMPLES_PER_FRAME
        if n_frames > self._emitted and len(wav) >= SAMPLE_RATE // 4:
            mel = self._mel(wav)
            cols = mel.shape[1]
            if final:
                ready = n_frames
            else:   # only frames whose 200 ms window is complete
                ready = min(n_frames, int((cols - _MEL_WINDOW) / _MEL_PER_FRAME) + 1) if cols >= _MEL_WINDOW else 0

            rms, gate = self._gates(wav, n_frames)

            for start in range(self._emitted, ready, self._batch):
                idx = list(range(start, min(ready, start + self._batch)))
                chunks = []
                for i in idx:
                    c0 = int(i * _MEL_PER_FRAME)
                    if c0 + _MEL_WINDOW > cols:
                        c0 = max(0, cols - _MEL_WINDOW)
                    chunks.append(mel[:, c0:c0 + _MEL_WINDOW])
                mouths = self._mouths(chunks)
                images = [self._compose(mouth, gate[i]) for i, mouth in zip(idx, mouths)]
                if self._restorer is not None and self._epoch == epoch:
                    images = self._restore(images, [gate[i] for i in idx])
                for i, image in zip(idx, images):
                    if self._epoch != epoch:
                        return
                    energy = min(1.0, rms[i] / self._peak) if self._peak > 0 else 0.0
                    yield StreamFrame(image, i, energy)
                    self._emitted = i + 1

        if final and self._epoch == epoch:
            self._buf, self._emitted, self._peak = np.zeros(0, np.float32), 0, 0.0

    def present(self, frame: Optional[StreamFrame], *, mode: str = "idle", energy: float = 0.0):
        image = frame.image if frame is not None else self.full
        if self._presence is None:
            return image
        if frame is not None and not energy:
            energy = frame.energy
        return self._presence.render(image, mode=mode, energy=energy)

    def nod(self) -> None:
        if self._presence is not None:
            self._presence.nod()

    def perform(self, direction) -> None:
        if self._presence is not None:
            self._presence.perform(direction)

    def cancel(self) -> None:
        if self._presence is not None:
            self._presence.cancel()

    def reset(self) -> None:
        self._epoch += 1
        self.cancel()

    def close(self) -> None:
        self._model = None
        self._restorer = None
