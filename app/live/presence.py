"""
presence.py — make a still portrait behave like someone who is there.

A conversation is mostly not-speaking, and a speaker's face does more than move
its mouth. This layer gives any frame of the portrait:

  always      breathing (chest and shoulders rise, the head rides on them),
              changes of posture (the head settles a little to one side, then
              to another), blinks, small glances of the eyes
  listening   attention: a slight lean in, brows a touch up, a nod at the
              speaker's pauses
  thinking    eyes off to the side, a held tilt
  speaking    what the sentence calls for — see app/live/direction.py: a nod on
              "yes", a shake on "not", a dip on the stressed word, brows and a
              tilt at the end of a question, and a tone (warm, sorry, curious…)
              that changes the mouth corners, brows and lids and then relaxes.
              The head also takes a new posture at the start of a sentence and
              on its stressed words — people re-set their head as they make a
              point, they do not sway on a timer.

There is one clock and every channel is eased (posture rides a critically
damped spring), so nothing jumps when the avatar changes between listening,
thinking and speaking.

How much it moves was set against a generated reference clip of the same
portrait (see docs/LIVE_AVATAR.md): outside one large lean, that speaker's head
travels a few percent of the face width and rolls two or three degrees around
each phrase. The first version of this layer moved a tenth of that, and looked
like a photograph.

How the picture is changed
  • One displacement field per frame — head (rigid motion about the neck), body
    (follows the head a little, plus breathing), brows and mouth corners — is
    built at quarter resolution, upsampled, and applied in a single
    resample. One resample, not several: each one costs sharpness.
  • A small turn or nod of the head is drawn as parallax: the middle of the
    face (nearest the camera) shifts further than the outline of the head.
  • The head's motion is confined to the person by a matte, so the wall behind
    does not ride along with the head.
  • Eyelids are painted, not stretched: the lid is the eye's own skin colour
    coming down over the aperture with a lash line. Stretching the skin above
    the eye drags whatever is there (a crease, a shadow, a glasses rim) across
    it, differently for each eye — which reads as a wink.
  • Gaze shifts the iris a couple of pixels inside the aperture.

Limits, stated plainly: this is 2D warping of one photograph. It cannot open a
smile that shows teeth, turn the head more than a few degrees, or move hair. Those need a generative
engine; this layer exists so that the cheap engine is alive and so the
direction it performs is ready for the expensive one.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .direction import TARGETS


@dataclass
class PresenceConfig:
    motion: float = 1.0              # overall liveliness: scales posture changes and gestures
    # Micro-motion, so the head is never perfectly still: fractions of the face rect / degrees.
    sway_x: float = 0.006
    sway_y: float = 0.004
    rot_deg: float = 0.40
    # Posture: where the head settles between changes, at most (speaking, tone gain 1).
    posture_deg: float = 2.6         # roll about the base of the neck
    posture_x: float = 0.014         # × face width
    posture_y: float = 0.010         # × face height
    posture_yaw: float = 0.55        # turn, in units of yaw_shift
    posture_body: float = 0.010      # shoulders, × face width (and 0.6 of it vertically)
    posture_idle: float = 0.35       # share of that range when not speaking
    pose_every_speaking: Tuple[float, float] = (1.3, 2.4)   # seconds between changes when no
    pose_every_idle: Tuple[float, float] = (3.0, 7.0)       # stressed word asked for one
    pose_hz_speaking: float = 1.1    # spring frequency: settles in about half a second
    pose_hz_idle: float = 0.5
    no_matte_motion: float = 0.6     # without a person matte the wall near the head moves too: move less
    yaw_shift: float = 0.030         # parallax of the face centre at yaw 1, × face width
    pitch_shift: float = 0.020       # …and at pitch 1, × face height
    # Breathing.
    breathe_hz: float = 0.24
    breathe_lift: float = 0.0045     # chest rise × face height
    breathe_scale: float = 0.002
    body_follow: float = 0.45        # how much of the head's shift the shoulders take
    # Gestures, at amount 1.
    nod_depth: float = 0.030         # × face height
    nod_seconds: float = 0.7
    beat_depth: float = 0.015
    shake_width: float = 0.008       # × face width (the shake itself is a turn: yaw)
    tilt_deg: float = 3.2
    dip_depth: float = 0.012
    lean: float = 0.012              # scale: leaning in
    speak_follow: float = 0.006      # head dips slightly with loudness (smoothed)
    # Modes.
    think_tilt_deg: float = 0.8
    think_shift: float = 0.006
    think_gaze: Tuple[float, float] = (0.55, -0.35)   # eyes go up and aside while thinking
    listen_lean: float = 0.6
    listen_brow: float = 0.15
    # Expression.
    rest_smile: float = -0.12        # resting face: a portrait's posed smile, relaxed a little
    smile_lift: float = 0.020        # mouth corners up × face height at smile 1
    smile_out: float = 0.010         # …and outwards × face width
    brow_lift: float = 0.016         # × face height at brow 1 (more bends a glasses rim)
    emotion_tau: float = 0.35        # seconds to settle into a tone
    emotion_linger: float = 0.9      # the tone is held this long after the sentence
    # Eyes.
    blink: bool = True
    blink_every: float = 3.8         # mean seconds between spontaneous blinks
    blink_min_gap: float = 1.6
    blink_frames: Tuple[float, ...] = (0.5, 1.0, 1.0, 0.7, 0.35, 0.1)   # lid closure per frame
    gaze_reach: float = 0.16         # iris travel at gaze 1, × eye half-width
    glance_every: float = 3.2        # mean seconds between small spontaneous glances
    # Geometry, as fractions of the face rect.
    head_axes: Tuple[float, float] = (0.62, 0.85)    # ellipse half-axes (head + hair)
    head_centre_y: float = 0.42
    head_feather: float = 0.10                       # the neck stretches over this band
    pivot_y: float = 1.05                            # rotation pivot (base of the neck)
    eye_y: float = 0.40                              # expected eye row / columns
    eye_x: Tuple[float, float] = (0.31, 0.68)
    eye_half_w: float = 0.36                         # aperture half-size, as fractions
    eye_half_h: float = 0.12                         # of the detected eye box width
    field_scale: int = 4                             # displacement field is built at 1/4 size
    lanczos: bool = True                             # sharper resample than bicubic, ~2 ms more


def _smooth(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return p * p * (3.0 - 2.0 * p)


def _held(p: float, rise: float = 0.3, fall: float = 0.35) -> float:
    """Ease in, hold, ease out — for tilts, brow raises and leans."""
    return _smooth(p / rise) * _smooth((1.0 - p) / fall)


class Presence:
    def __init__(self, portrait, rect, fps: int = 25, seed: int = 7,
                 config: Optional[PresenceConfig] = None) -> None:
        import cv2
        import numpy as np

        self.cfg = c = config or PresenceConfig()
        self.fps = fps
        self.h, self.w = portrait.shape[:2]
        self.rect = tuple(int(v) for v in rect)
        fx, fy, fw, fh = self.rect
        self._rng = random.Random(seed)
        self.i = 0                       # frames rendered so far (the clock)

        def _osc(freqs):                 # three slow sines: smooth, never repeats in a conversation
            return [(f * self._rng.uniform(0.85, 1.15), self._rng.uniform(0, 2 * math.pi), w)
                    for f, w in zip(freqs, (0.55, 0.30, 0.15))]

        self._ox, self._oy, self._or = _osc((0.11, 0.27, 0.43)), _osc((0.09, 0.21, 0.39)), _osc((0.07, 0.19, 0.33))

        # ── displacement fields, at 1/field_scale resolution ──
        s = max(1, int(c.field_scale))
        self._s = s
        lh, lw = (self.h + s - 1) // s, (self.w + s - 1) // s
        ly, lx = np.mgrid[0:lh, 0:lw].astype(np.float32)
        self._lx, self._ly = lx * s + (s - 1) / 2.0, ly * s + (s - 1) / 2.0   # cell centres, full-res
        head = np.zeros((self.h, self.w), np.float32)
        centre = (int(fx + fw / 2), int(fy + fh * c.head_centre_y))
        cv2.ellipse(head, centre, (int(fw * c.head_axes[0]), int(fh * c.head_axes[1])), 0, 0, 360, 1.0, -1)
        head = cv2.GaussianBlur(head, (0, 0), sigmaX=fw * c.head_feather, sigmaY=fh * c.head_feather)
        head[head < 4e-3] = 0.0
        # Neck, shoulders and chest: a trapezoid from under the jaw to the bottom edge.
        body = np.zeros((self.h, self.w), np.float32)
        cx, top, mid = fx + fw / 2.0, fy + fh * 0.80, fy + fh * 1.45
        poly = np.array([[cx - 0.55 * fw, top], [cx + 0.55 * fw, top], [cx + 1.7 * fw, mid],
                         [cx + 1.7 * fw, self.h + fh], [cx - 1.7 * fw, self.h + fh], [cx - 1.7 * fw, mid]], np.int32)
        cv2.fillPoly(body, [poly], 1.0)
        body = cv2.GaussianBlur(body, (0, 0), sigmaX=fw * 0.12, sigmaY=fh * 0.10)
        small = lambda m: cv2.resize(m, (lw, lh), interpolation=cv2.INTER_AREA)   # noqa: E731
        self._head = small(head)
        # Only the person moves: without a matte the wall beside the head and neck would too.
        self.matte = self._person_matte(portrait, lw, lh)
        if self.matte is not None:
            # The head's motion fades out over a band just outside the silhouette (the
            # wall there stretches a little) instead of carrying a halo of wall along.
            near = cv2.dilate(self.matte, np.ones((7, 7), np.uint8))
            near = cv2.GaussianBlur(near, (0, 0), max(1.5, 0.045 * lw))
            self._head = self._head * np.clip(np.maximum(self.matte, near * 1.6), 0.0, 1.0)
        self._motion = c.motion * (1.0 if self.matte is not None else c.no_matte_motion)
        body = small(body) if self.matte is None else small(body) * self.matte
        self._body = body * (1.0 - self._head)                   # under the head, the head decides
        self._pivot = (fx + fw / 2.0, fy + fh * c.pivot_y)
        # Nearness to the camera, 1 at the middle of the face and 0 at the outline of the
        # head: what a small turn or nod shifts, over and above moving the head.
        depth = np.clip(1.0 - ((self._lx - (fx + fw / 2.0)) / (0.60 * fw)) ** 2
                        - ((self._ly - (fy + fh * 0.48)) / (0.78 * fh)) ** 2, 0.0, 1.0)
        self._yaw_field = self._head * depth * c.yaw_shift * fw
        self._pitch_field = self._head * depth * c.pitch_shift * fh
        self._gx, self._gy = np.meshgrid(np.arange(self.w, dtype=np.float32),
                                         np.arange(self.h, dtype=np.float32))

        self._eyes = self._locate_eyes(portrait)
        self._lids = [self._build_lid(portrait, e) for e in self._eyes]
        self._brow_field, self.brows_found = self._build_brows(portrait)
        self._smile_field, self.mouth_found = self._build_smile(portrait)

        # ── state ──
        self._next_blink = self._rng.uniform(1.0, 2.5)
        self._blink_at: Optional[int] = None
        self._last_blink = -10.0
        self._speaking = 0.0             # eased 0…1
        self._energy = 0.0               # smoothed loudness of the avatar's voice
        self._think = 0.0
        self._listen = 0.0
        self._gestures: List[Tuple[str, float, float, float]] = []   # (kind, start_s, dur_s, amount)
        # Posture: value, velocity and target per channel (deg in degrees, the rest in the units above).
        self._post: Dict[str, List[float]] = {k: [0.0, 0.0, 0.0] for k in ("deg", "dx", "dy", "yaw", "bx", "by")}
        self._next_pose = self._rng.uniform(1.0, 3.0)
        self._mode_prev = "idle"
        self._tone = dict(TARGETS["neutral"])                        # eased expression channels
        self._tone_target = dict(TARGETS["neutral"])
        self._tone_until = -1.0
        self._gaze = [0.0, 0.0]
        self._glance = [0.0, 0.0]
        self._glance_until, self._next_glance = -1.0, self._rng.uniform(1.5, 4.0)
        self.last: Dict[str, float] = {}                             # channel values of the last frame

    # ── geometry: person, eyes, brows, mouth ────────────────────────────────
    def _person_matte(self, portrait, lw: int, lh: int):
        """Soft person/background matte at field resolution, or None.

        GrabCut seeded from the face: the face and the chest under it are surely
        the person, the top corners and upper side strips surely are not. A
        matte that fails a sanity check is discarded — no matte is better than
        a wrong one.
        """
        import cv2
        import numpy as np

        fx, fy, fw, fh = self.rect
        k = lw / float(self.w)
        small = cv2.resize(portrait, (lw, lh), interpolation=cv2.INTER_AREA)
        sx, sy, sw, sh = fx * k, fy * k, fw * k, fh * k
        mask = np.full((lh, lw), cv2.GC_PR_BGD, np.uint8)
        cx = sx + sw / 2.0
        cv2.ellipse(mask, (int(cx), int(sy + sh * 0.42)), (int(sw * 0.66), int(sh * 0.9)), 0, 0, 360, cv2.GC_PR_FGD, -1)
        poly = np.array([[cx - 0.6 * sw, sy + 0.8 * sh], [cx + 0.6 * sw, sy + 0.8 * sh], [cx + 1.8 * sw, sy + 1.5 * sh],
                         [cx + 1.8 * sw, lh], [cx - 1.8 * sw, lh], [cx - 1.8 * sw, sy + 1.5 * sh]], np.int32)
        cv2.fillPoly(mask, [poly], cv2.GC_PR_FGD)
        cv2.rectangle(mask, (int(sx + 0.18 * sw), int(sy + 0.15 * sh)), (int(sx + 0.82 * sw), int(sy + 0.95 * sh)), cv2.GC_FGD, -1)
        if sy + 1.5 * sh < lh - 2:
            cv2.rectangle(mask, (int(cx - 0.45 * sw), int(sy + 1.5 * sh)), (int(cx + 0.45 * sw), lh - 1), cv2.GC_FGD, -1)
        edge = max(2, int(0.03 * lw))
        top = int(max(0, sy - 0.2 * sh))
        mask[:edge, :int(max(0, cx - 0.9 * sw))] = cv2.GC_BGD
        mask[:edge, int(min(lw, cx + 0.9 * sw)):] = cv2.GC_BGD
        mask[:int(sy + 0.6 * sh), :edge][:max(top, edge)] = cv2.GC_BGD
        mask[:int(sy + 0.6 * sh), -edge:][:max(top, edge)] = cv2.GC_BGD
        try:
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            cv2.grabCut(small, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        except Exception:
            return None
        person = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.float32)
        face = person[int(sy):int(sy + sh), int(sx):int(sx + sw)]
        self.matte_stats = (round(float(face.mean()), 3) if face.size else 0.0, round(float(person.mean()), 3))
        # (the face rect is a square: its corners hold some background, hence 0.7)
        if face.size == 0 or face.mean() < 0.7 or not 0.12 < person.mean() < 0.9:
            return None
        return cv2.GaussianBlur(person, (0, 0), max(0.8, 0.012 * lw))

    def _locate_eyes(self, portrait) -> list:
        """Eye apertures as (cx, cy, half_w, half_h), one per side of the face.

        Uses OpenCV's eyeglasses-tolerant eye cascade. If it does not find one
        eye on each side there are no blinks or glances: drawn in the wrong
        place they look far worse than none.
        """
        import cv2

        fx, fy, fw, fh = self.rect
        c = self.cfg
        y0, y1 = fy + int(fh * 0.15), fy + int(fh * 0.60)
        if fw < 80 or y0 < 0 or y1 > self.h or fx < 0 or fx + fw > self.w:
            return []
        roi = cv2.cvtColor(portrait[y0:y1, fx:fx + fw], cv2.COLOR_BGR2GRAY)
        lo, hi = int(fw * 0.12), int(fw * 0.32)
        for name in ("haarcascade_eye_tree_eyeglasses.xml", "haarcascade_eye.xml"):
            try:
                cascade = cv2.CascadeClassifier(cv2.data.haarcascades + name)
                found = [tuple(int(v) for v in e) for e in
                         cascade.detectMultiScale(roi, 1.05, 4, minSize=(lo, lo), maxSize=(hi, hi))]
            except Exception:
                found = []
            eyes = []
            for prior_x in c.eye_x:
                side = [e for e in found
                        if ((e[0] + e[2] / 2.0) / fw < 0.5) == (prior_x < 0.5)
                        and abs((e[1] + e[3] / 2.0 + fh * 0.15) / fh - c.eye_y) < 0.09
                        and abs((e[0] + e[2] / 2.0) / fw - prior_x) < 0.12]
                if not side:
                    break
                ex, ey, ew, eh = min(side, key=lambda e: abs((e[0] + e[2] / 2.0) / fw - prior_x))
                eyes.append((fx + ex + ew / 2.0, y0 + ey + eh / 2.0, ew * c.eye_half_w, ew * c.eye_half_h))
            if len(eyes) == 2:
                # Same aperture size for both: a blink must be symmetric.
                hw, hh = (eyes[0][2] + eyes[1][2]) / 2.0, (eyes[0][3] + eyes[1][3]) / 2.0
                return [(e[0], e[1], hw, hh) for e in eyes]
        return []

    def _build_lid(self, portrait, eye) -> Optional[dict]:
        """Everything a painted eyelid needs, computed once: the skin colour of
        this eye's upper lid, column by column, and the aperture's outline."""
        import cv2
        import numpy as np

        cx, cy, hw, hh = eye
        x0, x1 = int(cx - 1.5 * hw), int(cx + 1.5 * hw) + 1
        y0, y1 = int(cy - 2.6 * hh), int(cy + 1.6 * hh) + 1
        if x0 < 0 or y0 < 0 or x1 > self.w or y1 > self.h:
            return None
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        # Lid skin: the band above the lash line. Per column take the brighter
        # pixels (the 70th percentile), which skips lashes, crease and rim
        # shadow, then smooth along the eye.
        band = portrait[int(cy - 2.5 * hh):max(int(cy - 2.5 * hh) + 2, int(cy - 1.25 * hh)), x0:x1].astype(np.float32)
        order = np.argsort(band.mean(axis=2), axis=0)
        pick = order[min(band.shape[0] - 1, int(band.shape[0] * 0.7))]
        skin = band[pick, np.arange(band.shape[1])]
        skin = cv2.GaussianBlur(skin[None], (0, 0), sigmaX=max(1.0, hw / 3.0), sigmaY=0.1)[0]
        u = np.clip(np.abs(gx - cx) / (1.25 * hw), 0.0, 1.0)
        arc = np.sqrt(1.0 - u * u)
        return {"box": (x0, y0, x1, y1), "gx": gx, "gy": gy, "skin": skin[None].repeat(gy.shape[0], axis=0),
                "top": cy - hh * 1.05 * arc, "bottom": cy + hh * 0.9 * arc,
                "inside": np.clip((1.0 - u) * 5.0, 0.0, 1.0)}        # fades out at the eye corners

    def _eyes_now(self, frame, closure: float, gaze: Tuple[float, float]):
        """Glance (iris shift) and eyelids, on the un-warped frame."""
        import cv2
        import numpy as np

        c = self.cfg
        for (cx, cy, hw, hh), lid in zip(self._eyes, self._lids):
            if lid is None:
                continue
            x0, y0, x1, y1 = lid["box"]
            gx, gy = lid["gx"], lid["gy"]
            roi = frame[y0:y1, x0:x1].astype(np.float32)
            if abs(gaze[0]) > 0.02 or abs(gaze[1]) > 0.02:
                # Move what is inside the aperture; lids and skin stay.
                w = np.exp(-(((gx - cx) / (0.75 * hw)) ** 2 + ((gy - cy) / (1.0 * hh)) ** 2))
                sx, sy = gaze[0] * c.gaze_reach * hw * w, gaze[1] * c.gaze_reach * hh * 1.6 * w
                roi = cv2.remap(roi, (gx - x0 - sx).astype(np.float32), (gy - y0 - sy).astype(np.float32),
                                cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if closure > 0.01:
                edge = lid["top"] + closure * (lid["bottom"] - lid["top"])       # where the lid has got to
                cover = np.clip(edge - gy + 0.5, 0.0, 1.0)                        # above the edge: lid
                cover *= np.clip((gy - (lid["top"] - 0.45 * hh)) / (0.45 * hh), 0.0, 1.0)   # merge into the real lid
                cover *= lid["inside"] * min(1.0, closure * 4.0)
                # A lid is a curved surface: brightest across its middle, darker
                # towards the lashes and the corners. (No drawn crease: with the
                # lash line it outlines the eye like a cartoon.)
                depth = np.clip((gy - lid["top"]) / np.maximum(1.0, edge - lid["top"]), 0.0, 1.0)
                shade = 1.03 - 0.16 * depth ** 2 - 0.06 * (1.0 - lid["inside"])
                paint = lid["skin"] * shade[..., None]
                lash = np.exp(-((gy - edge) ** 2) / 1.3) * lid["inside"] * min(1.0, closure * 1.5)
                paint = paint * (1.0 - 0.62 * lash)[..., None]
                a = np.maximum(cover, lash * 0.9)[..., None]
                roi = roi * (1.0 - a) + paint * a
            frame[y0:y1, x0:x1] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)
        return frame

    def _build_brows(self, portrait):
        """Unit displacement (pixels up at brow=1) for a brow raise, low-res.

        Brows sit about half an eye-box width above the eye centre. The field is
        centred there, loose above (the forehead gives) and tight below, so that
        a glasses rim between brow and eye is moved by a fraction of a pixel.
        Searching the image for the brow was tried and dropped: with glasses the
        darkest band above the eye is the rim, and hair shadows fool it.
        """
        import numpy as np

        field = np.zeros_like(self._head)
        if len(self._eyes) != 2:
            return field, False
        _, _, fw, fh = self.rect
        for cx, cy, hw, hh in self._eyes:
            ew = hw / self.cfg.eye_half_w
            by = cy - 0.50 * ew
            dy = self._ly - by
            fall = np.where(dy < 0, np.exp(-(dy / (0.085 * fh)) ** 2 / 2.0), np.exp(-(dy / (0.10 * ew)) ** 2 / 2.0))
            field += fall * np.exp(-(((self._lx - cx) / (1.7 * hw)) ** 2) / 2.0)
        return field * self.cfg.brow_lift * fh, True

    def _build_smile(self, portrait):
        """Unit displacement (dx, dy at smile=1) lifting the mouth corners and cheeks."""
        import cv2
        import numpy as np

        fx, fy, fw, fh = self.rect
        c = self.cfg
        # Lips are the reddest thing in the lower face: find their extent.
        x0, x1, y0, y1 = fx + int(0.18 * fw), fx + int(0.82 * fw), fy + int(0.62 * fh), fy + int(0.96 * fh)
        corners, found = [(fx + 0.33 * fw, fy + 0.79 * fh), (fx + 0.67 * fw, fy + 0.79 * fh)], False
        if 0 <= x0 < x1 <= self.w and 0 <= y0 < y1 <= self.h:
            a = cv2.cvtColor(portrait[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)[..., 1]
            a = cv2.GaussianBlur(a, (0, 0), max(1.0, fw / 120.0))
            thr, mask = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            n, labels, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
            best = None
            for k in range(1, n):
                bx, by, bw, bh, area = stats[k]
                wide = bw / float(fw)
                if 0.22 <= wide <= 0.62 and bh < 0.26 * fh and abs((x0 + cent[k][0] - fx) / fw - 0.5) < 0.12:
                    if best is None or area > stats[best][4]:
                        best = k
            if best is not None:
                bx, by, bw, bh, _ = stats[best]
                rows = np.nonzero(labels == best)
                left = rows[0][rows[1] <= bx + 2]
                right = rows[0][rows[1] >= bx + bw - 3]
                if len(left) and len(right):
                    corners = [(x0 + bx, y0 + float(left.mean())), (x0 + bx + bw - 1, y0 + float(right.mean()))]
                    found = True
        fdx, fdy = np.zeros_like(self._head), np.zeros_like(self._head)
        sig = 0.085 * fw
        for (px, py), side in zip(corners, (-1.0, 1.0)):
            # centred a little outside and above the corner, where the cheek lifts
            g = np.exp(-(((self._lx - (px + side * 0.02 * fw)) / sig) ** 2 + ((self._ly - (py - 0.01 * fh)) / sig) ** 2) / 2.0)
            fdx += side * c.smile_out * fw * g
            fdy += -c.smile_lift * fh * g
        return (fdx, fdy), found

    # ── direction ───────────────────────────────────────────────────────────
    def now(self) -> float:
        return self.i / float(self.fps)

    def nod(self, amount: float = 1.0) -> None:
        """An acknowledging nod (while listening)."""
        t = self.now()
        if not any(k == "nod" and t - s < d for k, s, d, _ in self._gestures):
            self._gestures.append(("nod", t, self.cfg.nod_seconds, amount))

    def express(self, emotion: str, intensity: float = 0.7, seconds: float = 2.0) -> None:
        """Hold a tone for `seconds`, then relax."""
        base = TARGETS.get(emotion, TARGETS["neutral"])
        k = max(0.0, min(1.0, float(intensity)))
        self._tone_target = {name: (1.0 + (v - 1.0) * k if name == "gain" else v * k) for name, v in base.items()}
        self._tone_until = self.now() + seconds + self.cfg.emotion_linger

    def _repose(self, amount: float) -> None:
        """Choose a new posture: usually to the other side of where the head is now."""
        c, r = self.cfg, self._rng
        for name, reach in (("deg", c.posture_deg), ("dx", c.posture_x), ("dy", c.posture_y),
                            ("yaw", c.posture_yaw), ("bx", c.posture_body), ("by", 0.6 * c.posture_body)):
            side = -1.0 if self._post[name][2] > 0 else 1.0
            if r.random() < 0.25:
                side = -side
            self._post[name][2] = side * r.uniform(0.3, 1.0) * reach * amount

    def perform(self, direction) -> None:
        """Start performing a sentence now (called as its first frame is shown)."""
        if direction is None:
            return
        t = self.now()
        self.express(direction.emotion, direction.intensity, direction.duration)
        gain = self._tone_target.get("gain", 1.0)
        self._repose(self._motion * gain)                    # a sentence starts from a new posture
        self._next_pose = t + self._rng.uniform(*self.cfg.pose_every_speaking)
        for cue in direction.cues:
            if cue.kind == "blink":
                self._gestures.append(("blink", t + cue.at, 0.0, 1.0))
            else:
                self._gestures.append((cue.kind, t + cue.at, cue.dur, cue.amount * (gain if cue.kind in ("nod", "beat") else 1.0)))

    def cancel(self) -> None:
        """The sentence was cut off: drop what was planned, keep what is under way."""
        t = self.now()
        self._gestures = [g for g in self._gestures if g[1] <= t]
        self._tone_until = min(self._tone_until, t + 0.3)

    # ── motion ──────────────────────────────────────────────────────────────
    @staticmethod
    def _wave(osc, t: float) -> float:
        return sum(w * math.sin(2 * math.pi * f * t + ph) for f, ph, w in osc)

    def _advance(self, mode: str, energy: float) -> Dict[str, float]:
        """Advance the clock one frame and return every channel's value."""
        c = self.cfg
        _, _, fw, fh = self.rect
        t = self.now()
        dt = 1.0 / self.fps
        ease = lambda tau: 1.0 - math.exp(-dt / tau)   # noqa: E731

        self._speaking += ((1.0 if mode == "speaking" else 0.0) - self._speaking) * ease(0.25)
        self._think += ((1.0 if mode == "thinking" else 0.0) - self._think) * ease(0.30)
        self._listen += ((1.0 if mode == "listening" else 0.0) - self._listen) * ease(0.40)
        target_e = max(0.0, min(1.0, float(energy))) if mode == "speaking" else 0.0
        self._energy += (target_e - self._energy) * ease(0.12 if target_e > self._energy else 0.30)

        if t > self._tone_until:
            self._tone_target = dict(TARGETS["neutral"])
        k = ease(c.emotion_tau)
        for name, v in self._tone_target.items():
            self._tone[name] += (v - self._tone[name]) * k
        tone = self._tone

        # Posture: a new one when the talking stops (relax), or when one is due.
        level = self._motion * (c.posture_idle + (1.0 - c.posture_idle) * self._speaking) * tone["gain"]
        if mode != self._mode_prev:
            if self._mode_prev == "speaking":
                self._next_pose = t
            self._mode_prev = mode

        def repose(amount: float) -> None:
            self._repose(amount)
            self._next_pose = t + self._rng.uniform(*(c.pose_every_speaking if mode == "speaking"
                                                      else c.pose_every_idle))
        if t >= self._next_pose:
            repose(level)

        breath = math.sin(2 * math.pi * c.breathe_hz * t)
        dx = c.sway_x * fw * self._wave(self._ox, t)
        dy = c.sway_y * fh * self._wave(self._oy, t)
        deg = c.rot_deg * self._wave(self._or, t)
        yaw = pitch = 0.0
        scale = 1.0 + c.breathe_scale * breath
        brow = tone["brow"] + c.listen_brow * self._listen - 0.10 * self._think
        lean = c.listen_lean * self._listen

        dy += c.speak_follow * fh * self._energy + c.dip_depth * fh * tone["dip"]
        dx += c.think_shift * fw * self._think
        deg += c.think_tilt_deg * self._think + c.tilt_deg * 0.5 * tone["tilt"]

        alive = []
        for g in self._gestures:
            kind, start, dur, amount = g
            if kind == "blink":
                if t >= start:
                    if t - self._last_blink > 0.8 and self._blink_at is None:
                        self._blink_at = self.i + 1          # from the next frame
                    continue
                alive.append(g)
                continue
            if t >= start + dur:
                continue
            alive.append(g)
            if t < start:
                continue
            p = (t - start) / dur
            k = self._motion
            if kind == "nod":            # down-up, with a smaller second dip
                q = (math.sin(math.pi * p) ** 2) * (0.65 + 0.35 * math.cos(2 * math.pi * p))
                dy += k * amount * c.nod_depth * fh * q
                pitch += k * amount * q
            elif kind == "beat":         # one quick dip, bottoming out at 40%
                if t - start < dt:       # the stressed word is also where the head re-sets
                    repose(self._motion * tone["gain"] * (0.55 + 0.45 * min(1.0, amount)))
                q = p / 0.4 if p < 0.4 else 1.0 - (p - 0.4) / 0.6
                dy += k * amount * c.beat_depth * fh * _smooth(q)
                pitch += k * 0.6 * amount * _smooth(q)
                lean += 0.25 * amount * _smooth(q)
            elif kind == "shake":        # a turn left-right-left, dying away
                q = math.sin(2 * math.pi * 1.5 * p) * math.sin(math.pi * p) ** 2
                yaw += k * amount * q
                dx += k * amount * c.shake_width * fw * q
            elif kind == "tilt":
                deg += amount * c.tilt_deg * _held(p)
                lean += 0.5 * amount * _held(p)
            elif kind == "brow":
                brow += amount * _held(p)
        self._gestures = alive
        scale *= 1.0 + c.lean * lean

        # Posture rides a critically damped spring: it arrives without overshoot or a jump.
        om = 2 * math.pi * (c.pose_hz_idle + (c.pose_hz_speaking - c.pose_hz_idle) * self._speaking)
        for st in self._post.values():
            st[1] += (om * om * (st[2] - st[0]) - 2.0 * om * st[1]) * dt
            st[0] += st[1] * dt
        post = {name: st[0] for name, st in self._post.items()}
        deg += post["deg"]
        dx += post["dx"] * fw
        dy += post["dy"] * fh
        yaw += post["yaw"]
        pitch += 0.4 * post["dy"] / max(1e-6, c.posture_y)

        # Eyes: look at the person; aside while thinking; a small glance now and then.
        if t >= self._next_glance and self._think < 0.2:
            self._glance = [self._rng.uniform(-0.45, 0.45), self._rng.uniform(-0.25, 0.2)]
            self._glance_until = t + self._rng.uniform(0.25, 0.9)
            self._next_glance = self._glance_until + max(1.0, self._rng.expovariate(1.0 / c.glance_every))
        glance = self._glance if t < self._glance_until else (0.0, 0.0)
        aim = (c.think_gaze[0] * self._think + glance[0] * (1.0 - self._think),
               c.think_gaze[1] * self._think + glance[1] * (1.0 - self._think))
        for j in (0, 1):                 # eyes jump (saccade), they do not glide
            self._gaze[j] += (aim[j] - self._gaze[j]) * ease(0.045)

        self.i += 1
        self.last = {"dx": dx, "dy": dy, "deg": deg, "scale": scale, "breath": breath,
                     "yaw": yaw, "pitch": pitch, "bx": post["bx"] * fw, "by": post["by"] * fh,
                     "smile": c.rest_smile + tone["smile"], "brow": max(-0.6, min(1.0, brow)),
                     "lids": max(0.0, tone["lids"]),
                     "gaze_x": self._gaze[0], "gaze_y": self._gaze[1]}
        return self.last

    def pose(self, mode: str = "idle", energy: float = 0.0) -> Tuple[float, float, float, float]:
        """Advance the clock one frame; return the head's (dx, dy, degrees, scale)."""
        ch = self._advance(mode, energy)
        return ch["dx"], ch["dy"], ch["deg"], ch["scale"]

    def _closure(self) -> float:
        """Blink state for this frame (spontaneous, or cued by a sentence ending)."""
        if not self._eyes or not self.cfg.blink:
            return 0.0
        c = self.cfg
        t = self.now()
        if self._blink_at is None and t >= self._next_blink:
            self._blink_at = self.i
        if self._blink_at is None:
            return 0.0
        k = self.i - self._blink_at
        if k >= len(c.blink_frames):
            self._blink_at = None
            self._last_blink = t
            # at least blink_min_gap apart, blink_every on average — not a run of blinks at the minimum
            self._next_blink = t + c.blink_min_gap + self._rng.expovariate(
                1.0 / max(0.2, c.blink_every - c.blink_min_gap))
            return 0.0
        return c.blink_frames[k]

    def render(self, frame, mode: str = "idle", energy: float = 0.0):
        """Return `frame` (same size as the portrait) as it should look at this
        instant. Advances the clock by one frame."""
        import cv2
        import numpy as np

        c = self.cfg
        _, _, fw, fh = self.rect
        blink = self._closure()
        ch = self._advance(mode, energy)
        closure = max(blink, 0.30 * ch["lids"])
        out = frame.copy()
        if self._eyes and (closure > 0.01 or abs(ch["gaze_x"]) > 0.02 or abs(ch["gaze_y"]) > 0.02):
            out = self._eyes_now(out, closure, (ch["gaze_x"], ch["gaze_y"]))

        # Head: rigid motion about the base of the neck, as a displacement per cell.
        px, py = self._pivot
        a = math.radians(ch["deg"])
        ca, sa = math.cos(a) * ch["scale"], math.sin(a) * ch["scale"]
        rx, ry = self._lx - px, self._ly - py
        hx = ca * rx - sa * ry + px + ch["dx"] - self._lx
        hy = sa * rx + ca * ry + py + ch["dy"] - self._ly
        # Body: takes part of the head's shift, and rises and falls with the breath.
        bx = c.body_follow * ch["dx"] + ch["bx"]
        by = c.body_follow * ch["dy"] + ch["by"] - c.breathe_lift * fh * ch["breath"]
        disp_x = self._head * hx + self._body * bx + ch["yaw"] * self._yaw_field
        disp_y = (self._head * (hy - 0.6 * c.breathe_lift * fh * ch["breath"]) + self._body * by
                  + ch["pitch"] * self._pitch_field)
        # Expression, in the head's frame.
        if ch["smile"]:
            disp_x += ch["smile"] * self._smile_field[0]
            disp_y += ch["smile"] * self._smile_field[1]
        if ch["brow"] and self.brows_found:
            disp_y -= ch["brow"] * self._brow_field

        map_x = self._gx - cv2.resize(disp_x, (self._lx.shape[1] * self._s, self._lx.shape[0] * self._s),
                                      interpolation=cv2.INTER_LINEAR)[:self.h, :self.w]
        map_y = self._gy - cv2.resize(disp_y, (self._lx.shape[1] * self._s, self._lx.shape[0] * self._s),
                                      interpolation=cv2.INTER_LINEAR)[:self.h, :self.w]
        return cv2.remap(out, map_x, map_y, cv2.INTER_LANCZOS4 if c.lanczos else cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
