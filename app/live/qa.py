"""
qa.py — does a recording behave like a person in a conversation? Measured.

The edge lab answers "is the mouth region as sharp as the photograph". This
module answers the questions that come before it, over the whole recording:

    lips        does the mouth move when the avatar's own voice is heard — and
                how well, and how late, does it follow that voice?
    listening   is the mouth at rest while the *user* is talking?
    body        does anything move relative to the torso (head on the neck, the
                torso itself), or is the whole picture just being slid around?
    background  does the wall stay where it is?
    seams       is there a jump where one generated piece meets the next?
    stability   are the first and the last ten seconds the same quality?

Who is speaking comes from the audio itself (the avatar's track, the user's
track), never from "the mouth looks different" — that proxy passes a frozen face
and fails a listening one. If no audio is given the proxy is used and the result
says so.

Honesty rules, same as the rest of the project:

  * A value that cannot be measured here is `None` and `unavailable[name]` says
    why. It is never 0 and never "pass".
  * A verdict is "pass", "fail" or None (not judged). `body_articulation` can be
    *failed* without a pose model (nothing moves relative to the torso) but can
    only be *passed* with one: sliding or warping a photograph also produces
    motion, and telling an elbow that bends from a picture that stretches needs
    joints. Pose keypoints are used when MediaPipe and its pose model are present
    and joints are visible; identity needs a face-embedding model and the human rubric needs
    people — both are reported as unavailable here.
  * `lip_audio_corr` and `lip_audio_lag_ms` are proxies (mouth opening against
    loudness), not SyncNet. They catch a mouth that does not follow the voice
    and a track that is a few frames off; they do not grade phonemes.

Only numpy and OpenCV are needed, so the same code runs in the edge lab on a
laptop and in the bake-off on the GPU server.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

FPS = 25

# Mouth-zone change per frame, in grey levels (0..255), beyond the change of the
# forehead in the same frame (which carries codec noise and what head motion the
# alignment leaves). On the recordings in docs/LIVE_AVATAR.md a speaking mouth
# measures 4.3–9.1 and a listening one 0.08–0.33, so the two limits sit between.
MOUTH_ACTIVE = 1.0        # at least this while the avatar speaks, or the lips are not articulating
MOUTH_AT_REST = 0.6       # at most this while the user speaks
LIP_CORR_MIN = 0.2        # mouth opening must follow the loudness at least this well
LAG_MIN_FRAMES = 100      # avatar speech needed (4 s) before an offset is worth quoting
# Motion relative to the torso, in % of the face width.
RIGID_HEAD = 1.0          # head against torso below this, and…
RIGID_TORSO = 0.4         # …torso deformation below this = the picture moves as one piece
LIMB_TRAVEL = 8.0         # % of shoulder width an elbow or wrist must travel against the torso
MAX_LAG = 8               # frames searched either way for the lip/voice offset

_MOUTH = (0.25, 0.75, 0.68, 0.92)      # fractions of the face rectangle (x0, x1, y0, y1)
_FOREHEAD = (0.25, 0.75, 0.05, 0.22)
_CROP = (64, 32)


# ── audio ────────────────────────────────────────────────────────────────────
def frame_rms(pcm, rate: int, n_frames: int, fps: float = FPS):
    """Loudness of each video frame's worth of audio."""
    import numpy as np

    pcm = np.asarray(pcm, np.float32).ravel()
    spf = rate / float(fps)
    env = np.zeros(n_frames, np.float32)
    for i in range(n_frames):
        seg = pcm[int(i * spf):int((i + 1) * spf)]
        if len(seg):
            env[i] = float(np.sqrt(np.mean(seg ** 2)))
    return env


def speech_mask(pcm, rate: int, n_frames: int, fps: float = FPS, rel: float = 0.08, floor: float = 0.003,
                hang: int = 4, least: int = 2):
    """(is there speech in this frame, loudness per frame) from the audio itself.

    Quiet words stay speech: the threshold is low against the loud parts and a
    gap shorter than `hang` frames between two sounds is bridged, so a soft
    consonant inside a sentence is not called silence.
    """
    import numpy as np

    env = frame_rms(pcm, rate, n_frames, fps)
    if not len(env) or float(env.max()) < floor:
        return np.zeros(n_frames, bool), env
    on = env > max(floor, rel * float(np.percentile(env[env > floor], 95)))
    idx = np.flatnonzero(on)
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= hang:
            on[a:b] = True
    start = None                                           # a click is not a word
    for i in range(n_frames + 1):
        if i < n_frames and on[i]:
            start = i if start is None else start
        elif start is not None:
            if i - start < least:
                on[start:i] = False
            start = None
    return on, env


def _best_lag(np, video, audio, max_lag: int = MAX_LAG):
    """Pearson r of video[t] against audio[t - lag], best over the lags, with the
    peak refined between frames. Positive lag = the picture trails the voice."""
    scores = {}
    for lag in range(-max_lag, max_lag + 1):
        x, y = (video[lag:], audio[:len(audio) - lag]) if lag >= 0 else (video[:lag], audio[-lag:])
        n = min(len(x), len(y))
        if n < 10 or float(np.std(x[:n])) < 1e-6 or float(np.std(y[:n])) < 1e-9:
            continue
        scores[lag] = float(np.corrcoef(x[:n], y[:n])[0, 1])
    if not scores:
        return None, None
    lag = max(scores, key=scores.get)
    fine = float(lag)
    if lag - 1 in scores and lag + 1 in scores:
        a, b, c = scores[lag - 1], scores[lag], scores[lag + 1]
        if (a - 2 * b + c) < -1e-9:
            fine = lag + 0.5 * (a - c) / (a - 2 * b + c)
    return scores[lag], fine


# ── picture ──────────────────────────────────────────────────────────────────
def face_rect(still):
    """Largest frontal face as (x, y, w, h), or None."""
    import cv2

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(cv2.cvtColor(still, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return int(x), int(y), int(w), int(h)


class Recording:
    """The signals of one recording against the still it was made from.

    Frames are handed in one at a time and not kept, so a minute of video costs
    a few megabytes: `add(frame)` for each, then `metrics(...)`.
    """

    def __init__(self, still, rect=None, fps: float = FPS) -> None:
        import cv2
        import numpy as np

        self._cv2, self._np, self.fps = cv2, np, float(fps)
        self.h, self.w = still.shape[:2]
        rect = rect or face_rect(still)
        if rect is None:
            raise RuntimeError("no face found in the still")
        self.rect = fx, fy, fw, fh = rect
        self._g0 = cv2.cvtColor(still, cv2.COLOR_BGR2GRAY)

        seed = np.zeros((self.h, self.w), np.uint8)       # the rigid part of the face: eyes, nose, brow
        seed[fy + int(0.15 * fh):fy + int(0.58 * fh), fx + int(0.08 * fw):fx + int(0.92 * fw)] = 255
        face_pts = cv2.goodFeaturesToTrack(self._g0, 150, 0.01, 6, mask=seed)
        self._face = np.zeros((0, 2), np.float32) if face_pts is None else face_pts.reshape(-1, 2)

        pts = cv2.goodFeaturesToTrack(self._g0, 700, 0.004, max(6, int(0.012 * self.w)))
        pts = np.zeros((0, 2), np.float32) if pts is None else pts.reshape(-1, 2)
        edge = 0.04 * min(self.w, self.h)                 # a point at the border leaves the picture when it moves
        pts = pts[(pts[:, 0] > edge) & (pts[:, 0] < self.w - edge) & (pts[:, 1] > edge) & (pts[:, 1] < self.h - edge)]
        x, y = pts[:, 0], pts[:, 1]
        cx = fx + fw / 2.0
        self._group = {
            "head": (x > fx - 0.05 * fw) & (x < fx + 1.05 * fw) & (y > fy - 0.1 * fh) & (y < fy + 0.95 * fh),
            "torso": (y > fy + 1.35 * fh) & (np.abs(x - cx) < 1.6 * fw),
            "background": (y < fy + 0.8 * fh) & ((x < fx - 0.85 * fw) | (x > fx + 1.85 * fw)),
        }
        self._pts = pts
        self._all = np.concatenate([self._face, pts]).astype(np.float32).reshape(-1, 1, 2)

        self._mouth0 = self._crop(self._g0, _MOUTH)
        self._prev_mouth = self._prev_skin = self._prev_small = None
        self.mouth, self.mouth_motion, self.skin_motion, self.change, self.sharp = [], [], [], [], []
        self.roll, self.track, self.track_ok = [], [], []

    def _crop(self, gray, zone):
        cv2, np = self._cv2, self._np
        fx, fy, fw, fh = self.rect
        x0, x1, y0, y1 = zone
        part = gray[max(0, fy + int(y0 * fh)):min(self.h, fy + int(y1 * fh)),
                    max(0, fx + int(x0 * fw)):min(self.w, fx + int(x1 * fw))]
        return cv2.resize(part, _CROP, interpolation=cv2.INTER_AREA).astype(np.float32)

    def add(self, frame) -> None:
        cv2, np = self._cv2, self._np
        if frame.shape[:2] != (self.h, self.w):
            frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        nf = len(self._face)
        if len(self._all):
            p, st, _ = cv2.calcOpticalFlowPyrLK(self._g0, gray, self._all, None, winSize=(31, 31), maxLevel=4)
            p, ok = p.reshape(-1, 2), st.ravel() == 1
        else:
            p, ok = np.zeros((0, 2), np.float32), np.zeros(0, bool)

        m = None
        if ok[:nf].sum() >= 6:                            # frame → still, from the rigid part of the face
            m = cv2.estimateAffinePartial2D(p[:nf][ok[:nf]], self._face[ok[:nf]], method=cv2.RANSAC,
                                            ransacReprojThreshold=2.0)[0]
        if m is None:
            m = np.float32([[1, 0, 0], [0, 1, 0]])
        self.roll.append(float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))))
        steady = cv2.warpAffine(gray, m, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mouth, skin = self._crop(steady, _MOUTH), self._crop(steady, _FOREHEAD)
        self.mouth.append(mouth)
        self.mouth_motion.append(0.0 if self._prev_mouth is None else float(np.abs(mouth - self._prev_mouth).mean()))
        self.skin_motion.append(0.0 if self._prev_skin is None else float(np.abs(skin - self._prev_skin).mean()))
        self._prev_mouth, self._prev_skin = mouth, skin

        small = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
        self.change.append(0.0 if self._prev_small is None else float(np.abs(small - self._prev_small).mean()))
        self._prev_small = small
        fx, fy, fw, fh = self.rect
        face = steady[max(0, fy):fy + fh, max(0, fx):fx + fw]
        self.sharp.append(float(cv2.Laplacian(cv2.resize(face, (256, 256), interpolation=cv2.INTER_AREA),
                                              cv2.CV_32F).var()) if face.size else 0.0)
        self.track.append(p[nf:].astype(np.float32))
        self.track_ok.append(ok[nf:])

    # ── body ────────────────────────────────────────────────────────────────
    def _fit(self, src, dst):
        if len(src) < 6:
            return None
        return self._cv2.estimateAffinePartial2D(src, dst, method=self._cv2.RANSAC, ransacReprojThreshold=3.0)[0]

    def _body(self, out: dict, unavailable: dict) -> None:
        np = self._np
        fw = float(self.rect[2])
        head, torso, wall = (self._group[k] for k in ("head", "torso", "background"))
        out.update(tracked_points={k: int(v.sum()) for k, v in self._group.items()})
        pct = lambda v: round(100.0 * float(v) / fw, 2)   # noqa: E731

        def spread(v):                                    # travel of a 2-D point over the recording
            v = np.asarray(v, np.float32)
            return float(np.hypot(*(np.percentile(v, 98, axis=0) - np.percentile(v, 2, axis=0))))

        if wall.sum() >= 6:
            drift = [float(np.median(np.linalg.norm(p[wall & ok] - self._pts[wall & ok], axis=1)))
                     for p, ok in zip(self.track, self.track_ok) if (wall & ok).sum() >= 4]
            if drift:
                out["background_drift_pct"] = pct(np.percentile(drift, 95))
        if out.get("background_drift_pct") is None:
            out["background_drift_pct"] = None
            unavailable["background_drift_pct"] = "too little texture beside the head to track the background"

        if torso.sum() < 8:
            for key in ("global_motion_pct", "head_vs_torso_pct", "head_vs_torso_deg", "torso_nonrigid_pct"):
                out[key] = None
                unavailable[key] = "the torso is not in the picture (or has nothing to track)"
            return
        h0, t0 = self._pts[head].mean(axis=0) if head.sum() else None, self._pts[torso].mean(axis=0)
        centre, rel, turn, bend, lost = [], [], [], [], 0
        for p, ok in zip(self.track, self.track_ok):
            mt = self._fit(self._pts[torso & ok], p[torso & ok])
            if mt is None:
                lost += 1
                continue
            at = lambda m, q: m[:, :2] @ q + m[:, 2]      # noqa: E731
            centre.append(at(mt, t0) - t0)
            fitted = self._pts[torso & ok] @ mt[:, :2].T + mt[:, 2]
            # how far torso points are from where a rigid torso would put them: the 80th
            # percentile, so a few mistracked points do not count but a moving arm does
            bend.append(float(np.percentile(np.linalg.norm(p[torso & ok] - fitted, axis=1), 80)))
            mh = self._fit(self._pts[head & ok], p[head & ok]) if h0 is not None else None
            if mh is not None:
                rel.append(at(mh, h0) - at(mt, h0))       # where the head is, against where the torso would carry it
                turn.append(float(np.degrees(np.arctan2(mh[1, 0], mh[0, 0]) - np.arctan2(mt[1, 0], mt[0, 0]))))
        out["tracking_lost_frames"] = lost
        if lost > 0.3 * len(self.track) or len(centre) < 5:
            for key in ("global_motion_pct", "head_vs_torso_pct", "head_vs_torso_deg", "torso_nonrigid_pct"):
                out[key] = None
                unavailable[key] = f"torso tracking lost in {lost} of {len(self.track)} frames"
            return
        out["global_motion_pct"] = pct(spread(centre))
        out["torso_nonrigid_pct"] = pct(np.percentile(bend, 95))
        if len(rel) >= 5:
            out["head_vs_torso_pct"] = pct(spread(rel))
            out["head_vs_torso_deg"] = round(float(np.percentile(turn, 98) - np.percentile(turn, 2)), 2)
        else:
            out["head_vs_torso_pct"] = out["head_vs_torso_deg"] = None
            unavailable["head_vs_torso_pct"] = unavailable["head_vs_torso_deg"] = "head could not be tracked"

    # ── result ──────────────────────────────────────────────────────────────
    def metrics(self, *, avatar_audio=None, user_audio=None, rate: int = 16000, speaking: Optional[Sequence] = None,
                speaking_source: Optional[str] = None, seams: Optional[Iterable[int]] = None,
                keypoints: Optional[dict] = None, window_s: float = 10.0) -> dict:
        """All measurements of the recording.

        avatar_audio / user_audio   mono float PCM at `rate`, each starting at frame 0
        speaking                    per-frame flags from a timeline or the engine, used when there is
                                    no avatar audio (`speaking_source` names where they came from)
        seams                       frame numbers where one generated piece starts after another
        keypoints                   result of `pose_keypoints()`, when a pose model is available
        """
        np = self._np
        n = len(self.mouth)
        if n < 3:
            raise RuntimeError("fewer than three frames to measure")
        out: dict = {"frames": n, "duration_s": round(n / self.fps, 2)}
        unavailable: dict = {}
        verdicts: dict = {}
        motion = np.asarray(self.mouth_motion, np.float32)
        excess = motion - np.asarray(self.skin_motion, np.float32)

        # who is speaking, and how we know
        env = None
        if avatar_audio is not None:
            talk, env = speech_mask(avatar_audio, rate, n, self.fps)
            source = "avatar_audio"
        elif speaking is not None:
            talk = np.zeros(n, bool)
            talk[:min(n, len(speaking))] = np.asarray(speaking, bool)[:n]
            source = speaking_source or "timeline"
        else:
            rest = np.stack(self.mouth) - self._mouth0
            moved = np.abs(rest).mean(axis=(1, 2))
            talk = moved > max(4.0, 0.5 * float(np.percentile(moved, 90)))
            source = "mouth_proxy"
            out["speech_mask_note"] = ("no audio and no timeline were given: frames where the mouth differs from the "
                                       "still are called speech. That cannot fail a frozen face — give the avatar's audio")
        heard = None
        if user_audio is not None:
            heard, _ = speech_mask(user_audio, rate, n, self.fps)
            heard = heard & ~talk
        out.update(speech_mask_source=source, speaking_frames=int(talk.sum()),
                   user_speaking_frames=None if heard is None else int(heard.sum()))

        # lips while the avatar speaks
        mean = lambda mask: round(float(max(0.0, excess[mask].mean())), 3) if mask.sum() >= 3 else None  # noqa: E731
        out["mouth_activity_speech"] = mean(talk)
        out["mouth_activity_idle"] = mean(~talk & (~heard if heard is not None else True))
        out["lip_audio_corr"] = out["lip_audio_lag_ms"] = out["lip_motion_corr"] = None
        if source == "mouth_proxy":
            unavailable["lips"] = "who is speaking was guessed from the mouth itself, so this would be circular"
            verdicts["lips"] = None
        elif out["mouth_activity_speech"] is None:
            unavailable["mouth_activity_speech"] = unavailable["lips"] = "the avatar does not speak in this recording"
            verdicts["lips"] = None
        else:
            if env is None:
                unavailable["lip_audio_corr"] = unavailable["lip_audio_lag_ms"] = "no avatar audio given"
            else:
                quiet = ~talk
                rest = np.median(np.stack([self.mouth[i] for i in np.flatnonzero(quiet)]), axis=0) \
                    if quiet.sum() >= 5 else self._mouth0
                opening = np.asarray([float(np.abs(m - rest).mean()) for m in self.mouth], np.float32)
                loud = np.convolve(env, np.ones(3, np.float32) / 3.0, mode="same")
                r, lag = _best_lag(np, opening, loud)
                if r is None:
                    unavailable["lip_audio_corr"] = unavailable["lip_audio_lag_ms"] = "the mouth does not change at all"
                else:
                    out["lip_audio_corr"] = round(r, 3)
                    out["_lag"] = int(round(lag))
                    if talk.sum() >= LAG_MIN_FRAMES:
                        out["lip_audio_lag_ms"] = round(1000.0 * lag / self.fps, 1)
                    else:
                        unavailable["lip_audio_lag_ms"] = (f"{int(talk.sum())} frames of avatar speech are too few "
                                                           f"to estimate an offset (needs {LAG_MIN_FRAMES})")
                r2, _ = _best_lag(np, motion, loud)
                out["lip_motion_corr"] = None if r2 is None else round(r2, 3)
            ok = out["mouth_activity_speech"] >= MOUTH_ACTIVE and (
                out["lip_audio_corr"] is None and env is None or (out["lip_audio_corr"] or 0.0) >= LIP_CORR_MIN)
            verdicts["lips"] = "pass" if ok else "fail"

        # lips while the user speaks
        out["mouth_activity_listening"] = None
        if heard is None:
            unavailable["mouth_activity_listening"] = unavailable["listening"] = "no user audio given"
            verdicts["listening"] = None
        elif heard.sum() < 3:
            unavailable["mouth_activity_listening"] = unavailable["listening"] = "the user does not speak in this recording"
            verdicts["listening"] = None
        else:
            out["mouth_activity_listening"] = mean(heard)
            verdicts["listening"] = "pass" if out["mouth_activity_listening"] <= MOUTH_AT_REST else "fail"

        # body
        self._body(out, unavailable)
        out["head_roll_range_deg"] = round(float(np.percentile(self.roll, 98) - np.percentile(self.roll, 2)), 2)
        joints = (keypoints or {}).get("joints")
        out["keypoints"] = joints
        if not joints:
            unavailable["keypoints"] = (keypoints or {}).get("reason") or "no pose model was run"
        limbs = {k: v for k, v in (joints or {}).items() if k.split("_")[-1] in ("elbow", "wrist") and v["visible"]}
        rigid = (out.get("head_vs_torso_pct") is not None and out["head_vs_torso_pct"] < RIGID_HEAD
                 and out["torso_nonrigid_pct"] < RIGID_TORSO)
        out["torso_is_rigid"] = None if out.get("torso_nonrigid_pct") is None else bool(
            out["torso_nonrigid_pct"] < RIGID_TORSO)       # shoulders and chest move only as one piece
        out["limb_travel_pct"] = round(max(v["travel_pct"] for v in limbs.values()), 1) if limbs else None
        if limbs:
            verdicts["body_articulation"] = "pass" if out["limb_travel_pct"] >= LIMB_TRAVEL else "fail"
        elif rigid:
            verdicts["body_articulation"] = "fail"
            out["body_note"] = "nothing moves relative to the torso: the picture moves as one piece, or not at all"
        else:
            verdicts["body_articulation"] = None
            unavailable["limb_travel_pct"] = unavailable["body_articulation"] = (
                "no elbow or wrist is visible to a pose model" if joints else
                "something moves relative to the torso, but without joints from a pose model a bending arm "
                "cannot be told from a stretched photograph")

        # seams
        change = np.asarray(self.change, np.float32)
        marks = sorted({int(s) for s in (seams or []) if 1 <= int(s) < n})
        out["seams"] = len(marks)
        if marks:                                         # against an ordinary frame of speech, not of idling
            usual = change[talk] if talk.sum() >= 10 else change[1:]
            out["seam_jump_ratio"] = round(float(change[marks].mean()) / max(float(np.median(usual)), 1e-3), 2)
        else:
            out["seam_jump_ratio"] = None
            unavailable["seam_jump_ratio"] = "no seam positions were given"

        # the whole duration, piece by piece
        per = max(1, int(round(window_s * self.fps)))
        shift = out.pop("_lag", 0)
        sharp = np.asarray(self.sharp, np.float32)
        out["windows"] = []
        for a in range(0, n, per):
            b = min(n, a + per)
            if b - a < per // 2 and a:
                break
            piece = {"start_s": round(a / self.fps, 1), "end_s": round(b / self.fps, 1),
                     "speaking_frames": int(talk[a:b].sum()), "sharpness": round(float(np.median(sharp[a:b])), 1),
                     "mouth_activity_speech": None, "lip_audio_corr": None}
            if talk[a:b].sum() >= 3:
                piece["mouth_activity_speech"] = round(float(max(0.0, excess[a:b][talk[a:b]].mean())), 3)
            if env is not None and out["lip_audio_corr"] is not None and talk[a:b].sum() >= 10:
                v = np.asarray([float(np.abs(m - rest).mean()) for m in self.mouth[a:b]], np.float32)
                e = np.roll(loud, shift)[a:b]
                if float(v.std()) > 1e-6 and float(e.std()) > 1e-9:
                    piece["lip_audio_corr"] = round(float(np.corrcoef(v, e)[0, 1]), 3)
            out["windows"].append(piece)
        first, last = out["windows"][0], out["windows"][-1]
        out["sharpness_last_vs_first"] = round(last["sharpness"] / max(first["sharpness"], 1e-6), 3) \
            if len(out["windows"]) > 1 else None
        if out["sharpness_last_vs_first"] is None:
            unavailable["sharpness_last_vs_first"] = f"the recording is shorter than two {window_s:g} s windows"

        out["identity"] = None
        unavailable["identity"] = "needs a face-embedding model; none is installed"
        out["human_rating"] = None
        unavailable["human_rating"] = "not rated by people"
        out["verdicts"], out["unavailable"] = verdicts, unavailable
        return out


def conversation_metrics(frames, still, *, fps: float = FPS, rect=None, **kw) -> dict:
    """`Recording` over an iterable of frames. See `Recording.metrics` for the keywords."""
    rec = Recording(still, rect=rect, fps=fps)
    for frame in frames:
        rec.add(frame)
    return rec.metrics(**kw)


def measure_file(video: str, audio: Optional[str] = None, *, still=None, seams: Optional[Iterable[int]] = None,
                 pose_model: Optional[str] = None) -> dict:
    """The conversation checks for a video file whose sound is the avatar alone
    (a bake-off render). The still is the file's first frame unless one is given;
    frames are read one at a time, so a minute of video is fine."""
    import subprocess

    import cv2
    import numpy as np

    def frames():
        cap = cv2.VideoCapture(video)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        finally:
            cap.release()

    cap = cv2.VideoCapture(video)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or FPS)
    cap.release()
    rec = None
    for frame in frames():
        if rec is None:
            rec = Recording(frame if still is None else still, fps=fps)
        rec.add(frame)
    if rec is None:
        raise RuntimeError(f"no frames decoded from {video}")
    pcm = None
    if audio:
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", audio, "-vn", "-ac", "1", "-ar", "16000",
                              "-f", "f32le", "pipe:1"], check=True, stdout=subprocess.PIPE).stdout
        pcm = np.frombuffer(raw, np.float32)
    out = rec.metrics(avatar_audio=pcm, rate=16000, seams=seams, keypoints=pose_keypoints(frames(), pose_model, fps=fps))
    out["still"] = "first frame of the video" if still is None else "given"
    return out


# ── joints (optional) ────────────────────────────────────────────────────────
_JOINTS = {"nose": 0, "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14, "l_wrist": 15, "r_wrist": 16}
POSE_MODEL_ENV = "POSE_LANDMARKER_TASK"


def pose_keypoints(frames, model: Optional[str] = None, fps: float = FPS, every: int = 2,
                   visible: float = 0.6) -> dict:
    """Nose, shoulders, elbows and wrists over the recording, relative to the torso.

    Returns {"joints": {name: {"visible", "seen_ratio", "travel_pct"}}} — travel is
    how far the joint moves against the middle of the shoulders, in % of shoulder
    width, so sliding or zooming the whole picture counts for nothing. A joint is
    "visible" only if the model is confident of it, inside the picture, in at
    least half of the frames; a joint it has to guess below the frame is not.

    Needs MediaPipe (`pip install mediapipe`) and its pose model: `model`, or the
    POSE_LANDMARKER_TASK environment variable, is the path of a
    pose_landmarker_*.task file. Without either: {"joints": None, "reason": …}.
    """
    import os

    import numpy as np

    model = model or os.environ.get(POSE_MODEL_ENV)
    if not model or not os.path.exists(model):
        return {"joints": None, "reason": f"no pose model: set {POSE_MODEL_ENV} to a MediaPipe pose_landmarker .task file"}
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as tasks
        from mediapipe.tasks.python import vision

        finder = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_poses=1))
    except Exception as exc:  # noqa: BLE001 — not installed, or the model file is not one
        return {"joints": None, "reason": f"pose model could not be loaded ({type(exc).__name__}: {str(exc)[:80]})"}
    seen = {k: [] for k in _JOINTS}
    total = 0
    try:
        for i, frame in enumerate(frames):
            if i % every:
                continue
            total += 1
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = finder.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                          int(round(i * 1000.0 / fps)))
            if not res.pose_landmarks:
                continue
            lm = res.pose_landmarks[0]
            at = lambda j: np.float32([lm[j].x * frame.shape[1], lm[j].y * frame.shape[0]])  # noqa: E731
            inside = lambda j: (min(lm[j].visibility, lm[j].presence) >= visible  # noqa: E731
                                and 0.0 <= lm[j].x <= 1.0 and 0.0 <= lm[j].y <= 1.0)
            if not (inside(11) and inside(12)):
                continue
            mid, width = (at(11) + at(12)) / 2.0, float(np.linalg.norm(at(11) - at(12)))
            if width < 4:
                continue
            for name, j in _JOINTS.items():
                if inside(j):
                    seen[name].append((at(j) - mid) / width)
    finally:
        finder.close()
    if not total:
        return {"joints": None, "reason": "no frames"}
    joints = {}
    for name, pts in seen.items():
        ratio = len(pts) / float(total)
        travel = None
        if len(pts) >= 5:
            p = np.asarray(pts, np.float32)
            travel = round(100.0 * float(np.hypot(*(np.percentile(p, 98, axis=0) - np.percentile(p, 2, axis=0)))), 1)
        joints[name] = {"visible": bool(ratio >= 0.5 and travel is not None), "seen_ratio": round(ratio, 2),
                        "travel_pct": travel}
    return {"joints": joints, "model": "mediapipe pose landmarker"}
