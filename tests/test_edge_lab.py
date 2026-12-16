"""
tests/test_edge_lab.py — the edge bench (scripts/edge_lab.py) and the mouth
restoration stage of the live lip engine.

No model weights, no GPU, no network: the measurement runs on the portrait with
synthetic damage, the restoration stage with a stand-in network.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lab():
    spec = importlib.util.spec_from_file_location("edge_lab", ROOT / "scripts" / "edge_lab.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["edge_lab"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_connector_specs(lab):
    assert lab.parse_clip("v4=live:wav2lip_stream?restore=gfpgan&batch=4&presence=false") == (
        "v4", "live", "wav2lip_stream", {"restore": "gfpgan", "batch": 4, "presence": False})
    assert lab.parse_clip("ref=video:C:/clips/a.mp4") == ("ref", "video", "C:/clips/a.mp4", {})
    assert lab.parse_clip("x=offline:fullface")[1:3] == ("offline", "fullface")
    for bad in ("nameless", "a=web:thing", "a=live:"):
        with pytest.raises(SystemExit):
            lab.parse_clip(bad)


def test_a_soft_mouth_patch_scores_worse_than_the_photograph(lab):
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "CascadeClassifier"):
        pytest.skip("OpenCV build without Haar cascades")
    from app.lipsync import _detect_face_rect

    still = cv2.imread(str(ROOT / "notebook_assets" / "avatars" / "professional.png"))
    rect = _detect_face_rect(still)
    if rect is None:
        pytest.skip("no face found in the test portrait")
    x, y, w, h = rect
    lower = (slice(y + int(0.55 * h), min(still.shape[0], y + int(1.05 * h))), slice(x, x + w))

    def clip(damage):
        frames = []
        for i in range(12):
            f = still.copy()
            if 2 <= i < 10:                               # "speaking": the mouth region is redrawn
                f[lower] = damage(f[lower], i)
            frames.append(f)
        return frames, [2 <= i < 10 for i in range(12)]

    def darker(part, i):                                  # a change that keeps every edge and pore
        return np.clip(part.astype(np.int16) - 12, 0, 255).astype(np.uint8)

    def smooth(part, i):                                  # what an upscaled 96px mouth does
        return cv2.GaussianBlur(part, (0, 0), 3.0)

    frames, speaking = clip(darker)
    sharp, _ = lab.measure(frames, still, speaking)
    frames, speaking = clip(smooth)
    soft, crops = lab.measure(frames, still, speaking)
    assert 0.9 < sharp["lip_edge"] < 1.1 and 0.9 < sharp["patch"] < 1.1 and sharp["texture_chin"] > 0.9
    assert soft["lip_edge"] < 0.8 and soft["patch"] < 0.5 and soft["texture_chin"] < 0.5
    assert soft["texture_forehead"] > 0.9                 # the untouched part of the face stays the reference
    assert soft["speaking_frames"] == 8 and len(crops) == 6
    assert soft["background"] < 0.05 and soft["flicker"] < 0.2


def test_restoration_only_touches_where_the_mouth_changed():
    cv2 = pytest.importorskip("cv2")
    torch = pytest.importorskip("torch")
    from app.live.wav2lip_stream import Wav2LipStream

    eng = object.__new__(Wav2LipStream)                   # the stage alone: no lip model, no weights
    eng._np, eng._cv2, eng._torch, eng.device = np, cv2, torch, "cpu"
    size = 512
    portrait = np.full((size, size, 3), 120, np.uint8)
    eng._box = (128, 192, 384, 448)
    x1, y1, x2, y2 = eng._box
    eng._sigma = 4.0
    eng._orig_low = cv2.GaussianBlur(portrait[y1:y2, x1:x2].astype(np.float32), (0, 0), eng._sigma)
    eng._mask = np.ones((y2 - y1, x2 - x1, 1), np.float32)
    eng._restore_strength, eng._restore_gate = 1.0, (6.0, 16.0)
    eng._to_ffhq = np.float32([[1, 0, 0], [0, 1, 0]])     # the portrait already is the 512 layout
    eng._from_ffhq = np.float32([[1, 0, -x1], [0, 1, -y1]])

    class Whiten:                                         # a "network" whose output is unmistakable
        def __call__(self, t, return_rgb=False):
            assert t.is_contiguous() and t.shape[1:] == (3, 512, 512)   # what the real one needs
            return (torch.ones_like(t),)

    eng._restorer = Whiten()
    spoken = portrait.copy()
    spoken[300:340, 216:296] = 40                         # the mouth step drew an opening here
    silent = portrait.copy()
    out = eng._restore([spoken.copy(), silent.copy()], [1.0, 0.0])
    assert np.array_equal(out[1], silent)                 # a frame that does not speak is not touched
    assert out[0][320, 256].min() > 240                   # the opening is redrawn by the network…
    assert np.array_equal(out[0][:y1], spoken[:y1])       # …nothing outside the crop is…
    assert np.abs(out[0][y1 + 4, x1 + 4].astype(int) - 120).max() <= 2   # …nor skin the mouth step left alone


def test_restore_mode_is_validated():
    from app.live.wav2lip_stream import RESTORE_MODES, Wav2LipStream

    eng = object.__new__(Wav2LipStream)
    eng._np, eng._cv2, eng.device = np, None, "cpu"
    eng._restorer, eng.restore = None, "off"
    assert RESTORE_MODES == ("off", "auto", "gfpgan")
    with pytest.raises(ValueError):
        eng._setup_restore("sharpen-it")
    eng._setup_restore("off")
    eng._setup_restore("auto")                            # on a CPU "auto" means off: a second a frame is not live
    assert eng._restorer is None and eng.restore == "off"


# ── conversation checks (app/live/qa.py; handoff Phase 0) ────────────────────
@pytest.fixture(scope="module")
def portrait():
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "CascadeClassifier"):
        pytest.skip("OpenCV build without Haar cascades")
    from app.live import qa

    still = cv2.imread(str(ROOT / "notebook_assets" / "avatars" / "professional.png"))
    rect = qa.face_rect(still)
    if rect is None:
        pytest.skip("no face found in the test portrait")
    return still, rect


def voice(seconds, rate=16000, syllables=3.0):
    """Something with the rhythm of speech: a tone that swells and fades a few times a second."""
    t = np.arange(int(rate * seconds)) / rate
    return (0.3 * np.abs(np.sin(np.pi * syllables * t)) * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


def loudness(pcm, frames, rate=16000):
    return np.asarray([np.sqrt(np.mean(pcm[i * rate // 25:(i + 1) * rate // 25] ** 2)) for i in range(frames)])


def talking(still, rect, opening):
    """The portrait with a mouth drawn open by `opening` (0..1) — a stand-in lip model."""
    import cv2

    x, y, w, h = rect
    f = still.copy()
    if opening > 0.02:
        cv2.ellipse(f, (x + w // 2, y + int(0.8 * h)), (int(0.16 * w), max(1, int(0.09 * h * opening))), 0, 0, 360,
                    (40, 30, 60), -1, cv2.LINE_AA)
    return f


def test_speech_mask_keeps_quiet_words_and_ignores_a_click():
    from app.live import qa

    rate = 16000
    pcm = np.zeros(rate * 3, np.float32)
    t = np.arange(rate // 2) / rate
    pcm[rate // 2:rate] = 0.4 * np.sin(2 * np.pi * 200 * t)          # a loud word, 0.5–1.0 s
    pcm[rate + 1600:rate + 1600 + rate // 2] = 0.05 * np.sin(2 * np.pi * 200 * t)   # a quiet one, 1.1–1.6 s
    pcm[2 * rate + 8000:2 * rate + 8160] = 0.5                       # a 10 ms click at 2.5 s
    on, env = qa.speech_mask(pcm, rate, 75)
    assert on[13:25].all() and on[28:40].all()                       # both words, the quiet one included
    assert on[25:28].all()                                           # the short gap between them is not a pause
    assert not on[:12].any() and not on[42:].any()                   # silence and the click are not speech
    assert qa.speech_mask(np.zeros(rate, np.float32), rate, 25)[0].sum() == 0


def test_a_still_face_under_the_avatars_own_voice_fails_the_lip_check(portrait):
    from app.live import qa

    still, rect = portrait
    frames = [still] * 60
    m = qa.conversation_metrics(frames, still, rect=rect, avatar_audio=voice(2.4))
    assert m["speech_mask_source"] == "avatar_audio" and m["speaking_frames"] >= 50
    assert m["verdicts"]["lips"] == "fail" and m["mouth_activity_speech"] == 0.0
    assert m["lip_audio_corr"] is None and "lip_audio_corr" in m["unavailable"]   # not 0, not a pass: unmeasurable
    # …which is exactly what guessing speech from the mouth could never report
    guess = qa.conversation_metrics(frames, still, rect=rect)
    assert guess["speech_mask_source"] == "mouth_proxy" and guess["speaking_frames"] == 0
    assert guess["verdicts"]["lips"] is None and "speech_mask_note" in guess


def test_a_still_face_while_only_the_user_talks_passes_listening(portrait):
    from app.live import qa

    still, rect = portrait
    m = qa.conversation_metrics([still] * 60, still, rect=rect, avatar_audio=np.zeros(16000 * 2, np.float32),
                                user_audio=voice(2.4))
    assert m["user_speaking_frames"] >= 50 and m["speaking_frames"] == 0
    assert m["verdicts"]["listening"] == "pass" and m["mouth_activity_listening"] == 0.0
    assert m["verdicts"]["lips"] is None and "lips" in m["unavailable"]           # it never spoke: nothing to judge


def test_a_mouth_that_moves_while_the_user_talks_fails_listening(portrait):
    from app.live import qa

    still, rect = portrait
    user = voice(2.4)
    frames = [talking(still, rect, v) for v in np.clip(loudness(user, 60) / 0.2, 0, 1)]
    m = qa.conversation_metrics(frames, still, rect=rect, avatar_audio=np.zeros(16000 * 2, np.float32), user_audio=user)
    assert m["verdicts"]["listening"] == "fail" and m["mouth_activity_listening"] > qa.MOUTH_AT_REST


def test_lips_that_follow_the_voice_pass_and_a_late_picture_is_measured(portrait):
    from app.live import qa

    still, rect = portrait
    pcm = voice(5.6, syllables=2.3)
    opening = np.clip(loudness(pcm, 140) / 0.2, 0, 1)
    opening[:10] = 0                                                  # it starts and ends with the mouth shut
    opening[130:] = 0
    pcm[:10 * 640] = 0
    pcm[130 * 640:] = 0
    frames = [talking(still, rect, v) for v in opening]
    m = qa.conversation_metrics(frames, still, rect=rect, avatar_audio=pcm)
    assert m["verdicts"]["lips"] == "pass" and m["lip_audio_corr"] > 0.8 and abs(m["lip_audio_lag_ms"]) <= 25
    late = qa.conversation_metrics([frames[0]] * 3 + frames[:-3], still, rect=rect, avatar_audio=pcm)
    assert 95 <= late["lip_audio_lag_ms"] <= 145                      # three frames = 120 ms behind the voice
    assert m["windows"][0]["speaking_frames"] == m["speaking_frames"]
    # two seconds of speech are not enough to quote an offset: said, not guessed
    brief = qa.conversation_metrics(frames[:60], still, rect=rect, avatar_audio=pcm[:60 * 640])
    assert brief["lip_audio_lag_ms"] is None and "too few" in brief["unavailable"]["lip_audio_lag_ms"]
    assert brief["lip_audio_corr"] > 0.8 and brief["verdicts"]["lips"] == "pass"


def test_sliding_the_whole_portrait_is_not_body_articulation(portrait):
    import cv2

    from app.live import qa

    still, rect = portrait
    h, w = still.shape[:2]
    frames = []
    for i in range(40):
        dx, dy = 14.0 * np.sin(i / 6.0), 6.0 * np.sin(i / 9.0)
        frames.append(cv2.warpAffine(still, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE))
    m = qa.conversation_metrics(frames, still, rect=rect)
    assert m["global_motion_pct"] > 5.0                              # it does move — as one piece
    assert m["head_vs_torso_pct"] < qa.RIGID_HEAD and m["torso_nonrigid_pct"] < qa.RIGID_TORSO
    assert m["verdicts"]["body_articulation"] == "fail" and "body_note" in m
    still_m = qa.conversation_metrics([still] * 20, still, rect=rect)
    assert still_m["verdicts"]["body_articulation"] == "fail" and still_m["global_motion_pct"] < 0.2


def test_a_head_moving_on_still_shoulders_is_measured_but_not_passed_without_joints(portrait, monkeypatch):
    import cv2

    from app.live import qa

    monkeypatch.delenv(qa.POSE_MODEL_ENV, raising=False)
    still, rect = portrait
    x, y, w, h = rect
    H, W = still.shape[:2]
    mask = np.zeros((H, W), np.float32)
    cv2.ellipse(mask, (x + w // 2, y + int(0.45 * h)), (int(0.75 * w), int(0.85 * h)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.06 * w)[..., None]
    frames = []
    for i in range(40):
        moved = cv2.warpAffine(still, np.float32([[1, 0, 0.05 * w * np.sin(i / 5.0)], [0, 1, 0]]), (W, H),
                               borderMode=cv2.BORDER_REPLICATE)
        frames.append((mask * moved + (1 - mask) * still).astype(np.uint8))
    kp = qa.pose_keypoints(frames)
    assert kp["joints"] is None and "pose model" in kp["reason"]      # no model here: said, not skipped over
    m = qa.conversation_metrics(frames, still, rect=rect, keypoints=kp)
    assert m["head_vs_torso_pct"] > 4.0 and m["global_motion_pct"] < 1.0
    assert m["verdicts"]["body_articulation"] is None                 # motion, yes; an articulated body, unproven
    assert m["limb_travel_pct"] is None and "body_articulation" in m["unavailable"]
    assert m["identity"] is None and m["human_rating"] is None
    assert {"identity", "human_rating", "keypoints", "seam_jump_ratio"} <= set(m["unavailable"])
    assert not any(v == "pass" for v in m["verdicts"].values())


def test_joints_decide_articulation_when_a_pose_model_saw_them(portrait):
    from app.live import qa

    still, rect = portrait
    joint = lambda travel, seen=1.0: {"visible": seen >= 0.5, "seen_ratio": seen, "travel_pct": travel}  # noqa: E731
    stiff = {"joints": {"l_shoulder": joint(1.0), "l_elbow": joint(2.0), "l_wrist": joint(3.0)}}
    alive = {"joints": {"l_shoulder": joint(1.0), "l_elbow": joint(9.0), "l_wrist": joint(30.0)}}
    hidden = {"joints": {"l_shoulder": joint(1.0), "l_elbow": joint(None, 0.0), "l_wrist": joint(40.0, 0.2)}}
    run = lambda kp: qa.conversation_metrics([still] * 12, still, rect=rect, keypoints=kp)  # noqa: E731
    assert run(stiff)["verdicts"]["body_articulation"] == "fail" and run(stiff)["limb_travel_pct"] == 3.0
    assert run(alive)["verdicts"]["body_articulation"] == "pass"
    assert run(hidden)["limb_travel_pct"] is None                     # a wrist seen in a fifth of the frames is not visible


def test_lab_reads_who_speaks_from_a_trace_folder_or_says_it_cannot_tell(lab, tmp_path, monkeypatch):
    from app.live import trace as tracing

    class Session:
        trace = [{"kind": "present", "t": 0.04 * i, "out_frame": i, "voiced": 5 <= i < 15,
                  "frame": i - 5 if 5 <= i < 15 else None} for i in range(20)]
        trace_dropped, metrics = 0, []

    tracing.export(tmp_path, Session(), mic=voice(0.8), voice=np.zeros(24000 * 8 // 10, np.float32), out_rate=24000,
                   run={"engine": "fake", "fixture": "natural15"})
    monkeypatch.setattr(lab, "read_audio", lambda path, rate=16000: np.ones(4, np.float32) * (1 if "user" in str(path) else 2))
    src = lab.video_sources(tmp_path / "clip.mp4", {"trace": str(tmp_path)})
    assert src["speech_from"] == "avatar_audio" and src["seams"] == [5]
    assert src["avatar_audio"][0] == 2 and src["user_audio"][0] == 1 and src["run"]["fixture"] == "natural15"
    mixed = lab.video_sources(tmp_path / "clip.mp4", {})
    assert "cannot tell" in mixed["speech_from"] and "user_audio" not in mixed
    monkeypatch.setattr(lab, "read_audio", lambda path, rate=16000: None)
    assert lab.video_sources(tmp_path / "clip.mp4", {}) == {}         # a silent file: the mouth guess, labelled as one


def test_legacy_mouth_gate_keeps_quiet_words_and_sentence_tails():
    import app.lipsync as lipsync
    from app.live.wav2lip_stream import Wav2LipStream

    eng = object.__new__(Wav2LipStream)                   # the gate alone: no lip model, no weights
    eng._np, eng._L, eng._peak = np, lipsync, 0.0
    rate, per = 16000, 640
    tone = lambda frames, amp: (amp * np.sin(2 * np.pi * 200 * np.arange(frames * per) / rate)).astype(np.float32)  # noqa: E731
    wav = np.concatenate([
        np.zeros(5 * per, np.float32),                    # 0–5    lead-in silence
        tone(12, 0.4),                                    # 5–17   a loud word
        np.zeros(2 * per, np.float32),                    # 17–19  the gap before a quiet word: not a pause
        tone(10, 0.08),                                   # 19–29  a quiet word, a fifth as loud
        np.zeros(15 * per, np.float32),                   # 29–44  a real pause
        tone(8, 0.1),                                     # 44–52  a soft sentence tail, right up to the end
    ])
    rms, gate = eng._gates(wav, 52)
    assert len(rms) == len(gate) == 52
    assert min(gate[5:29]) == 1.0                         # loud word, gap and quiet word: one stretch of speech
    assert gate[0] == 0.0 and max(gate[34:39]) == 0.0     # silence is silence
    assert 0.0 < gate[30] < 1.0 and 0.0 < gate[42] < 1.0  # …eased into and out of, not switched
    assert min(gate[44:52]) == 1.0                        # the tail keeps its mouth to the last frame
