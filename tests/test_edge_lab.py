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
