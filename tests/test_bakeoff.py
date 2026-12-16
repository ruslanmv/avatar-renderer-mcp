"""
tests/test_bakeoff.py — bake-off tooling (colab/bakeoff_run.py, scripts/bakeoff.py).

Pure-logic tests: no GPU, no model weights, no network.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner():
    return _load("bakeoff_run", "colab/bakeoff_run.py")


@pytest.fixture(scope="module")
def driver():
    return _load("bakeoff_driver", "scripts/bakeoff.py")


def test_windows_cover_audio_in_4k_plus_1_frames(runner):
    # 60 s at 25 fps → 18 full windows of 81 frames + a 41-frame tail.
    plan = runner.plan_windows(1500, 81)
    assert all((n - 1) % 4 == 0 for _, n in plan)            # VAE temporal grid
    assert [s for s, _ in plan] == [sum(n for _, n in plan[:i]) for i in range(len(plan))]
    assert plan[0] == (0, 81) and len(plan) == 19
    assert 1500 - sum(n for _, n in plan) < 4                 # at most 3 frames dropped


def test_short_audio_is_one_window_and_tiny_tail_is_dropped(runner):
    assert runner.plan_windows(61, 81) == [(0, 61)]
    assert runner.plan_windows(83, 81) == [(0, 81)]           # 2-frame tail: not worth a window
    assert runner.plan_windows(3, 81) == []


def test_echomimic_reports_what_is_missing(runner):
    missing = runner.echomimic3_ready()
    # Not installed in the test env → every prerequisite is named, none assumed.
    assert any("infer_flash.py" in m for m in missing)
    assert any("flash transformer" in m for m in missing)


def test_default_set_has_a_60s_clip_and_three_portraits(driver):
    assert len(driver.PORTRAITS) == 3
    assert all((ROOT / "notebook_assets" / "avatars" / p).exists() for p in driver.PORTRAITS)
    words = len(driver.CLIPS["long60"]["text"].split())
    assert 130 <= words <= 190                                # ≈ 60 s of speech
    assert driver.CLIPS["long60"]["portraits"] == "first"


def test_report_lists_failures_and_metrics(driver, tmp_path):
    rows = [
        {"portrait": "professional", "clip": "short", "candidate": "echomimic3_flash", "status": "ok",
         "detail": None, "video": "a.mp4",
         "result": {"seconds": 240.0, "realtime_factor": 74.1, "vram_peak_mib": 15800,
                    "metrics": {"width": 768, "height": 768, "fps": 25.0, "face_visible_ratio": 1.0,
                                "upper_face_motion": 1.92, "mouth_motion": 2.4, "lip_audio_corr": 0.61,
                                "lip_audio_lag_frames": 1, "sharpness": 410.0, "identity_drift": 2.1,
                                "seam_jump_ratio": None}}},
        {"portrait": "professional", "clip": "short", "candidate": "engine:musetalk", "status": "failed",
         "detail": "[strict] lip-sync engine 'musetalk' produced no output", "video": None, "result": None},
    ]

    class Args:
        out_dir = str(tmp_path)

    driver.write_report(tmp_path, rows, {"gpu": "T4", "vram_gb": 15.0, "torch": "2.x"}, Args())
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "`echomimic3_flash`" in md and "0.61 (1)" in md and "15800" in md
    assert "**failed**" in md and "produced no output" in md
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["results"][0]["status"] == "ok"


def test_metrics_separate_frozen_from_moving(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    if not hasattr(cv2, "CascadeClassifier"):
        pytest.skip("OpenCV build without Haar cascades")
    metrics = _load("bakeoff_metrics", "colab/bakeoff_metrics.py")
    img = cv2.imread(str(ROOT / "tests" / "assets" / "alice.png"))

    def video(name, frames):
        path = str(tmp_path / name)
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (img.shape[1], img.shape[0]))
        for f in frames:
            vw.write(f)
        vw.release()
        return path

    def shifted(i):  # sways, and jumps at frame 25 (a window seam)
        M = np.float32([[1, 0, 3 * np.sin(i / 6) + (8 if i >= 25 else 0)], [0, 1, 0]])
        return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)

    frozen = metrics.video_metrics(video("frozen.mp4", [img] * 50))
    moving = metrics.video_metrics(video("moving.mp4", [shifted(i) for i in range(50)]), seam_frames=[25])
    # (mp4v adds a little codec noise, so "frozen" is small rather than exactly 0)
    assert frozen["face_found"] and frozen["upper_face_motion"] < 0.3
    assert moving["upper_face_motion"] > 1.0 > 3 * frozen["upper_face_motion"]
    assert moving["seam_jump_ratio"] > 2 and frozen["seam_jump_ratio"] is None
