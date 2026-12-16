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


def test_flashhead_and_ditto_report_what_is_missing(runner):
    lite, pro, ditto = runner.flashhead_ready("lite"), runner.flashhead_ready("pro"), runner.ditto_ready()
    assert any("generate_video.py" in m for m in lite) and any("Model_Lite" in m for m in lite)
    assert not any("Model_Pro" in m for m in lite)            # Lite does not need the Pro weights
    assert any("Model_Pro" in m for m in pro) and any("Wan2.1_VAE.pth" in m for m in pro)
    assert any("inference.py" in m for m in ditto) and any("v0.4_hubert_cfg_pytorch.pkl" in m for m in ditto)
    assert any("det_10g.onnx" in m for m in ditto)


def _fake_flashhead(runner, tmp_path, monkeypatch):
    repo, models = tmp_path / "SoulX-FlashHead", tmp_path / "flashhead"
    (repo / "flash_head" / "configs").mkdir(parents=True)
    (repo / "generate_video.py").write_text("")
    (repo / "flash_head" / "configs" / "infer_params.yaml").write_text("")
    ckpt, w2v = models / "SoulX-FlashHead-1_3B", models / "wav2vec2-base-960h"
    for folder in (ckpt / "Model_Lite", ckpt / "VAE_LTX", w2v):
        folder.mkdir(parents=True)
        with open(folder / "weights.bin", "wb") as f:
            f.truncate(51 * 2**20)                            # sparse: "a file of 50 MB or more"
    (w2v / "config.json").write_text("{}")
    for name, value in (("FH_REPO", repo), ("FH_MODELS", models), ("FH_CKPT", ckpt), ("FH_WAV2VEC", w2v)):
        monkeypatch.setattr(runner, name, value)
    return repo


class _Args:
    image, seed = str(ROOT / "tests" / "assets" / "alice.png"), 43


def test_flashhead_runs_upstream_cli_from_the_repo_root(runner, tmp_path, monkeypatch):
    repo = _fake_flashhead(runner, tmp_path, monkeypatch)
    assert runner.flashhead_ready("lite") == []
    work = tmp_path / "work"
    work.mkdir()
    calls = []

    def fake_run(argv, **kw):
        argv = [str(a) for a in argv]
        calls.append((argv, kw))
        if "generate_video.py" in argv:
            Path(argv[argv.index("--save_file") + 1]).write_bytes(b"video")
        else:                                                 # the re-mux with the shared audio
            Path(argv[-1]).write_bytes(b"muxed")

    monkeypatch.setattr(runner, "run", fake_run)
    info = runner.run_flashhead("lite", _Args, tmp_path / "a.wav", tmp_path / "out.mp4", work)
    argv, kw = calls[0]
    assert kw["cwd"] == str(repo)                             # upstream reads its config relative to cwd
    assert argv[argv.index("--model_type") + 1] == "lite"
    assert argv[argv.index("--audio_encode_mode") + 1] == "stream"
    assert argv[argv.index("--save_file") + 1].endswith(".mp4")
    assert "--use_face_crop" not in argv                      # type=bool upstream: any value means True
    assert (tmp_path / "out.mp4").read_bytes() == b"muxed"
    assert "non-commercial" in info["license"]


def test_flashhead_exit_0_without_a_video_is_a_failure(runner, tmp_path, monkeypatch):
    _fake_flashhead(runner, tmp_path, monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(runner, "run", lambda argv, **kw: None)   # "succeeds", writes nothing
    with pytest.raises(RuntimeError, match="wrote no video"):
        runner.run_flashhead("lite", _Args, tmp_path / "a.wav", tmp_path / "out.mp4", work)


def test_unready_candidates_say_which_setup_to_run(runner, tmp_path):
    with pytest.raises(RuntimeError, match=r'"engines":\["flashhead_pro"\]'):
        runner.run_flashhead("pro", _Args, tmp_path / "a.wav", tmp_path / "o.mp4", tmp_path)
    with pytest.raises(RuntimeError, match=r'"engines":\["ditto"\]'):
        runner.run_ditto(_Args, tmp_path / "a.wav", tmp_path / "o.mp4", tmp_path)


def test_candidates_are_consistent_across_runner_server_driver_and_setup(runner, driver):
    import re

    server_src = (ROOT / "colab" / "colab_gpu_server.py").read_text(encoding="utf-8")
    setup_src = (ROOT / "scripts" / "colab_gpu_setup.sh").read_text(encoding="utf-8")
    allowed = set(re.findall(r'"([a-z0-9_]+)"', re.search(r"_BAKEOFF_MODELS = \{(.*?)\}", server_src).group(1)))
    setup_ok = set(re.findall(r'"([a-z0-9_]+)"', re.search(r"_SETUP_ALLOWED = \{(.*?)\}", server_src, re.S).group(1)))
    assert allowed == set(runner.MODEL_CANDIDATES)
    assert {"flashhead_lite", "ditto"} <= set(driver.DEFAULT_CANDIDATES)
    assert "flashhead_pro" not in driver.DEFAULT_CANDIDATES    # opt-in: 6.5 GB more
    for cand in runner.MODEL_CANDIDATES:
        assert cand in driver.LICENSE_NOTES
        assert driver.SETUP_FOR[cand] in setup_ok              # the server will accept the setup call
        assert driver.SETUP_FOR[cand] in setup_src             # …and the script knows what to do


def test_new_candidates_are_not_cleared_for_commercial_use():
    from app.compliance import assert_engine_allowed, is_commercial_safe

    assert not is_commercial_safe("flashhead_lite") and not is_commercial_safe("ditto")
    assert not is_commercial_safe("flashhead_pro")            # Apache, but "verify" until someone has
    with pytest.raises(RuntimeError, match="not approved for commercial use"):
        assert_engine_allowed("flashhead_lite", commercial=True)
    assert_engine_allowed("flashhead_lite", commercial=False)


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
    assert "## Licences" in md and "`echomimic3_flash` — Apache-2.0" in md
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


def test_report_shows_conversation_checks_and_what_was_not_measured(driver, tmp_path):
    talk = {"verdicts": {"lips": "pass", "listening": None, "body_articulation": "fail"},
            "mouth_activity_speech": 5.1, "lip_audio_corr": 0.62, "lip_audio_lag_ms": -80.0,
            "head_vs_torso_pct": 0.4, "torso_nonrigid_pct": 0.1, "global_motion_pct": 0.3, "limb_travel_pct": None,
            "seam_jump_ratio": None, "sharpness_last_vs_first": 0.97,
            "unavailable": {"identity": "needs a face-embedding model; none is installed",
                            "limb_travel_pct": "no pose model was run"}}
    rows = [
        {"portrait": "professional", "clip": "short", "candidate": "flashhead_pro", "status": "ok", "detail": None,
         "video": "a.mp4", "result": {"seconds": 12.0, "metrics": {}, "conversation": talk}},
        {"portrait": "professional", "clip": "short", "candidate": "ditto", "status": "ok", "detail": None,
         "video": "b.mp4", "result": {"seconds": 9.0, "metrics": {},
                                      "conversation_error": "RuntimeError: no face found in the still"}},
    ]

    class Args:
        out_dir = str(tmp_path)

    driver.write_report(tmp_path, rows, {"gpu": "T4", "vram_gb": 15.0, "torch": "2.x"}, Args())
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    line = next(ln for ln in md.splitlines() if ln.startswith("| professional | `flashhead_pro` | pass"))
    assert "| **fail** |" in line and "| n/a |" in line and "| 0.62 | -80.0 |" in line   # a missing value is not a pass
    assert "identity (needs a face-embedding model" in md and "limb_travel_pct (no pose model was run)" in md
    assert "`ditto` · professional: not measured — RuntimeError: no face found" in md


def test_conversation_checks_run_on_a_video_file(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    if not hasattr(cv2, "CascadeClassifier"):
        pytest.skip("OpenCV build without Haar cascades")
    from app.live import qa

    img = cv2.imread(str(ROOT / "notebook_assets" / "avatars" / "professional.png"))
    if qa.face_rect(img) is None:
        pytest.skip("no face found in the test portrait")
    path = str(tmp_path / "frozen.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (img.shape[1], img.shape[0]))
    for _ in range(40):
        vw.write(img)
    vw.release()
    m = qa.measure_file(path)                                # no audio given: nothing is claimed about the lips
    assert m["frames"] == 40 and m["speech_mask_source"] == "mouth_proxy" and m["verdicts"]["lips"] is None
    assert m["verdicts"]["body_articulation"] == "fail" and m["still"] == "first frame of the video"
    assert m["identity"] is None and "identity" in m["unavailable"]
    with pytest.raises(RuntimeError):
        qa.measure_file(str(tmp_path / "missing.mp4"))
