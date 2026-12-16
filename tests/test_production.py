"""
tests/test_production.py — production-contract tests.

Covers the strict quality-tier behaviour (no degraded fallback for premium),
the modes config, and graceful degradation of the quality/portrait helpers.
These run without a GPU or model weights.
"""

import pytest


# --------------------------------------------------------------------------- #
# Quality-tier config
# --------------------------------------------------------------------------- #
def test_modes_config():
    from app.modes import get_render_config, is_strict, STRICT_QUALITY_MODES

    assert is_strict("premium") and is_strict("high_quality") and is_strict("cinematic")
    assert not is_strict("standard") and not is_strict("preview")
    assert STRICT_QUALITY_MODES == {"high_quality", "premium", "cinematic"}

    # Strict tiers forbid fallback; soft tiers allow it.
    assert get_render_config("premium").allow_fallback is False
    assert get_render_config("high_quality").allow_fallback is False
    assert get_render_config("preview").allow_fallback is True
    assert get_render_config("standard").allow_fallback is True

    # Unknown / auto resolve sensibly.
    assert get_render_config("nonsense").name == "standard"
    assert get_render_config("auto").name == "standard"

    # Premium requires a face and forbids fallback (artifact score is recorded
    # but not used as a hard gate — see modes.py note).
    prem = get_render_config("premium")
    assert prem.require_face is True and prem.allow_fallback is False
    assert "mouth_artifact_cleanup" in prem.required_enhancements


# --------------------------------------------------------------------------- #
# Strict no-fallback contract
# --------------------------------------------------------------------------- #
def _boom(*a, **k):
    raise RuntimeError("simulated render failure")


def test_premium_refuses_fallback(monkeypatch, tmp_path):
    from app import render as R

    monkeypatch.setattr(R, "render_method", _boom)
    with pytest.raises(RuntimeError):
        R.render(
            face_image="x.png", audio="y.wav",
            out_path=str(tmp_path / "o.mp4"), quality_mode="premium",
        )


def test_high_quality_refuses_fallback(monkeypatch, tmp_path):
    from app import render as R

    monkeypatch.setattr(R, "render_method", _boom)
    with pytest.raises(RuntimeError):
        R.render(
            face_image="x.png", audio="y.wav",
            out_path=str(tmp_path / "o.mp4"), quality_mode="high_quality",
        )


def test_preview_allows_fallback(monkeypatch, tmp_path):
    from app import render as R
    import app.simple_render as S

    out = str(tmp_path / "o.mp4")
    monkeypatch.setattr(R, "render_method", _boom)

    def _fake_simple(*, face_image, audio, out_path, **k):
        with open(out_path, "wb") as f:
            f.write(b"\x00" * 16)
        return out_path

    monkeypatch.setattr(S, "simple_render", _fake_simple)
    # Avoid the (heavy/ffmpeg) quality step in this unit test.
    import app.quality as Q
    monkeypatch.setattr(Q, "compute_quality_report", lambda *a, **k: {"passed": True})

    res = R.render(face_image="x.png", audio="y.wav", out_path=out, quality_mode="preview")
    assert res == out


# --------------------------------------------------------------------------- #
# Quality + portrait helpers degrade gracefully (no GPU / maybe no cv2)
# --------------------------------------------------------------------------- #
def test_inspect_portrait_returns_shape():
    from app.quality import inspect_portrait

    r = inspect_portrait("/does/not/exist.png")
    assert set(["ok", "warnings", "message", "faces"]).issubset(r.keys())


def test_quality_report_shape():
    from app.quality import compute_quality_report

    rep = compute_quality_report("/does/not/exist.mp4", config=None, provenance={"x": 1})
    assert "passed" in rep and "metrics" in rep and rep["provenance"] == {"x": 1}


def test_mouth_cleanup_registered():
    from app.enhancements import registry

    enh = registry.get("mouth_artifact_cleanup")
    assert enh is not None and enh.stage == "post_process" and enh.priority == 5


# --------------------------------------------------------------------------- #
# Tier settings are applied to the encode (not just declared)
# --------------------------------------------------------------------------- #
def test_video_encode_args_apply_tier():
    from app.modes import get_render_config, video_encode_args

    args = video_encode_args(get_render_config("premium"))
    assert args[args.index("-crf") + 1] == "16"
    assert args[args.index("-r") + 1] == "30"
    assert "1080" in args[args.index("-vf") + 1]

    std = video_encode_args(get_render_config("standard"))
    assert std[std.index("-crf") + 1] == "20" and std[std.index("-r") + 1] == "25"
    assert "768" in std[std.index("-vf") + 1]


def test_simple_engine_receives_tier_settings(monkeypatch, tmp_path):
    from app import render as R
    import app.simple_render as S
    from app.modes import get_render_config

    seen = {}

    def _fake_simple(*, face_image, audio, out_path, **k):
        seen.update(k)
        return out_path

    monkeypatch.setattr(S, "simple_render", _fake_simple)
    R.render_method("simple", face_image="x.png", audio="y.wav",
                    out_path=str(tmp_path / "o.mp4"), config=get_render_config("preview"))
    assert seen == {"size": 720, "fps": 25, "crf": 23}


# --------------------------------------------------------------------------- #
# The quality gate can actually fail
# --------------------------------------------------------------------------- #
class _Frame:
    shape = (512, 512, 3)


def _patch_metrics(monkeypatch, face_ratio, artifact=0.0):
    import app.quality as Q

    monkeypatch.setattr(Q, "_extract", lambda *a, **k: [_Frame()] * 10)
    monkeypatch.setattr(Q, "face_visible_ratio", lambda frames: face_ratio)
    monkeypatch.setattr(Q, "mouth_artifact_score", lambda frames, **k: artifact)
    return Q


def test_gate_fails_when_face_missing_even_without_artifact_threshold(monkeypatch):
    from app.modes import get_render_config

    Q = _patch_metrics(monkeypatch, face_ratio=0.0)
    prem = get_render_config("premium")
    assert prem.max_artifact_score is None  # the face check must not depend on it
    rep = Q.compute_quality_report("out.mp4", config=prem)
    assert rep["evaluated"] is True and rep["passed"] is False
    assert any("face_visible_ratio" in f for f in rep["failures"])


def test_gate_passes_when_face_present(monkeypatch):
    from app.modes import get_render_config

    Q = _patch_metrics(monkeypatch, face_ratio=0.9)
    rep = Q.compute_quality_report("out.mp4", config=get_render_config("premium"))
    assert rep["passed"] is True and rep["failures"] == []
    assert rep["metrics"]["width"] == 512 and rep["metrics"]["height"] == 512


def test_gate_does_not_block_soft_tiers(monkeypatch):
    from app.modes import get_render_config

    Q = _patch_metrics(monkeypatch, face_ratio=0.0)
    rep = Q.compute_quality_report("out.mp4", config=get_render_config("standard"))
    assert rep["passed"] is True


def test_unevaluated_gate_fails_strict_tier_only():
    from app.modes import get_render_config
    from app.quality import compute_quality_report

    strict = compute_quality_report("/does/not/exist.mp4", config=get_render_config("premium"))
    assert strict["evaluated"] is False and strict["passed"] is False
    assert any("could not be computed" in f for f in strict["failures"])

    soft = compute_quality_report("/does/not/exist.mp4", config=get_render_config("standard"))
    assert soft["evaluated"] is False and soft["passed"] is True


# --------------------------------------------------------------------------- #
# orchestrate(): contract reaches the engine; downgrades reach the report
# --------------------------------------------------------------------------- #
def _orchestrate_with_fake_engine(monkeypatch, tmp_path, quality_mode, fake_run, report):
    from app import render as R
    from app.engines import registry
    import app.quality as Q

    out = str(tmp_path / "o.mp4")
    monkeypatch.setattr(R, "select_engine", lambda *a, **k: "simple")
    monkeypatch.setattr(registry.get("simple"), "_run", fake_run)
    captured = {}

    def _fake_report(video, *, config=None, provenance=None):
        captured["provenance"] = provenance
        return dict(report, provenance=provenance)

    monkeypatch.setattr(Q, "compute_quality_report", _fake_report)
    monkeypatch.setattr(Q, "write_quality_report", lambda *a, **k: "")
    return R, out, captured


def test_orchestrate_passes_strict_and_config_to_engine(monkeypatch, tmp_path):
    seen = {}

    def _run(*, face_image, audio, out_path, **opts):
        seen.update(opts)
        return out_path

    R, out, _ = _orchestrate_with_fake_engine(
        monkeypatch, tmp_path, "high_quality", _run, {"passed": True})
    assert R.orchestrate(face_image="x.png", audio="y.wav", out_path=out,
                         quality_mode="high_quality") == out
    assert seen["strict"] is True
    assert seen["config"].name == "high_quality" and seen["config"].crf == 18
    assert isinstance(seen["report"], dict)


def test_orchestrate_records_renderer_downgrade_in_provenance(monkeypatch, tmp_path):
    def _run(*, face_image, audio, out_path, report=None, **opts):
        report.update({"lip_sync": "wav2lip", "degraded": ["Diff2Lip not used; Wav2Lip used instead"]})
        return out_path

    R, out, captured = _orchestrate_with_fake_engine(
        monkeypatch, tmp_path, "standard", _run, {"passed": True})
    R.orchestrate(face_image="x.png", audio="y.wav", out_path=out, quality_mode="standard")
    prov = captured["provenance"]
    assert prov["fallback_used"] is True
    assert prov["degraded"] == ["Diff2Lip not used; Wav2Lip used instead"]
    assert prov["ran"]["lip_sync"] == "wav2lip"


def test_orchestrate_strict_raises_on_failed_gate(monkeypatch, tmp_path):
    R, out, _ = _orchestrate_with_fake_engine(
        monkeypatch, tmp_path, "premium",
        lambda *, face_image, audio, out_path, **o: out_path,
        {"passed": False, "failures": ["face_visible_ratio 0.0 < 0.4"]})
    with pytest.raises(RuntimeError, match="quality gate failed"):
        R.orchestrate(face_image="x.png", audio="y.wav", out_path=out, quality_mode="premium")


def test_strict_raises_when_gate_cannot_run_soft_does_not(monkeypatch, tmp_path):
    from app import render as R
    import app.quality as Q
    from app.modes import get_render_config

    def _explode(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(Q, "compute_quality_report", _explode)
    with pytest.raises(RuntimeError, match="could not run"):
        R._quality_gate("o.mp4", config=get_render_config("premium"), provenance={},
                        quality_mode="premium", strict=True)
    R._quality_gate("o.mp4", config=get_render_config("standard"), provenance={},
                    quality_mode="standard", strict=False)  # no raise
