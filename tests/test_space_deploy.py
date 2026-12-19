"""
tests/test_space_deploy.py — the Hugging Face Space build (scripts/deploy_hf_space.py)
and the ZeroGPU app's GPU budget (zerogpu/space_app.py).

The live Space once went to "configuration error: ZeroGPU is only available on
Gradio SDK" because a Docker card was pushed onto ZeroGPU hardware. These tests
keep the card valid and the deploy guard honest. No network, no GPU.
"""
import ast
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def deploy():
    spec = importlib.util.spec_from_file_location("deploy_hf_space", ROOT / "scripts" / "deploy_hf_space.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["deploy_hf_space"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def zerogpu_tree(deploy, tmp_path_factory):
    return deploy.build_tree("zerogpu", tmp_path_factory.mktemp("space") / "tree")


def test_zerogpu_card_runs_on_zerogpu_hardware(deploy, zerogpu_tree):
    card = deploy.read_card(zerogpu_tree / "README.md")
    assert card["sdk"] == "gradio"
    assert str(card["sdk_version"]).count(".") == 2
    assert str(card["python_version"]) in deploy.ZEROGPU_PYTHON
    assert card["app_file"] == "space_app.py"
    assert deploy.check_card(card, zerogpu_tree, hardware="zero-a10g") == []


def test_zerogpu_tree_has_the_app_and_no_voice_binaries(zerogpu_tree):
    for rel in ("README.md", "space_app.py", "requirements.txt", "packages.txt",
                "app/__init__.py", "app/render.py", "app/engines.py", "assets/showcase.json"):
        assert (zerogpu_tree / rel).is_file(), rel
    assert not (zerogpu_tree / "app" / "voices").exists()
    assert not list(zerogpu_tree.rglob("__pycache__"))
    # space_app.py, not app.py: an app.py next to the app/ package would be confusing to import.
    assert not (zerogpu_tree / "app.py").exists()


def test_zerogpu_tree_has_every_sample_clip_the_manifest_names(zerogpu_tree):
    """The Space plays the web page's sample clips: each one named in showcase.json must
    arrive with its poster and portrait, the way space_app.load_showcase reads them."""
    import json

    clips = json.loads((zerogpu_tree / "assets" / "showcase.json").read_text(encoding="utf-8"))
    assert clips, "showcase.json lists no clips"
    for clip in clips:
        for key in ("video", "poster"):
            name = Path(clip[key]).name
            assert (zerogpu_tree / "assets" / "showcase" / name).is_file(), name
        assert (zerogpu_tree / "assets" / "avatars" / f"{clip['avatar']}.jpg").is_file(), clip["avatar"]
        assert clip["script"] and clip["voice"]
    # The old 5.8 s demo and the GPU test fixtures are not part of the Space.
    assert not (zerogpu_tree / "assets" / "demo.mp4").exists()
    assert not (zerogpu_tree / "assets" / "alice.png").exists()


def test_space_offers_the_voices_of_its_sample_clips():
    """Gradio refuses a dropdown value that is not a choice, so "Use this photo and script"
    needs every sample's voice in VOICE_CHOICES."""
    import ast
    import json

    tree = ast.parse((ROOT / "zerogpu" / "space_app.py").read_text(encoding="utf-8"))
    voices = next(
        ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "VOICE_CHOICES"
    )
    offered = {vid for _, vid in voices}
    clips = json.loads((ROOT / "frontend" / "lib" / "showcase.json").read_text(encoding="utf-8"))
    assert {c["voice"] for c in clips} <= offered


def test_docker_card_is_refused_on_zerogpu(deploy, tmp_path):
    tree = deploy.build_tree("docker", tmp_path / "tree")
    card = deploy.read_card(tree / "README.md")
    assert card["sdk"] == "docker"
    problems = deploy.check_card(card, tree, hardware="zero-a10g")
    assert any("only available on the Gradio SDK" in p for p in problems)
    # …and accepted on ordinary GPU hardware.
    assert deploy.check_card(card, tree, hardware="t4-small") == []
    assert not (tree / "static" / "demo.mp4").exists()


def test_card_problems_are_reported(deploy, zerogpu_tree):
    card = deploy.read_card(zerogpu_tree / "README.md")
    bad = dict(card, app_file="missing.py", python_version="3.11")
    bad.pop("sdk_version")
    problems = " | ".join(deploy.check_card(bad, zerogpu_tree, hardware="zero-a10g"))
    assert "app_file missing.py" in problems
    assert "sdk_version is missing" in problems
    assert "python_version 3.11 is not supported" in problems


def test_build_tree_refuses_a_non_empty_folder(deploy, tmp_path):
    (tmp_path / "leftover.txt").write_text("x")
    with pytest.raises(ValueError):
        deploy.build_tree("zerogpu", tmp_path)


def test_dry_run_builds_and_checks(deploy, tmp_path, capsys):
    assert deploy.main(["--target", "zerogpu", "--dry-run", "--out", str(tmp_path / "t")]) == 0
    assert "Space tree OK" in capsys.readouterr().out


def _space_app_functions(*names):
    """Load selected top-level functions and constants from space_app.py without importing
    gradio, torch or the app package (they are not installed in every test environment)."""
    src = (ROOT / "zerogpu" / "space_app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id.startswith(("GPU_", "MAX_")) for t in node.targets
        ):
            keep.append(node)
    module = ast.Module(body=keep, type_ignores=[])
    ns = {"os": __import__("os")}
    exec(compile(module, "space_app.py", "exec"), ns)
    return ns


def test_gpu_request_follows_the_clip_length():
    ns = _space_app_functions("gpu_seconds")
    gpu_seconds = ns["gpu_seconds"]
    assert gpu_seconds(None) == ns["GPU_DURATION"]       # unknown length → the upper bound
    assert gpu_seconds(3) == ns["GPU_MIN_SECONDS"]        # short clip → the floor
    assert gpu_seconds(10) < gpu_seconds(20) <= ns["GPU_DURATION"]
    assert gpu_seconds(ns["MAX_AUDIO_SECONDS"]) <= ns["GPU_DURATION"]
    assert gpu_seconds(600) == ns["GPU_DURATION"]


def test_measure_audio_seconds_reads_a_wav(tmp_path):
    sf = pytest.importorskip("soundfile")
    np = pytest.importorskip("numpy")
    path = tmp_path / "tone.wav"
    sf.write(str(path), np.zeros(16000 * 2, dtype="float32"), 16000)
    ns = _space_app_functions("measure_audio_seconds")
    assert ns["measure_audio_seconds"](str(path)) == pytest.approx(2.0, abs=0.05)
    assert ns["measure_audio_seconds"](str(tmp_path / "missing.wav")) is None
