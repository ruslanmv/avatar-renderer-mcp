"""Exercise the CLI boundary without credentials, compute units or model weights."""
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import colab_on_demand as runner


@pytest.fixture
def client(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(runner, "cli", lambda: ["colab"])
    monkeypatch.setattr(runner, "revision", lambda: "a" * 40)
    monkeypatch.chdir(tmp_path)
    for name in ("face.png", "audio.wav"):
        Path(name).write_bytes(b"fixture")

    def invoke(action, failure=None):
        def fake(cmd, **kw):
            commands.append(cmd)
            op = cmd[1]
            out = ""
            if op == "exec":
                compile(kw["input"], "<remote>", "exec")
                if "torch.ones" in kw["input"] and failure != "cuda":
                    out = "AVATAR_CUDA_OK"
                elif failure == "worker":
                    return subprocess.CompletedProcess(cmd, 1, "", "private-token")
            if op == "download":
                Path(cmd[-1]).write_bytes(b"bad" if failure == "invalid" else b"0000ftyp")
            return subprocess.CompletedProcess(cmd, int(op == failure), out, "private-token")

        monkeypatch.setattr(subprocess, "run", fake)
        argv = ["runner", action]
        if action == "render":
            argv += ["--image", "face.png", "--audio", "audio.wav",
                     "--out", "demo.mp4", "--engine", "musetalk"]
        monkeypatch.setattr(sys, "argv", argv)
        runner.main()

    return commands, invoke


def test_status_never_allocates(client):
    commands, invoke = client
    invoke("status")
    assert commands == [["colab", "usage"]]


def test_smoke_releases_its_own_gpu(client):
    commands, invoke = client
    invoke("smoke")
    assert [c[1] for c in commands] == ["usage", "new", "exec", "stop"]
    assert commands[1][4:] == ["--gpu", "T4"]
    assert len({c[3] for c in commands[1:]}) == 1


def test_download_before_cleanup(client):
    commands, invoke = client
    invoke("render")
    assert [c[1] for c in commands] == [
        "usage", "new", "exec", "upload", "upload", "exec", "download", "stop"]
    assert Path("demo.mp4").read_bytes() == b"0000ftyp"
    assert len({c[3] for c in commands[1:]}) == 1
    with pytest.raises(ValueError):
        invoke("render")
    assert len(commands) == 8


@pytest.mark.parametrize("failure", ["usage", "new", "cuda", "upload", "worker", "download", "invalid", "stop"])
def test_errors_are_visible_and_cleanup_is_attempted(client, failure, capsys):
    commands, invoke = client
    with pytest.raises(RuntimeError) as err:
        invoke("render", failure)
    assert commands[-1][1] == ("usage" if failure == "usage" else "stop")
    assert Path("demo.mp4").exists() == (failure == "stop")
    log = capsys.readouterr()
    assert "private-token" not in str(err.value) + log.err + log.out
    if failure == "stop":
        assert "Cleanup unconfirmed" in log.err
