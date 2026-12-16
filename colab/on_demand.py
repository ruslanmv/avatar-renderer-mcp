"""Executed in a fresh Colab kernel by scripts/colab_on_demand.py."""
from pathlib import Path
import subprocess
import sys


def render(sha, engine):
    # Jupyter Contents paths are relative to the notebook server's root.
    files = next((p for p in (Path.cwd(), Path("/content"), Path("/"))
                  if (p / "avatar.png").is_file() and (p / "speech.wav").is_file()), None)
    if files is None:
        raise FileNotFoundError("Missing uploaded portrait or audio")
    repo = Path("/content/avatar-renderer-mcp")
    repo.mkdir()

    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=repo)

    run("git", "init", "-q")
    run("git", "fetch", "--depth=1", "https://github.com/ruslanmv/avatar-renderer-mcp.git", sha)
    run("git", "checkout", "--detach", sha)
    run(sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "librosa>=0.10",
        "soundfile", "opencv-python-headless<5", "imageio", "imageio-ffmpeg")
    run("bash", "scripts/colab_gpu_setup.sh", "1", engine)
    output = files / "result.mp4"
    run(sys.executable, "colab/render_one.py", "--image", files / "avatar.png",
        "--audio", files / "speech.wav", "--out", output,
        "--engine", engine, "--quality", "high_quality")
    run("ffmpeg", "-v", "error", "-xerror", "-i", output, "-map", "0:v:0",
        "-map", "0:a:0", "-f", "null", "-")
