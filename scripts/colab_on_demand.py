"""Short-lived, explicitly requested Colab tests. See docs/COLAB_GPU_TESTING.md."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "google-colab-cli==0.8.1"


def cli():
    if shutil.which("colab"):
        return ["colab"]
    if shutil.which("uvx"):
        return ["uvx", "--from", PACKAGE, "colab"]
    raise RuntimeError(f"Install uv or run pip install {PACKAGE} in a dedicated environment")


def call(prefix, *args, source=None, timeout=180):
    # Never relay CLI error URLs, which may contain a runtime token.
    result = subprocess.run([*prefix, *args], input=source or "", text=True,
                            capture_output=True, timeout=timeout)
    if result.returncode:
        if args[0] == "usage":
            raise RuntimeError("Account check failed. Run connect in a private terminal or use --adc. "
                               "Check network access and Colab permissions.")
        raise RuntimeError(f"Colab {args[0]} failed (exit {result.returncode}). "
                           "Check account quota, session status and local Colab logs.")
    return result.stdout


def revision():
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise RuntimeError("Expected a Git commit SHA")
    return sha


def job(prefix, args):
    render = args.action == "render"
    if render:
        if not args.image.is_file() or not args.audio.is_file():
            raise ValueError("Both input files must exist")
        if args.image.suffix.lower() != ".png" or args.audio.suffix.lower() != ".wav":
            raise ValueError("Provide a PNG and a PCM WAV")
        if args.out.exists() or args.out.suffix.lower() != ".mp4":
            raise ValueError("Choose a new .mp4 output path")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sha = revision()
        print(f"Testing pushed commit {sha}. Local edits are excluded.")
    call(prefix, "usage")
    name = "avatar-" + uuid.uuid4().hex[:12]
    print(f"Requesting T4 session {name}", flush=True)
    session = ["-s", name]
    try:
        call(prefix, "new", *session, "--gpu", "T4", timeout=300)
        check = call(prefix, "exec", *session, "--timeout", "120", source=(
            "import torch\n"
            "assert torch.cuda.is_available()\n"
            "assert torch.ones(8, device='cuda').sum().item() == 8\n"
            "print('AVATAR_CUDA_OK', torch.cuda.get_device_name(0))\n"))
        if "AVATAR_CUDA_OK" not in check:
            raise RuntimeError("No CUDA confirmation from Colab")
        print("CUDA tensor check passed.", flush=True)
        if not render:
            return
        for path, dest in [(args.image, "avatar.png"), (args.audio, "speech.wav")]:
            call(prefix, "upload", *session, str(path.resolve()), dest)
        worker = (ROOT / "colab" / "on_demand.py").read_text(encoding="utf-8")
        source = worker + f"\nrender({sha!r}, {args.engine!r})\n"
        print(f"Setting up and running {args.engine} in strict mode...", flush=True)
        call(prefix, "exec", *session, "--timeout", "1800", source=source, timeout=2100)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            video = Path(tmp) / "result.mp4"
            call(prefix, "download", *session, video.name, str(video))
            with video.open("rb") as f:
                if f.read(8)[4:] != b"ftyp":
                    raise RuntimeError("Downloaded file has no MP4 header")
            os.link(video, args.out)  # never overwrite an existing output
        print(f"Saved {args.out}")
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            call(prefix, "stop", *session)
        except (RuntimeError, subprocess.SubprocessError, OSError):
            print(f"Cleanup unconfirmed. Check Colab sessions and stop {name} if active.", file=sys.stderr)
            if not failed:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adc", action="store_true", help="use preconfigured Google ADC")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("connect", help="interactive sign-in, no VM")
    sub.add_parser("status", help="verify cached access, no VM")
    sub.add_parser("smoke", help="allocate a T4 for a CUDA check, then release")
    render = sub.add_parser("render", help="allocate a T4 for one permitted test, then release")
    render.add_argument("--image", type=Path, required=True, help="PNG")
    render.add_argument("--audio", type=Path, required=True, help="PCM WAV")
    render.add_argument("--out", type=Path, required=True)
    render.add_argument("--engine", choices=["musetalk", "diff2lip", "latentsync"], required=True)
    args = parser.parse_args()
    prefix = cli() + (["--auth", "adc"] if args.adc else [])
    if args.action == "connect":
        if not sys.stdin.isatty():
            raise RuntimeError("Connect requires a private interactive terminal. Never paste a code in chat.")
        subprocess.run([*prefix, "usage"], check=True)
    if args.action in ("connect", "status"):
        call(prefix, "usage")
        print("Authenticated. No VM requested.")
    else:
        job(prefix, args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
