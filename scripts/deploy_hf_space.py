#!/usr/bin/env python3
"""Build, check and upload the Hugging Face Space.

Targets
  zerogpu (default)  the Gradio app in zerogpu/ — free GPU time through ZeroGPU,
                     what https://huggingface.co/spaces/ruslanmv/avatar-renderer runs
                     and what the Vercel studio calls.
  docker             the FastAPI GPU build in hf/ — needs paid, non-ZeroGPU hardware
                     (see hf/README_GPU_DEPLOY.md).

Usage
  python scripts/deploy_hf_space.py --space ruslanmv/avatar-renderer
  python scripts/deploy_hf_space.py --target zerogpu --dry-run --out /tmp/space

Before uploading, the script asks the Hub which hardware the Space requests. ZeroGPU
only runs the Gradio SDK, so a card that does not match the hardware is refused here
instead of leaving the live Space in "configuration error". Uploading goes through
huggingface_hub, which stores the example image, audio and video with Xet/LFS (a
plain git push of binary files is rejected by the Hub). Files that are no longer
part of the tree are removed from the Space.

Needs: pyyaml, and huggingface_hub to upload. The token comes from HF_TOKEN.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Python versions ZeroGPU supports (https://huggingface.co/docs/hub/spaces-zerogpu).
ZEROGPU_PYTHON = ("3.10", "3.12")

# (source relative to the repository, destination in the Space)
TREES = {
    "zerogpu": [
        ("zerogpu/README.md", "README.md"),
        ("zerogpu/space_app.py", "space_app.py"),
        ("zerogpu/requirements.txt", "requirements.txt"),
        ("zerogpu/packages.txt", "packages.txt"),
        # The sample clips and portraits the web page shows: the Space plays them and
        # offers them as examples (one copy in git, under frontend/). zerogpu/assets
        # only holds GPU test fixtures and is not deployed.
        ("frontend/public/showcase", "assets/showcase"),
        ("frontend/public/avatars", "assets/avatars"),
        ("frontend/lib/showcase.json", "assets/showcase.json"),
        ("app", "app"),
        ("LICENSE", "LICENSE"),
    ],
    "docker": [
        ("hf/README.md", "README.md"),
        ("hf/Dockerfile", "Dockerfile"),
        ("hf/start.sh", "start.sh"),
        ("hf/static", "static"),
        ("app", "app"),
        ("pyproject.toml", "pyproject.toml"),
        ("LICENSE", "LICENSE"),
        ("mcp-tool.json", "mcp-tool.json"),
        ("scripts/download_models.sh", "scripts/download_models.sh"),
    ],
}

# Left out of every tree: caches, and binaries the Space does not need.
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".DS_Store")
DROP = {
    "zerogpu": ["app/voices"],
    "docker": ["app/voices", "static/demo.mp4"],
}


def read_card(readme: Path) -> dict:
    """The YAML block at the top of a Space README.md."""
    import yaml

    text = readme.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}
    try:
        _, block, _ = text.split("---", 2)
    except ValueError:
        return {}
    card = yaml.safe_load(block) or {}
    return card if isinstance(card, dict) else {}


def build_tree(target: str, dest: Path) -> Path:
    """Copy what the Space needs for `target` into `dest` (created, must be empty)."""
    if target not in TREES:
        raise ValueError(f"Unknown target {target!r}; choose from {sorted(TREES)}")
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError(f"{dest} is not empty")
    for src_rel, dst_rel in TREES[target]:
        src, dst = ROOT / src_rel, dest / dst_rel
        if not src.exists():
            raise FileNotFoundError(f"{src_rel} is missing")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=IGNORE)
        else:
            shutil.copy2(src, dst)
    for rel in DROP[target]:
        p = dest / rel
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    return dest


def check_card(card: dict, tree: Path, hardware: str | None = None) -> list[str]:
    """Problems that would stop the Space from starting. Empty list = good to go."""
    problems: list[str] = []
    sdk = card.get("sdk")
    zero = bool(hardware and hardware.startswith("zero"))

    if sdk not in ("gradio", "docker", "static", "streamlit"):
        problems.append(f"sdk must be set (gradio or docker), found {sdk!r}")
    if zero and sdk != "gradio":
        problems.append(
            f"the Space runs on ZeroGPU ({hardware}), which is only available on the Gradio SDK, "
            f"but this card says sdk: {sdk}. Deploy the zerogpu target, or pick other hardware first."
        )
    for key in ("title", "emoji", "colorFrom", "colorTo"):
        if not card.get(key):
            problems.append(f"{key} is missing")

    if sdk == "gradio":
        if not card.get("sdk_version"):
            problems.append("sdk_version is missing (the Gradio version the Space installs)")
        app_file = card.get("app_file") or "app.py"
        if not (tree / app_file).is_file():
            problems.append(f"app_file {app_file} is not in the Space")
        py = str(card.get("python_version") or "")
        if zero and py and not any(py == v or py.startswith(v + ".") for v in ZEROGPU_PYTHON):
            problems.append(f"python_version {py} is not supported on ZeroGPU ({', '.join(ZEROGPU_PYTHON)})")
        if not (tree / "requirements.txt").is_file():
            problems.append("requirements.txt is missing")
    if sdk == "docker":
        if not (tree / "Dockerfile").is_file():
            problems.append("Dockerfile is missing")
        if not card.get("app_port"):
            problems.append("app_port is missing")
    return problems


def space_hardware(api, space: str) -> str | None:
    """Hardware the Space requests (e.g. "zero-a10g", "t4-small"), or None if unknown."""
    try:
        runtime = api.get_space_runtime(space)
    except Exception as exc:  # new Space, no access, Hub hiccup: check the card alone
        print(f"Could not read the Space's hardware ({exc}); checking the card only.")
        return None
    return getattr(runtime, "requested_hardware", None) or getattr(runtime, "hardware", None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=sorted(TREES), default="zerogpu")
    ap.add_argument("--space", help="owner/name of the Space (required unless --dry-run)")
    ap.add_argument("--out", type=Path, help="build the tree here instead of a temporary folder")
    ap.add_argument("--message", default=None, help="commit message on the Space")
    ap.add_argument("--dry-run", action="store_true", help="build and check, do not upload")
    args = ap.parse_args(argv)

    if not args.dry_run and not args.space:
        ap.error("--space is required to upload")

    tmp = None
    if args.out:
        tree = build_tree(args.target, args.out)
    else:
        tmp = tempfile.mkdtemp(prefix=f"space-{args.target}-")
        tree = build_tree(args.target, Path(tmp))
    try:
        card = read_card(tree / "README.md")
        api = None
        hardware = None
        if not args.dry_run:
            from huggingface_hub import HfApi

            token = os.environ.get("HF_TOKEN")
            if not token:
                print("HF_TOKEN is not set.", file=sys.stderr)
                return 2
            api = HfApi(token=token)
            hardware = space_hardware(api, args.space)

        problems = check_card(card, tree, hardware)
        print(f"Target: {args.target}   sdk: {card.get('sdk')}   hardware: {hardware or 'not checked'}")
        if problems:
            print("Refusing to deploy:", file=sys.stderr)
            for p in problems:
                print(f"  - {p}", file=sys.stderr)
            return 1
        files = sum(1 for p in tree.rglob("*") if p.is_file())
        print(f"Space tree OK: {files} files in {tree}")
        if args.dry_run:
            return 0

        api.upload_folder(
            folder_path=str(tree),
            repo_id=args.space,
            repo_type="space",
            commit_message=args.message or f"Deploy {args.target} build",
            delete_patterns="*",  # remove files that left the tree (.gitattributes is kept)
        )
        print(f"Uploaded: https://huggingface.co/spaces/{args.space}")
        return 0
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
