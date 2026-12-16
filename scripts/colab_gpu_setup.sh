#!/usr/bin/env bash
# =============================================================================
# colab_gpu_setup.sh — install engine repos + weights for the Colab GPU runner.
#
# Called by colab/colab_gpu_server.py (POST /setup). Reuses the repo's existing
# installers so there is a single source of truth.
#
# Usage:  bash scripts/colab_gpu_setup.sh <core_weights:0|1> [engine ...]
#   engines: musetalk diff2lip latentsync liveportrait emotion eye_gaze ...
# =============================================================================
set -uo pipefail

CORE_WEIGHTS="${1:-1}"; shift || true
ENGINES=("$@")

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MODEL_ROOT="${MODEL_ROOT:-$REPO_DIR/models}"
export EXT_DEPS_DIR="${EXT_DEPS_DIR:-$REPO_DIR/external_deps}"
mkdir -p "$MODEL_ROOT" "$EXT_DEPS_DIR"
cd "$REPO_DIR"

echo "== Colab GPU setup =="
echo "   MODEL_ROOT=$MODEL_ROOT"
echo "   EXT_DEPS_DIR=$EXT_DEPS_DIR"
echo "   core_weights=$CORE_WEIGHTS  engines=${ENGINES[*]:-<none>}"

clone() {  # name url dir
    if [ -d "$3/.git" ]; then echo "   [OK] $1"; else
        echo "   [DL] $1"; git clone --depth 1 "$2" "$3" 2>&1 | tail -2 || echo "   [SKIP] $1"; fi
}

# Pipeline glue deps imported in-process by the FOMM/Diff2Lip stages. Kept small
# and version-free so they don't disturb Colab's CUDA torch.
echo "== Installing pipeline runtime deps =="
pip install -q ffmpeg-python scikit-image pyyaml blobfile omegaconf einops 2>&1 | tail -3 || true

# FOMM is the motion stage every pipeline engine needs.
clone "First Order Motion Model" "https://github.com/AliaksandrSiarohin/first-order-model.git" "$EXT_DEPS_DIR/first-order-model"
clone "Wav2Lip"          "https://github.com/Rudrabha/Wav2Lip.git"             "$EXT_DEPS_DIR/Wav2Lip"
clone "Diff2Lip"         "https://github.com/soumik-kanad/diff2lip.git"        "$EXT_DEPS_DIR/Diff2Lip"
clone "guided-diffusion" "https://github.com/openai/guided-diffusion.git"      "$EXT_DEPS_DIR/guided-diffusion"

# Per-engine repos + weights via the project's enhancement installer.
if [ "${#ENGINES[@]}" -gt 0 ]; then
    echo "== Installing engines: ${ENGINES[*]} =="
    bash scripts/download_enhancements.sh "${ENGINES[@]}" 2>&1 | tail -40 || true
fi

# Core checkpoints from the project's model repo.
if [ "$CORE_WEIGHTS" = "1" ]; then
    echo "== Downloading core weights =="
    python3 - <<'PY'
import os, shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
root = Path(os.environ["MODEL_ROOT"])
pairs = [
    ("fomm/vox-cpk.pth", "fomm/vox-cpk.pth"),
    ("wav2lip/wav2lip_gan.pth", "wav2lip/wav2lip_gan.pth"),
    ("diff2lip/Diff2Lip.pth", "diff2lip/Diff2Lip.pth"),
    ("gfpgan/GFPGANv1.3.pth", "gfpgan/GFPGANv1.3.pth"),
]
for remote, local in pairs:
    dst = root / local
    if dst.exists():
        print("  [OK]", local); continue
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download(repo_id="ruslanmv/avatar-renderer", filename=remote, repo_type="model")
        shutil.copy2(p, dst)
        print("  [DL]", local, f"{dst.stat().st_size/1e6:.0f} MB")
    except Exception as e:
        print("  [SKIP]", local, str(e)[:120])
PY
fi

# MuseTalk weights (if requested) into models/musetalk/.
if printf '%s\n' "${ENGINES[@]:-}" | grep -q musetalk; then
    echo "== MuseTalk weights =="
    MUSE="$MODEL_ROOT/musetalk"; mkdir -p "$MUSE"
    if ! ls "$MUSE"/*.bin "$MUSE"/*.safetensors >/dev/null 2>&1; then
        huggingface-cli download TMElyralab/MuseTalk --local-dir "$MUSE" 2>&1 | tail -8 || true
    fi
    DW="$EXT_DEPS_DIR/MuseTalk/download_weights.sh"
    [ -f "$DW" ] && (cd "$EXT_DEPS_DIR/MuseTalk" && bash download_weights.sh 2>&1 | tail -8) || true
fi

# LatentSync weights (if requested).
if printf '%s\n' "${ENGINES[@]:-}" | grep -q latentsync; then
    echo "== LatentSync weights =="
    LS="$MODEL_ROOT/latentsync"; mkdir -p "$LS"
    huggingface-cli download chunyu-li/LatentSync --local-dir "$LS" 2>&1 | tail -8 || true
fi

# EchoMimicV3-Flash — bake-off candidate for the new single-stage engine
# (colab/bakeoff_run.py). Kept OUT of the server's Python env: it gets its own
# venv that re-uses Colab's CUDA torch, so its pins cannot break the other engines.
if printf '%s\n' "${ENGINES[@]:-}" | grep -q echomimic3; then
    echo "== EchoMimicV3-Flash (repo + venv + weights, ~25 GB) =="
    EM_REPO="$EXT_DEPS_DIR/echomimic_v3"
    EM_MODELS="$MODEL_ROOT/echomimic3"
    clone "EchoMimicV3" "https://github.com/antgroup/echomimic_v3.git" "$EM_REPO"

    if [ -f "$EM_REPO/infer_flash.py" ]; then
        if [ ! -x "$EM_REPO/.venv/bin/python" ]; then
            python3 -m venv --system-site-packages "$EM_REPO/.venv" 2>&1 | tail -2 \
              || { pip install -q virtualenv 2>&1 | tail -1
                   python3 -m virtualenv --system-site-packages "$EM_REPO/.venv" 2>&1 | tail -2; }
        fi
        if [ -x "$EM_REPO/.venv/bin/python" ]; then
            # infer_flash.py imports neither tensorflow, retina-face, gradio nor
            # tensorboard (Preview/UI paths only), and torch comes from Colab.
            # pyloudnorm is imported by the script but missing from requirements.txt.
            grep -viE '^(tensorflow|retina-face|gradio|tensorboard|torch)([^a-z]|$)' \
                "$EM_REPO/requirements.txt" > "$EM_REPO/.venv/requirements.flash.txt"
            "$EM_REPO/.venv/bin/python" -m pip install -q \
                -r "$EM_REPO/.venv/requirements.flash.txt" pyloudnorm 2>&1 | tail -5
            if (cd "$EM_REPO" && .venv/bin/python infer_flash.py --help >/dev/null 2>"$EM_REPO/.venv/smoke.log"); then
                echo "   [OK] infer_flash.py imports cleanly"
            else
                echo "   [FAIL] infer_flash.py import smoke test:"; tail -15 "$EM_REPO/.venv/smoke.log"
            fi
        else
            echo "   [FAIL] could not create the EchoMimicV3 venv"
        fi
    else
        echo "   [FAIL] EchoMimicV3 repo clone is missing infer_flash.py"
    fi

    EM_MODELS="$EM_MODELS" python3 - <<'PY'
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ["EM_MODELS"]); root.mkdir(parents=True, exist_ok=True)

def fetch(label, done, **kw):
    if done.exists():
        print("  [OK]", label); return
    try:
        snapshot_download(**kw)
        print("  [DL]" if done.exists() else "  [FAIL] expected file missing after download:", label, done)
    except Exception as e:
        print("  [FAIL]", label, str(e)[:200])

# Base model (text encoder, CLIP, VAE, base transformer) — ~20 GB.
fetch("Wan2.1-Fun-V1.1-1.3B-InP", root / "Wan2.1-Fun-V1.1-1.3B-InP" / "Wan2.1_VAE.pth",
      repo_id="alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP",
      local_dir=str(root / "Wan2.1-Fun-V1.1-1.3B-InP"))
# Audio encoder used by the Flash model (fairseq checkpoint not needed).
fetch("chinese-wav2vec2-base", root / "chinese-wav2vec2-base" / "pytorch_model.bin",
      repo_id="TencentGameMate/chinese-wav2vec2-base",
      local_dir=str(root / "chinese-wav2vec2-base"), ignore_patterns=["*fairseq*"])
# Flash transformer: BadToBest/EchoMimicV3 → echomimicv3-flash-pro/ (3.7 GB).
dst = root / "flash" / "transformer" / "diffusion_pytorch_model.safetensors"
if dst.exists():
    print("  [OK] EchoMimicV3-Flash transformer")
else:
    try:
        snap = Path(snapshot_download(repo_id="BadToBest/EchoMimicV3",
                                      allow_patterns=["echomimicv3-flash-pro/*"],
                                      local_dir=str(root / "_hf")))
        src = snap / "echomimicv3-flash-pro"
        dst.parent.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file():
                shutil.move(str(f), str(dst.parent / f.name))
        print("  [DL]" if dst.exists() else "  [FAIL] transformer file missing after download:", dst)
    except Exception as e:
        print("  [FAIL] EchoMimicV3-Flash transformer", str(e)[:200])
PY
fi

echo "== Setup done =="
