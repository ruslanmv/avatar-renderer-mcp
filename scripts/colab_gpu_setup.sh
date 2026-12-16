#!/usr/bin/env bash
# =============================================================================
# colab_gpu_setup.sh — install engine repos + weights for the Colab GPU runner.
#
# Called by colab/colab_gpu_server.py (POST /setup). Reuses the repo's existing
# installers so there is a single source of truth.
#
# Usage:  bash scripts/colab_gpu_setup.sh <core_weights:0|1> [engine ...]
#   engines: musetalk diff2lip latentsync liveportrait emotion eye_gaze ...
#   bake-off models (own venv each): echomimic3 flashhead flashhead_pro ditto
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

make_venv() {  # repo_dir — a venv that re-uses Colab's CUDA torch, so a model's pins stay its own
    [ -x "$1/.venv/bin/python" ] && return 0
    python3 -m venv --system-site-packages "$1/.venv" 2>&1 | tail -2 \
      || { pip install -q virtualenv 2>&1 | tail -1
           python3 -m virtualenv --system-site-packages "$1/.venv" 2>&1 | tail -2; }
    [ -x "$1/.venv/bin/python" ]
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

# SoulX-FlashHead — streaming candidate for the live avatar (colab/bakeoff_run.py).
#   flashhead      Lite weights (~8 GB). Research / non-commercial: Lite needs the LTX-Video 0.9 VAE.
#   flashhead_pro  Pro weights (~6.5 GB). The Apache-2.0 variant.
if printf '%s\n' "${ENGINES[@]:-}" | grep -qE '^flashhead(_pro)?$'; then
    echo "== SoulX-FlashHead (repo + venv + weights) =="
    FH_REPO="$EXT_DEPS_DIR/SoulX-FlashHead"
    clone "SoulX-FlashHead" "https://github.com/Soul-AILab/SoulX-FlashHead.git" "$FH_REPO"

    if [ -f "$FH_REPO/generate_video.py" ]; then
        if make_venv "$FH_REPO"; then
            # Left out on purpose: gradio/flask (UI only), xformers (never imported),
            # nvidia-nccl-cu12 (pinned against another torch build), opencv-python
            # (the headless wheel is enough) and torch (Colab's is used). The
            # mediapipe pin is relaxed because 0.10.9 has no wheel for every Python.
            grep -viE '^(gradio|flask|xformers|nvidia-nccl-cu12|opencv-python|torch)([^a-z-]|$)' \
                "$FH_REPO/requirements.txt" \
              | sed -E 's/^mediapipe==.*/mediapipe>=0.10.9/' > "$FH_REPO/.venv/requirements.bakeoff.txt"
            "$FH_REPO/.venv/bin/python" -m pip install -q \
                -r "$FH_REPO/.venv/requirements.bakeoff.txt" 2>&1 | tail -5
            if (cd "$FH_REPO" && .venv/bin/python generate_video.py --help >/dev/null 2>"$FH_REPO/.venv/smoke.log"); then
                echo "   [OK] generate_video.py imports cleanly"
            else
                echo "   [FAIL] generate_video.py import smoke test:"; tail -15 "$FH_REPO/.venv/smoke.log"
            fi
        else
            echo "   [FAIL] could not create the SoulX-FlashHead venv"
        fi
    else
        echo "   [FAIL] SoulX-FlashHead repo clone is missing generate_video.py"
    fi

    FH_MODELS="$MODEL_ROOT/flashhead" \
    FH_LITE="$(printf '%s\n' "${ENGINES[@]}" | grep -qx flashhead && echo 1 || echo 0)" \
    FH_PRO="$(printf '%s\n' "${ENGINES[@]}" | grep -qx flashhead_pro && echo 1 || echo 0)" \
    python3 - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ["FH_MODELS"]); root.mkdir(parents=True, exist_ok=True)
ckpt, w2v = root / "SoulX-FlashHead-1_3B", root / "wav2vec2-base-960h"

def big(folder):  # a weights folder counts as present when it holds a file of 50 MB or more
    return folder.is_dir() and any(f.is_file() and f.stat().st_size >= 50 * 2**20 for f in folder.rglob("*"))

def fetch(label, done, **kw):
    if done():
        print("  [OK]", label); return
    try:
        snapshot_download(**kw)
        print("  [DL]" if done() else "  [FAIL] files missing after download:", label)
    except Exception as e:
        print("  [FAIL]", label, str(e)[:200])

if os.environ.get("FH_LITE") == "1":
    fetch("FlashHead Lite transformer + LTX VAE (7.8 GB)",
          lambda: big(ckpt / "Model_Lite") and big(ckpt / "VAE_LTX"),
          repo_id="Soul-AILab/SoulX-FlashHead-1_3B",
          allow_patterns=["Model_Lite/*", "VAE_LTX/*"], local_dir=str(ckpt))
if os.environ.get("FH_PRO") == "1":
    fetch("FlashHead Pro transformer + Wan VAE (6.5 GB)",
          lambda: big(ckpt / "Model_Pro") and (ckpt / "VAE_Wan" / "Wan2.1_VAE.pth").exists(),
          repo_id="Soul-AILab/SoulX-FlashHead-1_3B",
          allow_patterns=["Model_Pro/*", "VAE_Wan/*"], local_dir=str(ckpt))
# Audio encoder for both variants (loaded with local_files_only=True).
fetch("wav2vec2-base-960h (0.4 GB)", lambda: (w2v / "config.json").exists() and big(w2v),
      repo_id="facebook/wav2vec2-base-960h",
      allow_patterns=["*.json", "model.safetensors"], local_dir=str(w2v))
PY
fi

# Ditto — streaming candidate for the live avatar (colab/bakeoff_run.py). PyTorch
# backend only: upstream's TensorRT engines need TensorRT 8.6 and an Ampere+ GPU.
# The model repo bundles InsightFace detectors (non-commercial research use), and
# its config is a pickle that upstream loads with pickle.load — fine on this
# throw-away VM, not something to copy onto a workstation unread.
if printf '%s\n' "${ENGINES[@]:-}" | grep -qx ditto; then
    echo "== Ditto (repo + venv + PyTorch weights, ~2.3 GB) =="
    DT_REPO="$EXT_DEPS_DIR/ditto-talkinghead"
    clone "Ditto" "https://github.com/antgroup/ditto-talkinghead.git" "$DT_REPO"

    if [ -f "$DT_REPO/inference.py" ]; then
        if make_venv "$DT_REPO"; then
            # Upstream ships a conda environment.yaml, not a requirements file. These
            # are the packages inference.py imports that Colab may lack; the Cython
            # module (core/utils/blend) is compiled on first import and needs
            # setuptools for the distutils shim on Python 3.12+.
            "$DT_REPO/.venv/bin/python" -m pip install -q cython setuptools librosa imageio \
                imageio-ffmpeg scikit-image scikit-learn filetype tqdm colored einops \
                mediapipe onnxruntime-gpu 2>&1 | tail -5
            if (cd "$DT_REPO" && .venv/bin/python -c "import stream_pipeline_offline" 2>"$DT_REPO/.venv/smoke.log"); then
                echo "   [OK] Ditto imports cleanly (Cython blend module compiled)"
            else
                echo "   [FAIL] Ditto import smoke test:"; tail -15 "$DT_REPO/.venv/smoke.log"
            fi
        else
            echo "   [FAIL] could not create the Ditto venv"
        fi
    else
        echo "   [FAIL] Ditto repo clone is missing inference.py"
    fi

    DT_MODELS="$MODEL_ROOT/ditto" python3 - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ["DT_MODELS"]); root.mkdir(parents=True, exist_ok=True)
done = lambda: all(p.exists() for p in (  # noqa: E731
    root / "ditto_pytorch" / "models" / "decoder.pth",
    root / "ditto_pytorch" / "models" / "lmdm_v0.4_hubert.pth",
    root / "ditto_pytorch" / "aux_models" / "hubert_streaming_fix_kv.onnx",
    root / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl"))
if done():
    print("  [OK] Ditto PyTorch weights")
else:
    try:
        snapshot_download(repo_id="digital-avatar/ditto-talkinghead",
                          allow_patterns=["ditto_pytorch/*", "ditto_cfg/*"], local_dir=str(root))
        print("  [DL]" if done() else "  [FAIL] files missing after download:", "Ditto PyTorch weights")
    except Exception as e:
        print("  [FAIL] Ditto PyTorch weights", str(e)[:200])
PY
fi

echo "== Setup done =="
