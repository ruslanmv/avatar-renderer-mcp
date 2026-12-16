#!/usr/bin/env python3
"""
colab/bakeoff_run.py — run ONE bake-off candidate on one (portrait, audio) pair.

Invoked by the Colab GPU job server (POST /bakeoff/run) with a fixed argv — never
a shell string. It measures every candidate the same way:

    wall time · peak GPU memory (nvidia-smi, 0.5 s poll) · output properties ·
    model-free metrics (colab/bakeoff_metrics.py)

and writes `<out>.bakeoff.json` next to the video.

Candidates
    engine:<name>      an engine from the production registry, run through
                       colab/render_one.py → app.render.orchestrate (so the
                       strict contract and quality gate apply as in production).
    echomimic3_flash   EchoMimicV3-Flash (antgroup/echomimic_v3), run with the
                       repo's own infer_flash.py and the flags of its run_flash.sh.
    flashhead_lite     SoulX-FlashHead 1.3B, Lite weights (Soul-AILab/SoulX-FlashHead),
    flashhead_pro      and Pro weights — the repo's own generate_video.py.
    ditto              Ditto (antgroup/ditto-talkinghead), PyTorch backend, the
                       repo's own inference.py.

The last three are the streaming candidates for the live avatar (app/live): they
generate head motion, blinks and expression themselves, in chunks of about a
second (FlashHead) or 0.2 s (Ditto). Here they are run offline, on the same
inputs as everything else, to judge the picture before writing a live adapter.

EchoMimicV3-Flash notes (verified against the upstream script):
  • infer_flash.py renders ONE window of at most --video_length frames (81 by
    default = 3.24 s at 25 fps) and truncates longer audio. Longer clips are
    therefore rendered here as consecutive independent windows from the same
    reference image and concatenated. That is deliberately naive: the
    `seam_jump_ratio` metric then shows how visible the window boundaries are,
    which is what the long-clip stage of the new engine has to solve.
  • The stock script reloads all weights (~25 GB) for every window, so the wall
    time here is an UPPER bound for a warm worker; per-window times are recorded.

SoulX-FlashHead notes (verified against the upstream script):
  • Output is always 512×512 at 25 fps; the portrait is resized and centre-cropped.
  • generate_video.py must run from the repo root, exits 0 even when its ffmpeg
    mux fails, and compiles the model at start-up, so the wall time of a short
    clip is dominated by loading + compiling. `--audio_encode_mode stream` is
    used: it is the code path a live session would run.
  • Licences differ per variant: Lite uses the LTX-Video 0.9 VAE (research /
    non-commercial); Pro uses the Wan 2.1 VAE (Apache-2.0). See app/compliance.py.

Ditto notes:
  • The PyTorch backend is used (the TensorRT engines upstream ships need an
    Ampere+ GPU and TensorRT 8.6, which Colab's Python cannot install). It is
    slower than the TensorRT path, so its speed here is a LOWER bound.
  • Output keeps the portrait's resolution. inference.py ignores ffmpeg errors.
  • The model repo bundles InsightFace detectors (non-commercial research use).

Setup (repo + venv + weights): scripts/colab_gpu_setup.sh … echomimic3 | flashhead |
flashhead_pro | ditto
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

FPS = 25
REPO = Path(os.environ.get("REPO_DIR", Path(__file__).resolve().parents[1]))
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", REPO / "models"))
EXT_DEPS = Path(os.environ.get("EXT_DEPS_DIR", REPO / "external_deps"))

EM_REPO = EXT_DEPS / "echomimic_v3"
EM_MODELS = MODEL_ROOT / "echomimic3"
EM_BASE = EM_MODELS / "Wan2.1-Fun-V1.1-1.3B-InP"
EM_WAV2VEC = EM_MODELS / "chinese-wav2vec2-base"
EM_TRANSFORMER = EM_MODELS / "flash" / "transformer" / "diffusion_pytorch_model.safetensors"

FH_REPO = EXT_DEPS / "SoulX-FlashHead"
FH_MODELS = MODEL_ROOT / "flashhead"
FH_CKPT = FH_MODELS / "SoulX-FlashHead-1_3B"
FH_WAV2VEC = FH_MODELS / "wav2vec2-base-960h"

DT_REPO = EXT_DEPS / "ditto-talkinghead"
DT_MODELS = MODEL_ROOT / "ditto"
DT_DATA = DT_MODELS / "ditto_pytorch"
DT_CFG = DT_MODELS / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl"

MODEL_CANDIDATES = ("echomimic3_flash", "flashhead_lite", "flashhead_pro", "ditto")


# ── measurement helpers ──────────────────────────────────────────────────────
class VramSampler:
    """Poll nvidia-smi for GPU memory in use; keeps the peak (MiB)."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.baseline = self._read()
        self.peak = self.baseline
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @staticmethod
    def _read():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip().splitlines()
            return max(int(v) for v in out if v.strip()) if out else None
        except Exception:
            return None

    def _loop(self):
        while not self._stop.wait(self.interval):
            v = self._read()
            if v is not None and (self.peak is None or v > self.peak):
                self.peak = v

    def __enter__(self):
        if self.baseline is not None:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()


def gpu_name():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()[0]
    except Exception:
        return None


def run(argv, **kw):
    print("$ " + " ".join(str(a) for a in argv), flush=True)
    return subprocess.run([str(a) for a in argv], check=True, **kw)


def frame_count(path: Path):
    """Frames in a video file (None if it cannot be read)."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n or None
    except Exception:
        return None


def wav_seconds(path: Path) -> float:
    import wave

    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def normalise_audio(src: str, dst: Path, max_seconds: float) -> float:
    """16 kHz mono PCM WAV (what every engine here consumes); optional trim."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src]
    if max_seconds and max_seconds > 0:
        cmd += ["-t", f"{max_seconds:.3f}"]
    run(cmd + ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst])
    return wav_seconds(dst)


# ── candidates ───────────────────────────────────────────────────────────────
def run_engine(name: str, args, audio: Path, out: Path) -> dict:
    """A production-registry engine through the same CLI the server renders with."""
    run([sys.executable, REPO / "colab" / "render_one.py",
         "--image", args.image, "--audio", audio, "--out", out,
         "--engine", name, "--quality", args.quality])
    info: dict = {"quality_mode": args.quality}
    qr = out.parent / "quality_report.json"   # written by orchestrate()
    if qr.exists():
        try:
            rep = json.loads(qr.read_text())
            info["quality_report"] = {"passed": rep.get("passed"), "failures": rep.get("failures"),
                                      "provenance": rep.get("provenance")}
        except Exception:
            pass
    return info


def echomimic3_ready() -> list:
    """Missing prerequisites (empty list = ready)."""
    need = {
        "repo (infer_flash.py)": EM_REPO / "infer_flash.py",
        "repo config": EM_REPO / "config" / "config.yaml",
        "base model": EM_BASE / "Wan2.1_VAE.pth",
        "audio encoder": EM_WAV2VEC / "pytorch_model.bin",
        "flash transformer": EM_TRANSFORMER,
    }
    return [f"{k}: {v}" for k, v in need.items() if not Path(v).exists()]


def plan_windows(total_frames: int, window: int) -> list:
    """[(start_frame, n_frames)] — consecutive windows; n_frames is 4k+1 because
    the model's VAE compresses time by 4 (a shorter tail is rounded down)."""
    plan, start = [], 0
    while total_frames - start >= 5:
        n = min(window, total_frames - start)
        n = (n - 1) // 4 * 4 + 1
        plan.append((start, n))
        start += n
    return plan


def run_echomimic3_flash(args, audio: Path, out: Path, work: Path) -> dict:
    missing = echomimic3_ready()
    if missing:
        raise RuntimeError(
            "EchoMimicV3-Flash is not set up — run POST /setup {\"engines\":[\"echomimic3\"]}. "
            "Missing: " + "; ".join(missing))
    if (args.window - 1) % 4:
        raise ValueError("--window must be 4k+1 frames (e.g. 81)")

    venv_py = EM_REPO / ".venv" / "bin" / "python"
    py = venv_py if venv_py.exists() else Path(sys.executable)
    ref = work / ("ref" + Path(args.image).suffix.lower())   # output is "<stem>_output.mp4"
    shutil.copy(args.image, ref)

    total = int(wav_seconds(audio) * FPS)
    plan = plan_windows(total, args.window)
    if not plan:
        raise RuntimeError("audio too short for one window")
    print(f"[echomimic3] {total} frames → {len(plan)} window(s) of ≤{args.window} frames", flush=True)

    parts, window_seconds = [], []
    for i, (start, n) in enumerate(plan):
        seg = work / f"seg_{i:03d}.wav"
        # Half a frame of extra audio: upstream takes int(duration * fps) and
        # rounds DOWN to 4k+1, so an exact-length segment can lose 4 frames.
        run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start / FPS:.3f}",
             "-t", f"{(n + 0.5) / FPS:.3f}", "-i", audio, "-c:a", "pcm_s16le", seg])
        save = work / f"win_{i:03d}"
        t0 = time.time()
        # Flags mirror the upstream run_flash.sh; only paths, steps, size, seed
        # and guidance are parameterised.
        run([py, "infer_flash.py",
             "--image_path", ref, "--audio_path", seg,
             "--prompt", args.prompt,
             "--num_inference_steps", args.steps,
             "--config_path", "config/config.yaml",
             "--model_name", EM_BASE,
             "--ckpt_idx", 50000,
             "--transformer_path", EM_TRANSFORMER,
             "--save_path", save,
             "--wav2vec_model_dir", EM_WAV2VEC,
             "--sampler_name", "Flow_Unipc",
             "--video_length", n,
             "--guidance_scale", args.guidance,
             "--audio_guidance_scale", args.audio_guidance,
             "--audio_scale", 1.0, "--neg_scale", 1.0, "--neg_steps", 0,
             "--seed", args.seed,
             "--enable_teacache", "--teacache_threshold", 0.1, "--num_skip_start_steps", 5,
             "--riflex_k", 6, "--ulysses_degree", 1, "--ring_degree", 1,
             "--weight_dtype", "bfloat16",
             "--sample_size", args.size, args.size,
             "--fps", FPS,
             "--add_prompt", "", "--negative_prompt", "",
             "--shift", 5.0],
            cwd=str(EM_REPO))
        window_seconds.append(round(time.time() - t0, 1))
        part = save / f"{ref.stem}_output.mp4"
        if not part.exists():
            raise RuntimeError(f"infer_flash.py finished but {part} is missing")
        parts.append(part)

    # Concatenate the windows (video only), then mux the SAME audio every
    # candidate was given, so A/V comparisons are like for like.
    listing = work / "concat.txt"
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
    silent = work / "concat.mp4"
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
         "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
         "-r", FPS, silent])
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", audio,
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-shortest", "-movflags", "+faststart", out])

    try:
        commit = subprocess.run(["git", "-C", str(EM_REPO), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip() or None
    except Exception:
        commit = None
    # Frames each window really produced → exact seam positions for the metrics.
    produced = [frame_count(p) or n for p, (_, n) in zip(parts, plan)]
    seams, pos = [], 0
    for c in produced[:-1]:
        pos += c
        seams.append(pos)
    return {"windows": len(plan), "window_frames": args.window, "window_seconds": window_seconds,
            "frames_planned": [n for _, n in plan], "frames_produced": produced, "seam_frames": seams,
            "steps": args.steps, "sample_size": args.size, "seed": args.seed,
            "guidance": args.guidance, "audio_guidance": args.audio_guidance,
            "repo_commit": commit, "python": str(py)}


def _has_weights(folder: Path) -> bool:
    """A model folder counts as downloaded when it holds a file of 50 MB or more."""
    try:
        return any(f.is_file() and f.stat().st_size >= 50 * 2**20 for f in Path(folder).rglob("*"))
    except OSError:
        return False


def _venv_python(repo: Path) -> Path:
    py = repo / ".venv" / "bin" / "python"
    return py if py.exists() else Path(sys.executable)


def _repo_commit(repo: Path):
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip() or None
    except Exception:
        return None


def mux_same_audio(video: Path, audio: Path, out: Path) -> None:
    """Replace whatever audio the tool muxed with the audio every candidate was given."""
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", audio,
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-shortest", "-movflags", "+faststart", out])


def _first_video(*paths: Path):
    """The first path that is a non-empty file (the tool's output, else its video-only temp)."""
    for p in paths:
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def flashhead_ready(model_type: str = "lite") -> list:
    """Missing prerequisites (empty list = ready)."""
    need = {
        "repo (generate_video.py)": (FH_REPO / "generate_video.py").exists(),
        "repo config (flash_head/configs/infer_params.yaml)":
            (FH_REPO / "flash_head" / "configs" / "infer_params.yaml").exists(),
        "audio encoder (wav2vec2-base-960h/config.json)": (FH_WAV2VEC / "config.json").exists(),
        "audio encoder weights (wav2vec2-base-960h)": _has_weights(FH_WAV2VEC),
    }
    if model_type == "lite":
        need["Lite transformer (Model_Lite)"] = _has_weights(FH_CKPT / "Model_Lite")
        need["Lite VAE (VAE_LTX)"] = _has_weights(FH_CKPT / "VAE_LTX")
    else:
        need["Pro transformer (Model_Pro)"] = _has_weights(FH_CKPT / "Model_Pro")
        need["Pro VAE (VAE_Wan/Wan2.1_VAE.pth)"] = (FH_CKPT / "VAE_Wan" / "Wan2.1_VAE.pth").exists()
    return [k for k, ok in need.items() if not ok]


def run_flashhead(model_type: str, args, audio: Path, out: Path, work: Path) -> dict:
    missing = flashhead_ready(model_type)
    if missing:
        setup = "flashhead" if model_type == "lite" else "flashhead_pro"
        raise RuntimeError(
            f"SoulX-FlashHead ({model_type}) is not set up — run POST /setup "
            f"{{\"engines\":[\"{setup}\"]}}. Missing: " + "; ".join(missing))
    py = _venv_python(FH_REPO)
    ref = work / ("ref" + Path(args.image).suffix.lower())
    shutil.copy(args.image, ref)
    made = work / "flashhead.mp4"            # must end in .mp4; its folder must exist
    # --use_face_crop is deliberately absent: upstream declares it type=bool, so
    # ANY value (even "False") would switch it on.
    run([py, "generate_video.py",
         "--ckpt_dir", FH_CKPT, "--wav2vec_dir", FH_WAV2VEC,
         "--model_type", model_type,
         "--cond_image", ref, "--audio_path", audio,
         "--audio_encode_mode", "stream",
         "--base_seed", args.seed,
         "--save_file", made],
        cwd=str(FH_REPO))                    # it opens flash_head/configs/… relative to the cwd
    video = _first_video(made, work / "flashhead_tmp.mp4")
    if video is None:
        raise RuntimeError("generate_video.py exited 0 but wrote no video "
                           "(it does not report its own ffmpeg failures)")
    mux_same_audio(video, audio, out)
    return {"model_type": model_type, "seed": args.seed, "audio_encode_mode": "stream",
            "native_size": 512,
            "license": ("research / non-commercial (LTX-Video 0.9 VAE)" if model_type == "lite"
                        else "Apache-2.0 (code, Pro weights, Wan 2.1 VAE)"),
            "timing_note": "wall time includes loading the weights and torch.compile at start-up; "
                           "a warm worker pays that once",
            "repo_commit": _repo_commit(FH_REPO), "python": str(py)}


def ditto_ready() -> list:
    """Missing prerequisites (empty list = ready)."""
    models = DT_DATA / "models"
    aux = DT_DATA / "aux_models"
    need = {"repo (inference.py)": DT_REPO / "inference.py", "config pickle": DT_CFG}
    for name in ("appearance_extractor", "decoder", "lmdm_v0.4_hubert", "motion_extractor",
                 "stitch_network", "warp_network"):
        need[f"model {name}.pth"] = models / f"{name}.pth"
    for name in ("det_10g.onnx", "2d106det.onnx", "landmark203.onnx",
                 "hubert_streaming_fix_kv.onnx", "face_landmarker.task"):
        need[f"aux model {name}"] = aux / name
    return [f"{k}: {v}" for k, v in need.items() if not Path(v).exists()]


def run_ditto(args, audio: Path, out: Path, work: Path) -> dict:
    missing = ditto_ready()
    if missing:
        raise RuntimeError(
            "Ditto is not set up — run POST /setup {\"engines\":[\"ditto\"]}. "
            "Missing: " + "; ".join(missing))
    py = _venv_python(DT_REPO)
    ref = work / ("ref" + Path(args.image).suffix.lower())
    shutil.copy(args.image, ref)
    made = work / "ditto.mp4"                # upstream needs a path WITH a folder part
    run([py, "inference.py",
         "--data_root", DT_DATA, "--cfg_pkl", DT_CFG,
         "--audio_path", audio, "--source_path", ref, "--output_path", made],
        cwd=str(DT_REPO))
    video = _first_video(made, Path(str(made) + ".tmp.mp4"))
    if video is None:
        raise RuntimeError("inference.py exited 0 but wrote no video "
                           "(it ignores ffmpeg errors; a portrait with no detectable face also ends here)")
    mux_same_audio(video, audio, out)
    return {"backend": "pytorch",
            "license": "code Apache-2.0; bundled InsightFace detectors are non-commercial research only",
            "timing_note": "PyTorch backend: slower than upstream's TensorRT path, and the wall "
                           "time includes loading the models",
            "repo_commit": _repo_commit(DT_REPO), "python": str(py)}


# ── main ─────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description="Run one bake-off candidate.")
    ap.add_argument("--candidate", required=True,
                    help=" | ".join(MODEL_CANDIDATES) + " | engine:<name>")
    ap.add_argument("--image", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quality", default="high_quality", help="tier for engine:<name> candidates")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="trim the audio (0 = full)")
    ap.add_argument("--window", type=int, default=81, help="EchoMimic frames per window (4k+1)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--audio-guidance", type=float, default=3.0)
    ap.add_argument("--prompt", default="A person is speaking.")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / (out.stem + "_work")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    sidecar = out.with_suffix(".bakeoff.json")

    result: dict = {"candidate": args.candidate, "ok": False, "output": str(out),
                    "gpu": gpu_name(), "error": None}
    t0 = time.time()
    seam_frames = None
    try:
        audio = work / "audio_16k.wav"
        result["audio_seconds"] = round(normalise_audio(args.audio, audio, args.max_seconds), 3)

        with VramSampler() as vram:
            if args.candidate == "echomimic3_flash":
                result["run"] = run_echomimic3_flash(args, audio, out, work)
                seam_frames = result["run"]["seam_frames"]
            elif args.candidate in ("flashhead_lite", "flashhead_pro"):
                result["run"] = run_flashhead(args.candidate.split("_", 1)[1], args, audio, out, work)
            elif args.candidate == "ditto":
                result["run"] = run_ditto(args, audio, out, work)
            elif args.candidate.startswith("engine:"):
                result["run"] = run_engine(args.candidate.split(":", 1)[1], args, audio, out)
            else:
                raise ValueError(f"unknown candidate: {args.candidate}")
        result["seconds"] = round(time.time() - t0, 1)
        result["realtime_factor"] = round(result["seconds"] / max(result["audio_seconds"], 1e-3), 1)
        result["vram_peak_mib"] = vram.peak
        result["vram_baseline_mib"] = vram.baseline

        if not out.exists() or out.stat().st_size == 0:
            raise RuntimeError("candidate finished without producing a video")
        result["bytes"] = out.stat().st_size
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from bakeoff_metrics import video_metrics

            result["metrics"] = video_metrics(str(out), str(audio), seam_frames=seam_frames)
        except Exception as exc:  # a metrics problem must not hide a good render
            result["metrics_error"] = f"{type(exc).__name__}: {exc}"
        try:
            # Whole-clip conversation checks (app/live/qa.py): lips against the voice, head
            # and torso against each other, joints when a pose model is present. What it
            # cannot measure comes back as null with a reason, never as a pass.
            sys.path.insert(0, str(REPO))
            from app.live.qa import measure_file

            result["conversation"] = measure_file(str(out), str(audio), seams=seam_frames)
        except Exception as exc:  # reported, and shown as "not measured" in the report
            result["conversation_error"] = f"{type(exc).__name__}: {exc}"
        result["ok"] = True
    except subprocess.CalledProcessError as exc:
        result["error"] = f"command failed (exit {exc.returncode}): {' '.join(map(str, exc.cmd))[:300]}"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result.setdefault("seconds", round(time.time() - t0, 1))
        sidecar.write_text(json.dumps(result))
        shutil.rmtree(work, ignore_errors=True)

    print("BAKEOFF_RESULT " + json.dumps(result), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
