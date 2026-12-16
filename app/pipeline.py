"""
pipeline.py – FOMM + Diff2Lip (+ Wav2Lip fallback) + optional GFPGAN

Input:
    face_image       – path to PNG/JPG portrait
    audio            – path to WAV (ideally 16kHz mono; but ffmpeg will decode other)
    reference_video  – optional driver MP4
    out_path         – target MP4 file

Returns:
    Absolute path to the finished MP4.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import glob
from pathlib import Path
from typing import Optional, Any, Tuple, List

import torch

from .wav2lip_compat import patch_wav2lip_audio_for_librosa

log = logging.getLogger("avatar-renderer.pipeline")

# --------------------------------------------------------------------------- #
# Torchvision monkeypatch for BasicSR/GFPGAN compatibility (safe no-op if not needed)
# --------------------------------------------------------------------------- #
try:
    from torchvision.transforms import functional_tensor  # noqa: F401
except Exception:
    try:
        import torchvision.transforms.functional as functional  # noqa: F401
        sys.modules["torchvision.transforms.functional_tensor"] = functional
    except Exception:
        pass

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

def _resolve_model_root() -> Path:
    env = os.environ.get("MODEL_ROOT")
    if env:
        return Path(env)
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists() or (cwd / "Makefile").exists() or (cwd / "app").exists():
        return cwd / "models"
    return Path("/models")


MODEL_ROOT = _resolve_model_root()

FOMM_CKPT = MODEL_ROOT / "fomm" / "vox-cpk.pth"

# Diff2Lip: support BOTH checkpoints (paper + legacy)
D2L_PAPER_CKPT = MODEL_ROOT / "diff2lip" / "e7.24.1.3_model260000_paper.pt"
D2L_LEGACY_CKPT = MODEL_ROOT / "diff2lip" / "Diff2Lip.pth"

W2L_CKPT = MODEL_ROOT / "wav2lip" / "wav2lip_gan.pth"
GFPGAN_CKPT = MODEL_ROOT / "gfpgan" / "GFPGANv1.3.pth"

EXT_DEPS_DIR = Path(os.environ.get("EXT_DEPS_DIR", "external_deps"))

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _ffmpeg_binary_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _ffprobe_binary_available() -> bool:
    return shutil.which("ffprobe") is not None


def load_module_from_path(module_name: str, file_path: Path) -> Any:
    """
    Dynamically load a Python module from a file path.
    Injects the parent directory to sys.path so internal imports work.
    """
    if not file_path.exists():
        raise ImportError(f"Module file not found: {file_path}")

    module_dir = str(file_path.parent.resolve())
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec: {file_path}")

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        raise ImportError(f"Failed to execute module {file_path}: {e}") from e

    return module


def _run_cmd_capture_tail(cmd: List[str], env: Optional[dict] = None, tail_lines: int = 30) -> Tuple[int, str]:
    """
    Run subprocess, capture combined stdout/stderr, return (returncode, tail_text).
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    lines: List[str] = []
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        if len(lines) > 5000:
            lines = lines[-2500:]
    proc.wait()
    tail = "\n".join(lines[-tail_lines:])
    return proc.returncode, tail


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _audio_to_16k_mono(in_audio: str, out_wav: str) -> None:
    """
    Convert audio to a 16 kHz mono WAV that Python's wave module can read.

    Some TTS engines emit IEEE-float WAV files (format tag 3). The FOMM
    wrapper opens the driving audio with the stdlib wave module, which only
    supports PCM WAV files, so force signed 16-bit PCM here.
    """
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", in_audio,
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        out_wav,
    ]
    subprocess.check_call(cmd)


def _make_silent_video_from_frames(frames_dir: Path, out_mp4: Path, fps: int = 25) -> None:
    cmd = [
        "ffmpeg", "-y",
        "-loglevel", "error",
        "-r", str(fps),
        "-i", str(frames_dir / "%04d.png"),
        "-an",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    subprocess.check_call(cmd)


def _remux_video_with_audio(
    video_in: Path, audio_in: Path, out_mp4: Path, video_args: Optional[List[str]] = None
) -> None:
    """
    ALWAYS remux final output to guarantee audio exists.
    Keeps video stream as-is (or re-encodes it with `video_args` — the tier's
    resolution/fps/crf — when given) and encodes audio to AAC.
    Audio duration is preserved (not truncated to video length).
    """
    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-i", str(video_in),
        "-i", str(audio_in),
        "-map", "0:v:0",
        "-map", "1:a:0",
        *(video_args or ["-c:v", "copy"]),
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.check_call(cmd)


def _verify_has_audio(path: Path) -> bool:
    if not _ffprobe_binary_available():
        return True
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
        )
        streams = [s.strip() for s in out.splitlines() if s.strip()]
        return "audio" in streams
    except Exception:
        return True


# --------------------------------------------------------------------------- #
# ✅ FIX: Robust mpi4py mock (package) with COMM_WORLD.bcast and friends
# --------------------------------------------------------------------------- #

def _create_mpi4py_mock(mock_root: Path) -> None:
    """
    Create a minimal mpi4py package that satisfies guided-diffusion's dist_util.py.

    guided_diffusion/dist_util.py expects:
      from mpi4py import MPI
      comm = MPI.COMM_WORLD
      comm.Get_rank(), comm.Get_size(), comm.bcast(), comm.Barrier(), etc.
      AND comm.rank, comm.size as properties
    """
    pkg = mock_root / "mpi4py"
    _ensure_dir(pkg)

    init_py = pkg / "__init__.py"

    # Minimal but compatible API surface
    init_py.write_text(
        """\
# Auto-generated mpi4py mock for single-process inference
# This is only meant to satisfy guided-diffusion / Diff2Lip imports.

class _Op:
    pass

class _Comm:
    # Properties (used by dist_util.py)
    @property
    def rank(self):
        return 0
    
    @property
    def size(self):
        return 1
    
    # Methods (also part of MPI API)
    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def bcast(self, obj, root=0):
        # Single process: broadcast is identity
        return obj

    def Barrier(self):
        return None

    def allreduce(self, obj, op=None):
        # Single process: reduce is identity
        return obj

    def gather(self, obj, root=0):
        return [obj]

    def scatter(self, obj, root=0):
        if isinstance(obj, (list, tuple)) and obj:
            return obj[0]
        return obj

    def Abort(self, code=1):
        raise SystemExit(code)

class _MPI:
    COMM_WORLD = _Comm()
    SUM = _Op()
    MAX = _Op()
    MIN = _Op()

MPI = _MPI()
""",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# Stage 1: FOMM
# --------------------------------------------------------------------------- #

def run_fomm(face_img: str, audio_wav: str, ref_video: Optional[str], tmp_dir: Path) -> Path:
    """
    Run First Order Motion Model to animate the face.
    Produces frames %04d.png in frames_dir.
    """
    fomm_wrapper = EXT_DEPS_DIR / "first-order-model" / "fomm_wrapper.py"
    fomm_demo_py = EXT_DEPS_DIR / "first-order-model" / "demo.py"
    fomm_path = fomm_wrapper if fomm_wrapper.exists() else fomm_demo_py
    if not fomm_path.exists():
        raise RuntimeError(f"FOMM not found at {EXT_DEPS_DIR / 'first-order-model'}")

    fomm_demo = load_module_from_path("fomm_demo", fomm_path)

    frames_dir = tmp_dir / "fomm_frames"
    _ensure_dir(frames_dir)

    class _Args:
        source_image = face_img
        driving_audio = audio_wav
        driving_video = ref_video
        result_dir = str(frames_dir)
        checkpoint = str(FOMM_CKPT)
        cpu = not torch.cuda.is_available()
        relative = True
        adapt_scale = True

    if not hasattr(fomm_demo, "main"):
        raise RuntimeError("FOMM module loaded but 'main' function not found")

    fomm_demo.main(_Args())
    return frames_dir


# --------------------------------------------------------------------------- #
# Stage 2: Diff2Lip (subprocess) with BOTH checkpoint styles
# --------------------------------------------------------------------------- #

def _diff2lip_script() -> Path:
    return EXT_DEPS_DIR / "Diff2Lip" / "generate.py"


def _pick_diff2lip_ckpts() -> List[Path]:
    ckpts: List[Path] = []
    if D2L_PAPER_CKPT.exists():
        ckpts.append(D2L_PAPER_CKPT)
    if D2L_LEGACY_CKPT.exists():
        ckpts.append(D2L_LEGACY_CKPT)
    return ckpts


def _diff2lip_flags_for_checkpoint(ckpt: Path) -> Tuple[List[str], List[str], List[str], List[str], List[str]]:
    """
    Best-effort flags matching the "paper" model.
    Your fingerprint shows both models look identical (same tensor shapes),
    so we can use the same flags for both.
    """
    model_flags = [
        "--attention_resolutions", "32,16,8",
        "--class_cond", "False",
        "--learn_sigma", "True",
        "--num_channels", "128",
        "--num_head_channels", "64",
        "--num_res_blocks", "2",
        "--resblock_updown", "True",
        "--use_fp16", "True",
        "--use_scale_shift_norm", "False",
    ]
    diffusion_flags = [
        "--predict_xstart", "False",
        "--diffusion_steps", "1000",
        "--noise_schedule", "linear",
        "--rescale_timesteps", "False",
    ]
    sample_flags = [
        "--sampling_seed", "7",
        "--sampling_input_type", "gt",
        "--sampling_ref_type", "gt",
        "--timestep_respacing", "ddim25",
        "--use_ddim", "True",
        f"--model_path={str(ckpt)}",
    ]
    data_flags = [
        "--nframes", "5",
        "--nrefer", "1",
        "--image_size", "128",
        "--sampling_batch_size", "16",
    ]
    tfg_flags = [
        "--face_hide_percentage", "0.5",
        "--use_ref", "True",
        "--use_audio", "True",
        "--audio_as_style", "True",
    ]
    return model_flags, diffusion_flags, sample_flags, data_flags, tfg_flags


def run_diff2lip(frames_dir: Path, audio_in: str, tmp_dir: Path) -> Path:
    """
    Run Diff2Lip generate.py as subprocess.
    Returns: output_video_path
    
    Note: Diff2Lip internally uses 16kHz mono audio for inference,
    but we don't return that audio - the caller should use the original
    high-quality audio for final output.
    """
    gen = _diff2lip_script()
    if not gen.exists():
        raise RuntimeError(f"Diff2Lip generate.py not found at: {gen}")

    if not _ffmpeg_binary_available():
        raise RuntimeError("ffmpeg not found; Diff2Lip requires ffmpeg")

    # Convert frames -> mp4
    d2l_input_mp4 = tmp_dir / "d2l_input.mp4"
    _make_silent_video_from_frames(frames_dir, d2l_input_mp4, fps=25)

    # Convert audio to 16k mono for Diff2Lip inference
    # This is only used internally by Diff2Lip for lip-sync
    audio_16k = tmp_dir / "audio_16k_mono.wav"
    _audio_to_16k_mono(audio_in, str(audio_16k))

    # ✅ Inject mpi4py mock BEFORE Diff2Lip imports happen
    mock_root = tmp_dir / "mock_libs"
    _ensure_dir(mock_root)
    _create_mpi4py_mock(mock_root)

    # Ensure Diff2Lip can import its guided_diffusion (the one inside Diff2Lip repo)
    env = os.environ.copy()
    d2l_root = (EXT_DEPS_DIR / "Diff2Lip").resolve()
    guided_root = (EXT_DEPS_DIR / "Diff2Lip" / "guided-diffusion").resolve()

    env["PYTHONPATH"] = (
        f"{str(mock_root.resolve())}{os.pathsep}"
        f"{str(d2l_root)}{os.pathsep}"
        f"{str(guided_root)}{os.pathsep}"
        f"{env.get('PYTHONPATH', '')}"
    )

    # (Optional) avoid some MPI init assumptions
    env.setdefault("MASTER_ADDR", "127.0.0.1")
    env.setdefault("MASTER_PORT", "29500")

    out_dir = tmp_dir / "d2l_out"
    _ensure_dir(out_dir)
    out_mp4 = out_dir / "result.mp4"

    ckpts = _pick_diff2lip_ckpts()
    if not ckpts:
        raise RuntimeError("No Diff2Lip checkpoints found. Put one in models/diff2lip/")

    last_tail = ""
    for ckpt in ckpts:
        model_flags, diffusion_flags, sample_flags, data_flags, tfg_flags = _diff2lip_flags_for_checkpoint(ckpt)

        gen_flags = [
            "--generate_from_filelist", "0",
            "--video_path", str(d2l_input_mp4),
            "--audio_path", str(audio_16k),
            "--out_path", str(out_mp4),
            "--sample_path", str(out_dir),
            "--save_orig", "False",
            "--face_det_batch_size", "16",
            "--pads", "0,0,0,0",
            "--is_voxceleb2", "False",
        ]

        all_args = model_flags + diffusion_flags + sample_flags + data_flags + tfg_flags + gen_flags
        
        # Simple subprocess call - PyAV should be installed
        cmd = [sys.executable, str(gen)] + all_args
        
        log.info(f"[pipeline] Diff2Lip trying ckpt: {ckpt.name}")
        log.info(f"[pipeline] Diff2Lip running: {' '.join(cmd)}")

        if out_mp4.exists():
            out_mp4.unlink()

        code, tail = _run_cmd_capture_tail(cmd, env=env, tail_lines=60)
        if code == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
            # ✅ Return just the video - caller uses original audio
            log.info(f"[pipeline] Diff2Lip succeeded with {ckpt.name}")
            return out_mp4

        last_tail = tail
        log.warning("[pipeline] Diff2Lip failed output (tail):")
        log.info(last_tail)

    raise RuntimeError(f"Diff2Lip failed for all checkpoints. Last tail:\n{last_tail}")


# --------------------------------------------------------------------------- #
# Stage 3: Wav2Lip fallback
# --------------------------------------------------------------------------- #

def run_wav2lip(frames_dir: Path, audio_wav: str, tmp_dir: Path) -> Path:
    wav2lip_dir = EXT_DEPS_DIR / "Wav2Lip"
    script = wav2lip_dir / "inference.py"
    if not script.exists():
        log.warning("[pipeline] Wav2Lip missing; returning frames without lip-sync.")
        return frames_dir

    if not _ffmpeg_binary_available():
        log.warning("[pipeline] ffmpeg not available; returning frames without lip-sync.")
        return frames_dir

    # Keep the vendored Wav2Lip subprocess compatible with librosa >= 0.10,
    # where librosa.filters.mel requires sr/n_fft to be keyword arguments.
    patch_wav2lip_audio_for_librosa(wav2lip_dir)

    silent_vid = tmp_dir / "wav2lip_input.mp4"
    out_vid = tmp_dir / "wav2lip_out.mp4"

    _make_silent_video_from_frames(frames_dir, silent_vid, fps=25)

    os.makedirs("temp", exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{str(wav2lip_dir.resolve())}{os.pathsep}{env.get('PYTHONPATH', '')}"

    cmd = [
        sys.executable, str(script),
        "--checkpoint_path", str(W2L_CKPT),
        "--face", str(silent_vid),
        "--audio", str(audio_wav),
        "--outfile", str(out_vid),
        "--resize_factor", "1",
    ]

    try:
        subprocess.check_call(cmd, env=env)
        if out_vid.exists() and out_vid.stat().st_size > 0:
            return out_vid
        log.warning("[pipeline] Wav2Lip finished but output missing/empty; returning frames.")
        return frames_dir
    except Exception as e:
        log.warning(f"[pipeline] Wav2Lip failed: {e}")
        return frames_dir


# --------------------------------------------------------------------------- #
# Stage 4: GFPGAN enhancement (frames only)
# --------------------------------------------------------------------------- #

def enhance_with_gfpgan(frames_or_video: Any, tmp_dir: Path) -> Path:
    try:
        from gfpgan import GFPGANer
    except Exception:
        log.warning("[pipeline] GFPGAN not installed; skipping.")
        return Path(frames_or_video)

    import cv2

    out_dir = tmp_dir / "gfpgan_frames"
    _ensure_dir(out_dir)

    input_path = Path(frames_or_video)

    if input_path.is_file():
        extracted = tmp_dir / "video_extract_frames"
        _ensure_dir(extracted)
        subprocess.check_call([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(input_path),
            str(extracted / "%04d.png"),
        ])
        input_path = extracted

    if not input_path.is_dir():
        return input_path

    try:
        restorer = GFPGANer(
            model_path=str(GFPGAN_CKPT),
            upscale=2,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=None,
        )
    except Exception as e:
        log.warning(f"[pipeline] Failed to init GFPGAN: {e}")
        return input_path

    pngs = sorted(glob.glob(str(input_path / "*.png")))
    log.info(f"[pipeline] Enhancing {len(pngs)} frames with GFPGAN...")

    for p in pngs:
        basename = os.path.basename(p)
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        _, _, out_img = restorer.enhance(img, has_aligned=False, only_center_face=False, paste_back=True)
        cv2.imwrite(str(out_dir / basename), out_img)

    return out_dir


# --------------------------------------------------------------------------- #
# Final encode (frames + audio)
# --------------------------------------------------------------------------- #

def encode_mp4(
    frames_dir: Path, audio_wav: str, out_mp4: str, fps: int = 25,
    video_args: Optional[List[str]] = None,
) -> None:
    """
    Encode frames to MP4 with audio.
    Audio duration is preserved (video extends last frame if needed).

    `fps` is the rate the frames were GENERATED at. `video_args` are the ffmpeg
    output args for the tier (app.modes.video_encode_args); None = legacy encode.
    """
    if not _ffmpeg_binary_available():
        raise RuntimeError("ffmpeg not found on PATH")

    frame_files = sorted(glob.glob(str(frames_dir / "*.png")))
    if not frame_files:
        raise RuntimeError(f"No PNG frames found in {frames_dir}")

    cmd = [
        "ffmpeg", "-y",
        "-loglevel", "warning",
        "-thread_queue_size", "1024",
        "-r", str(fps),
        "-i", f"{frames_dir}/%04d.png",
        "-i", audio_wav,
        *(video_args or ["-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p"]),
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.check_call(cmd)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

def render_pipeline(
    *,
    face_image: str,
    audio: str,
    out_path: str,
    reference_video: Optional[str] = None,
    viseme_json: Optional[str] = None,
    quality_mode: str = "auto",
    force_wav2lip: bool = False,
    enhancements: Optional[List[str]] = None,
    transcript: Optional[str] = None,
    strict: bool = False,
    lip_sync_engine: Optional[str] = None,
    config: Any = None,
    report: Optional[dict] = None,
) -> str:
    """
    FOMM -> (Diff2Lip or Wav2Lip) -> optional GFPGAN -> optional enhancements -> final mp4

    Production contract (strict tiers):
        strict: if True, NOTHING is substituted silently. A requested motion
            driver or lip-sync engine that is unavailable or fails raises, Wav2Lip
            is never used as a stand-in, and frames without lip-sync are never
            delivered. If False (default, legacy behaviour) the pipeline degrades
            as before, but every substitution is recorded in `report["degraded"]`.
        lip_sync_engine: pin the lip-sync engine ("musetalk" | "latentsync" |
            "diff2lip" | "wav2lip"). Under strict, only that engine may produce
            the mouth. None = best available (MuseTalk/LatentSync → Diff2Lip).
        config: the tier's RenderConfig (app.modes); its resolution/fps/crf are
            applied in the final encode. None = legacy encode settings.
        report: optional dict filled with what actually ran (motion, lip_sync,
            face_restore, degraded, enhancements) for the quality report.

    Args:
        face_image: Path to portrait image
        audio: Path to audio file
        out_path: Output video path
        reference_video: Optional reference video for motion
        viseme_json: Optional viseme data
        quality_mode: Quality mode (auto, real_time, high_quality, cinematic, 3d)
        force_wav2lip: If True, use Wav2Lip instead of Diff2Lip regardless of quality_mode
        enhancements: Optional list of enhancement names to apply (e.g., ["emotion_expressions",
                      "eye_gaze_blink"]). If None, no enhancements run (preserves original behavior).
                      Use ["all"] to enable all available enhancements.
        transcript: Optional text transcript of the audio (used by emotion and gesture enhancements)

    Audio handling:
    - Diff2Lip uses 16kHz mono internally for lip-sync inference
    - Final output uses the ORIGINAL high-quality audio for best quality
    """
    tmp = Path(tempfile.mkdtemp(prefix="vidgen_"))

    if not Path(face_image).exists():
        raise FileNotFoundError(f"Face image not found: {face_image}")
    if not Path(audio).exists():
        raise FileNotFoundError(f"Audio file not found: {audio}")

    # What actually ran — surfaced to the caller so provenance is truthful.
    rep: dict = report if report is not None else {}
    rep.update({"strict": strict, "motion": None, "lip_sync": None, "face_restore": None})
    rep.setdefault("degraded", [])

    def _degrade(msg: str) -> None:
        """A substitution/skip that lowers quality: fatal under strict, else recorded."""
        if strict:
            raise RuntimeError(f"[strict] {msg}")
        log.warning("[pipeline] DEGRADED: %s", msg)
        rep["degraded"].append(msg)

    def _requested(stage: str) -> List[str]:
        """Enabled enhancement names registered for a pipeline stage."""
        if not enabled_enhancements:
            return []
        from .enhancements import registry as _reg
        return sorted(n for n in enabled_enhancements
                      if _reg.get(n) is not None and _reg.get(n).stage == stage)

    pinned = (lip_sync_engine or "").strip().lower() or None
    if force_wav2lip:
        pinned = "wav2lip"
    video_args = None
    if config is not None:
        from .modes import video_encode_args
        video_args = video_encode_args(config)

    # ─────────────────────────────────────────────────────────────────────────
    # Enhancement setup (additive — only runs if enhancements are requested)
    # ─────────────────────────────────────────────────────────────────────────
    enhancement_ctx = None
    enabled_enhancements = None

    if enhancements:
        try:
            from .enhancements import EnhancementContext, registry as enhancement_registry

            if "all" in enhancements:
                enabled_enhancements = set(enhancement_registry.list_names())
            else:
                enabled_enhancements = set(enhancements)

            enhancement_ctx = EnhancementContext(
                face_image=face_image,
                audio_path=audio,
                reference_video=reference_video,
                viseme_json=viseme_json,
                transcript=transcript,
                quality_mode=quality_mode,
                tmp_dir=tmp,
                fps=25,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )

            # Run TTS-stage enhancements (e.g., CosyVoice) BEFORE core pipeline
            enhancement_ctx = enhancement_registry.apply_stage(
                enhancement_ctx, "tts", enabled_enhancements
            )
            if enhancement_ctx.audio_path != audio and Path(enhancement_ctx.audio_path).exists():
                audio = enhancement_ctx.audio_path
                log.info(f"[pipeline] Audio updated by TTS enhancement: {audio}")

            # Run pre_motion enhancements (e.g., emotion detection)
            enhancement_ctx = enhancement_registry.apply_stage(
                enhancement_ctx, "pre_motion", enabled_enhancements
            )
            if enhancement_ctx.detected_emotion:
                log.info(f"[pipeline] Detected emotion: {enhancement_ctx.detected_emotion}")

        except ImportError:
            enhancement_ctx = None
            _degrade(f"enhancement modules not available; requested {sorted(enhancements)} were not applied")

    def _enh_error(name: str) -> str:
        logs = enhancement_ctx.enhancement_logs if enhancement_ctx else {}
        return logs.get(name, "not available (repo or weights missing)")

    # ─────────────────────────────────────────────────────────────────────────
    # Motion driver enhancements (Hallo3, InsTaG, LivePortrait — if requested)
    # ─────────────────────────────────────────────────────────────────────────
    motion_driver_handled = False
    fomm_frames: Path
    motion_requested = _requested("motion_driver") if enhancement_ctx else []

    if enhancement_ctx and enabled_enhancements:
        try:
            from .enhancements import registry as enhancement_registry

            enhancement_ctx = enhancement_registry.apply_stage(
                enhancement_ctx, "motion_driver", enabled_enhancements
            )
            if enhancement_ctx.frames_dir and enhancement_ctx.frames_dir.exists():
                fomm_frames = enhancement_ctx.frames_dir
                motion_driver_handled = True
                log.info(f"[pipeline] Motion driver enhancement produced frames: {fomm_frames}")
            elif enhancement_ctx.video_path and enhancement_ctx.video_path.exists():
                motion_driver_handled = True
                log.info(f"[pipeline] Motion driver enhancement produced video: {enhancement_ctx.video_path}")
        except Exception as e:
            log.warning(f"[pipeline] Motion driver enhancement failed: {e}.")

    if motion_requested and not motion_driver_handled:
        _degrade(
            "motion driver(s) %s produced no output (%s); FOMM used instead"
            % (motion_requested, "; ".join(f"{n}: {_enh_error(n)}" for n in motion_requested))
        )

    # Core FOMM (original — only if no motion driver enhancement took over)
    if motion_driver_handled:
        applied = [n for n in enhancement_ctx.applied_enhancements if n in motion_requested]
        rep["motion"] = applied[-1] if applied else "motion_driver"
    else:
        fomm_audio = tmp / "fomm_audio_16k_mono_pcm.wav"
        _audio_to_16k_mono(audio, str(fomm_audio))
        fomm_frames = run_fomm(face_image, str(fomm_audio), reference_video, tmp)
        rep["motion"] = "fomm"

    # ✅ ALWAYS use original high-quality audio for final output
    final_audio = audio

    lip_result: Path

    def _wav2lip() -> Path:
        """Run Wav2Lip. It returns its input frames untouched when the repo is
        missing or inference fails — i.e. a video with NO lip-sync at all."""
        res = run_wav2lip(fomm_frames, audio, tmp)
        if Path(res) == Path(fomm_frames):
            _degrade("Wav2Lip unavailable or failed — the output has NO lip-sync")
        else:
            rep["lip_sync"] = "wav2lip"
        return res

    # If motion driver produced a complete video, skip lip-sync
    if motion_driver_handled and enhancement_ctx and enhancement_ctx.video_path:
        lip_result = enhancement_ctx.video_path
        rep["lip_sync"] = rep["motion"]
    elif force_wav2lip:
        log.info("[pipeline] Wav2Lip forced via --wav2lip flag")
        lip_result = _wav2lip()
    else:
        # ─── Check if lip-sync enhancements want to handle this ───
        lip_sync_handled = False
        lip_requested = _requested("lip_sync") if enhancement_ctx else []
        if enhancement_ctx and enabled_enhancements:
            try:
                from .enhancements import registry as enhancement_registry

                enhancement_ctx.frames_dir = fomm_frames
                enhancement_ctx = enhancement_registry.apply_stage(
                    enhancement_ctx, "lip_sync", enabled_enhancements
                )
                if enhancement_ctx.video_path and enhancement_ctx.video_path.exists():
                    lip_result = enhancement_ctx.video_path
                    lip_sync_handled = True
                    log.info(f"[pipeline] Lip-sync enhancement produced: {lip_result}")
                elif (enhancement_ctx.frames_dir and
                      enhancement_ctx.frames_dir.exists() and
                      enhancement_ctx.frames_dir != fomm_frames):
                    lip_result = enhancement_ctx.frames_dir
                    lip_sync_handled = True
            except Exception as e:
                log.warning(f"[pipeline] Lip-sync enhancement failed: {e}.")

        if lip_sync_handled:
            applied = [n for n in enhancement_ctx.applied_enhancements if n in lip_requested]
            rep["lip_sync"] = applied[-1].replace("_lipsync", "") if applied else "lip_sync_enhancement"

        # A pinned MuseTalk/LatentSync must be the engine that made the mouth.
        if pinned in ("musetalk", "latentsync") and rep["lip_sync"] != pinned:
            lip_sync_handled = False
            _degrade(
                f"lip-sync engine '{pinned}' produced no output "
                f"({_enh_error(pinned + '_lipsync')}); using the core lip-sync instead"
            )
        elif lip_requested and not lip_sync_handled:
            # Unpinned ("best available"): moving on to Diff2Lip stays inside the
            # premium set, so it is recorded but is not a strict violation.
            rep.setdefault("notes", []).append(
                "lip-sync enhancement(s) %s produced no output (%s); trying Diff2Lip"
                % (lip_requested, "; ".join(f"{n}: {_enh_error(n)}" for n in lip_requested))
            )

        # Core lip-sync: Diff2Lip, with Wav2Lip only as a recorded downgrade.
        if not lip_sync_handled:
            mode_wants_d2l = quality_mode in ("high_quality", "auto")
            want_d2l = mode_wants_d2l and torch.cuda.is_available()
            d2l_available = _diff2lip_script().exists() and (D2L_PAPER_CKPT.exists() or D2L_LEGACY_CKPT.exists())

            if want_d2l and d2l_available:
                try:
                    lip_result = run_diff2lip(fomm_frames, audio, tmp)
                    rep["lip_sync"] = "diff2lip"
                    log.info(f"[pipeline] Using original audio for final output (not 16kHz version)")
                except Exception as e:
                    _degrade(f"Diff2Lip failed ({e}); Wav2Lip used instead")
                    lip_result = _wav2lip()
            else:
                # Wav2Lip is the intended engine only for modes that do not ask
                # for Diff2Lip (e.g. real_time) and when nothing better was pinned.
                if strict or mode_wants_d2l or pinned == "diff2lip":
                    if not d2l_available:
                        why = "Diff2Lip repo or checkpoint missing"
                    elif not mode_wants_d2l:
                        why = f"quality_mode={quality_mode!r} selects Wav2Lip"
                    else:
                        why = "no CUDA device"
                    _degrade(f"Diff2Lip not used ({why}); Wav2Lip used instead")
                lip_result = _wav2lip()

    final_result: Path = lip_result

    # Mouth-artifact cleanup BEFORE face restoration, so GFPGAN does not sharpen a
    # "mouth-within-a-mouth" remnant (the lip-sync must own the mouth interior).
    try:
        if final_result.is_dir():
            import cv2
            from .enhancements.mouth_artifact_cleanup import cleanup_frame

            for fp in sorted(glob.glob(str(final_result / "*.png"))):
                img = cv2.imread(fp)
                if img is not None:
                    cv2.imwrite(fp, cleanup_frame(img))
            log.info("Applied mouth-artifact cleanup before GFPGAN")
    except Exception as e:
        log.warning("Mouth cleanup skipped: %s", e)
        rep.setdefault("notes", []).append(f"mouth cleanup skipped: {e}")

    if GFPGAN_CKPT.exists():
        final_result = enhance_with_gfpgan(final_result, tmp)
        if Path(final_result).name == "gfpgan_frames":
            rep["face_restore"] = "gfpgan"
        else:
            rep.setdefault("notes", []).append("GFPGAN checkpoint present but restoration was skipped")

    # ─────────────────────────────────────────────────────────────────────────
    # Post-processing enhancements (eye gaze, viseme, gestures — additive)
    # ─────────────────────────────────────────────────────────────────────────
    if enhancement_ctx and enabled_enhancements:
        try:
            from .enhancements import registry as enhancement_registry

            if final_result.is_dir():
                enhancement_ctx.frames_dir = final_result
                enhancement_ctx.video_path = None
            else:
                enhancement_ctx.video_path = final_result
                enhancement_ctx.frames_dir = None

            enhancement_ctx = enhancement_registry.apply_stage(
                enhancement_ctx, "post_process", enabled_enhancements
            )

            if enhancement_ctx.frames_dir and enhancement_ctx.frames_dir.exists():
                final_result = enhancement_ctx.frames_dir
            elif enhancement_ctx.video_path and enhancement_ctx.video_path.exists():
                final_result = enhancement_ctx.video_path

            if enhancement_ctx.applied_enhancements:
                log.info(f"[pipeline] Applied enhancements: {', '.join(enhancement_ctx.applied_enhancements)}")
        except Exception as e:
            log.warning(f"[pipeline] Post-processing enhancements failed: {e}. Using core result.")
            rep.setdefault("notes", []).append(f"post-processing enhancements failed: {e}")

    if enhancement_ctx:
        rep["enhancements_applied"] = list(enhancement_ctx.applied_enhancements)
        failed = {n: s for n, s in enhancement_ctx.enhancement_logs.items() if str(s).startswith("error")}
        if failed:
            rep["enhancements_failed"] = failed

    # ─────────────────────────────────────────────────────────────────────────
    # Final encode (unchanged)
    # ─────────────────────────────────────────────────────────────────────────
    out_path_abs = str(Path(out_path).resolve())
    out_path_p = Path(out_path_abs)
    out_path_p.parent.mkdir(parents=True, exist_ok=True)

    if final_result.is_file() and final_result.suffix.lower() == ".mp4":
        tmp_remux = tmp / "remux.mp4"
        log.info(f"[pipeline] Remuxing video with original audio: {final_audio}")
        # Extra kwargs only when a tier config is given (keeps the legacy call shape).
        _remux_video_with_audio(final_result, Path(final_audio), tmp_remux,
                                **({"video_args": video_args} if video_args else {}))
        shutil.copy(str(tmp_remux), out_path_abs)
    else:
        log.info(f"[pipeline] Encoding frames with original audio: {final_audio}")
        encode_mp4(final_result, final_audio, str(out_path_abs), fps=25,
                   **({"video_args": video_args} if video_args else {}))

    if not _verify_has_audio(Path(out_path_abs)):
        _degrade("final output has no audio stream")
    else:
        log.info("[pipeline] ✅ Audio stream verified in final output")

    if enhancement_ctx and enhancement_ctx.applied_enhancements:
        log.info(f"[pipeline] Enhancement summary: {enhancement_ctx.enhancement_logs}")

    return out_path_abs