"""
space_app.py — Avatar Renderer · ZeroGPU Gradio Space
=====================================================

Hugging Face Space entry point (app_file in README.md), running on ZeroGPU:

  • Text-to-speech (edge-tts): type text + pick a voice/speed/pitch and the Space
    synthesizes the audio, OR upload your own audio.
  • Lip-sync render reuses app.render.render (in-process Wav2Lip + GFPGAN, with a
    safe ffmpeg fallback) inside the @spaces.GPU allocation.
  • Optional naturalness add-ons (head motion, blink/gaze) you can toggle to
    compare more vs. less robotic results.
  • Named API endpoint (api_name="predict") for the Vercel frontend via
    @gradio/client. It is the only endpoint; the UI's own events are private.
  • The page plays the web studio's sample clips (frontend/public/showcase and
    frontend/lib/showcase.json, copied into assets/ by scripts/deploy_hf_space.py)
    and can fill the form from one of them.

Named space_app.py (not app.py) so it doesn't shadow the repo's app/ package.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import uuid
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("space_app")

import gradio as gr

from app.render import render  # lazy/heavy imports happen inside render()

# Pre-fetch Wav2Lip code + weights at startup (outside the GPU window).
try:
    from app.lipsync import ensure_setup

    ensure_setup()
except Exception:
    pass

_OUT_DIR = Path(tempfile.gettempdir()) / "zerogpu-jobs"
_OUT_DIR.mkdir(parents=True, exist_ok=True)

# GPU time asked of ZeroGPU per render. ZeroGPU weighs the requested duration
# against the visitor's remaining daily quota and gives shorter requests better
# queue priority, so ask for what this clip needs rather than a flat maximum:
# a short script then fits in the free and guest allowances several times a day.
GPU_DURATION = int(os.getenv("ZEROGPU_DURATION", "120"))          # upper bound
GPU_MIN_SECONDS = int(os.getenv("ZEROGPU_MIN_SECONDS", "40"))
GPU_BASE_SECONDS = float(os.getenv("ZEROGPU_BASE_SECONDS", "30"))  # model load + encode
GPU_SECONDS_PER_AUDIO_SECOND = float(os.getenv("ZEROGPU_SECONDS_PER_AUDIO_SECOND", "2"))

# Longest clip a free render accepts; beyond it the GPU slot would run out mid-render.
MAX_AUDIO_SECONDS = float(os.getenv("MAX_AUDIO_SECONDS", "45"))
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "1000"))


def gpu_seconds(audio_seconds: "float | None") -> int:
    """GPU seconds to request for a clip of `audio_seconds` (None = unknown → upper bound)."""
    if not audio_seconds or audio_seconds <= 0:
        return GPU_DURATION
    need = GPU_BASE_SECONDS + GPU_SECONDS_PER_AUDIO_SECOND * audio_seconds
    return int(max(GPU_MIN_SECONDS, min(GPU_DURATION, need)))


def _requested_gpu_seconds(image_path, audio_path, addons, engine, quality_mode, audio_seconds=None):
    return gpu_seconds(audio_seconds)


_ON_ZEROGPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in ("true", "1")
if _ON_ZEROGPU:
    import spaces

    def gpu(fn):
        return spaces.GPU(duration=_requested_gpu_seconds)(fn)
else:
    def gpu(fn):
        return fn


def measure_audio_seconds(path: str) -> "float | None":
    """Length of an audio file in seconds, or None when it cannot be read."""
    import shutil
    import subprocess

    if shutil.which("ffprobe"):
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip()
            if out:
                return float(out)
        except Exception:
            pass
    try:
        import soundfile

        return float(soundfile.info(path).duration)
    except Exception:
        return None


# Naturalness add-ons — (label shown in UI, enhancement id sent to backend).
# Tuple choices make the CheckboxGroup accept ids over the API too.
ADDON_CHOICES = [
    ("Head motion (breathing/sway)", "gesture_animation"),
    ("Eye blink & gaze", "eye_gaze_blink"),
    ("Emotion analysis", "emotion_expressions"),
]

# Curated edge-tts neural voices (label, voice id) across languages.
VOICE_CHOICES = [
    ("English (US) — Aria, female", "en-US-AriaNeural"),
    ("English (US) — Guy, male", "en-US-GuyNeural"),
    ("English (US) — Andrew, male", "en-US-AndrewNeural"),
    ("English (UK) — Sonia, female", "en-GB-SoniaNeural"),
    ("English (UK) — Ryan, male", "en-GB-RyanNeural"),
    ("Spanish (ES) — Elvira, female", "es-ES-ElviraNeural"),
    ("Spanish (ES) — Alvaro, male", "es-ES-AlvaroNeural"),
    ("Spanish (MX) — Jorge, male", "es-MX-JorgeNeural"),
    ("French — Denise, female", "fr-FR-DeniseNeural"),
    ("German — Katja, female", "de-DE-KatjaNeural"),
    ("Italian — Elsa, female", "it-IT-ElsaNeural"),
    ("Portuguese (BR) — Francisca, female", "pt-BR-FranciscaNeural"),
    ("Hindi — Swara, female", "hi-IN-SwaraNeural"),
    ("Chinese — Xiaoxiao, female", "zh-CN-XiaoxiaoNeural"),
    ("Japanese — Nanami, female", "ja-JP-NanamiNeural"),
    ("Arabic — Salma, female", "ar-EG-SalmaNeural"),
    ("Russian — Svetlana, female", "ru-RU-SvetlanaNeural"),
]
_DEFAULT_VOICE = "en-US-AriaNeural"


def synthesize_tts(text: str, voice: str, speed_pct: int, pitch_hz: int) -> str:
    """Convert text to an MP3 with edge-tts; returns the file path."""
    import edge_tts

    out = str(_OUT_DIR / f"tts_{uuid.uuid4()}.mp3")
    rate = f"{int(speed_pct):+d}%"
    pitch = f"{int(pitch_hz):+d}Hz"

    async def _go():
        comm = edge_tts.Communicate(text, voice or _DEFAULT_VOICE, rate=rate, pitch=pitch)
        await comm.save(out)

    asyncio.run(_go())
    log.info("TTS: %d chars, voice=%s, rate=%s, pitch=%s -> %s", len(text), voice, rate, pitch, out)
    return out


# Lip-sync engine selector. The "pipeline" engines (MuseTalk/LatentSync/Diff2Lip/
# Wav2Lip-pipeline) restore the dev-v0.1.25 high-quality path and require the full
# GPU build (external repos + weights). The in-process engines run on this Space.
METHOD_CHOICES = [
    ("Auto — best available engine", "auto"),
    ("LatentSync — premium diffusion (GPU build)", "latentsync"),
    ("MuseTalk — premium real-time (GPU build)", "musetalk"),
    ("Diff2Lip — diffusion lip-sync (GPU build)", "diff2lip"),
    ("Wav2Lip — pipeline (research license, GPU build)", "wav2lip"),
    ("Wav2Lip — full-face + GFPGAN (this Space) ⭐", "wav2lip_fast"),
    ("Wav2Lip raw — full-face, no restore (this Space)", "wav2lip_raw"),
    ("Wav2Lip band — mouth-band, anti-flicker (this Space)", "wav2lip_band"),
    ("Full-face — head motion, static bg (this Space)", "fullface"),
    ("Simple — no lip-sync", "simple"),
]


def available_methods():
    """METHOD_CHOICES this deployment can run ("auto" always). The premium pipeline
    engines need the full GPU build; listing them here would only lead to errors."""
    try:
        from app.engines import registry
    except Exception:
        return [c for c in METHOD_CHOICES if c[1] in ("auto", "simple")]
    out = []
    for label, eid in METHOD_CHOICES:
        if eid == "auto":
            out.append((label, eid))
            continue
        try:
            if registry.has(eid) and registry.get(eid).is_available():
                out.append((label, eid))
        except Exception:
            pass
    return out


def _default_method(choices) -> str:
    ids = [eid for _, eid in choices]
    return "wav2lip_fast" if "wav2lip_fast" in ids else "auto"


@gpu
def _gpu_render(image_path: str, audio_path: str, addons, engine, quality_mode, audio_seconds=None) -> str:
    """GPU-allocated render via the multi-engine orchestrator.

    `audio_seconds` is only read by the ZeroGPU duration callable."""
    from app.render import orchestrate

    engine = (engine or "auto")
    # Naturalness add-ons (head motion / blink) are delivered by the in-process
    # "fullface" engine, so route there when requested on an in-process tier.
    if addons and engine in ("auto", "wav2lip_fast"):
        engine = "fullface"

    out_path = str(_OUT_DIR / f"{uuid.uuid4()}.mp4")
    return orchestrate(
        face_image=image_path, audio=audio_path, out_path=out_path,
        quality_mode=(quality_mode or "standard"), engine=engine,
    )


def generate(image_path, audio_path, text, voice, speed, pitch, quality_mode, addons, method="auto",
             progress=gr.Progress()):
    """UI/API handler: optional TTS from text, then GPU lip-sync render.

    Audio source: if `text` is provided it is synthesized (edge-tts) and used;
    otherwise the uploaded `audio_path` is used. TTS runs outside the GPU window.
    """
    if not image_path:
        raise gr.Error("Please provide a portrait image.")

    if text and text.strip():
        if len(text.strip()) > MAX_TEXT_CHARS:
            raise gr.Error(
                f"The script is {len(text.strip())} characters long; the limit is {MAX_TEXT_CHARS}. "
                "Please shorten it or split it into several videos."
            )
        progress(0.05, desc="Creating the voice")
        try:
            audio_path = synthesize_tts(text.strip(), voice, speed or 0, pitch or 0)
        except Exception as exc:
            raise gr.Error(f"Text-to-speech failed: {exc}") from exc

    if not audio_path:
        raise gr.Error("Type some text to speak, or upload an audio file.")

    seconds = measure_audio_seconds(audio_path)
    if seconds and seconds > MAX_AUDIO_SECONDS:
        raise gr.Error(
            f"The speech is {seconds:.0f} seconds long; free renders take up to {MAX_AUDIO_SECONDS:.0f} seconds. "
            "Please use a shorter script or audio clip."
        )

    # Map any labels to ids (defensive — tuple choices already send ids).
    label_to_id = {label: eid for label, eid in ADDON_CHOICES}
    addons = [label_to_id.get(a, a) for a in (addons or [])]

    progress(0.2, desc="Waiting for a GPU")
    try:
        return _gpu_render(image_path, audio_path, addons, method or "auto", quality_mode or "standard", seconds)
    except gr.Error:
        raise  # ZeroGPU's own messages (quota left, no GPU free) are already meant for people
    except Exception as exc:
        raise gr.Error(f"Rendering failed: {exc}") from exc


WEB_STUDIO_URL = "https://avatar-renderer-mcp.vercel.app/#studio"
REPO_URL = "https://github.com/ruslanmv/avatar-renderer-mcp"

_HERE = Path(__file__).resolve().parent


def _first_existing(*paths: Path) -> "Path | None":
    return next((p for p in paths if p.exists()), None)


# Sample clips: the renders the web page shows (scripts/web_showcase.py). The deploy
# script copies them into assets/; in a checkout of the repository they come from frontend/.
_SHOWCASE_DIR = _first_existing(_HERE / "assets" / "showcase", _HERE.parent / "frontend" / "public" / "showcase")
_AVATAR_DIR = _first_existing(_HERE / "assets" / "avatars", _HERE.parent / "frontend" / "public" / "avatars")
_SHOWCASE_JSON = _first_existing(_HERE / "assets" / "showcase.json", _HERE.parent / "frontend" / "lib" / "showcase.json")

_VOICE_LABELS = {vid: label for label, vid in VOICE_CHOICES}

# Values are the tier ids the API has always taken; only the labels are new.
QUALITY_CHOICES = [
    ("Auto — let the Space choose", "auto"),
    ("Preview — fastest", "preview"),
    ("Real-time", "real_time"),
    ("Standard", "standard"),
    ("High quality — strict", "high_quality"),
    ("Premium — strict", "premium"),
    ("Cinematic — strict", "cinematic"),
]


def load_showcase() -> list:
    """Sample clips whose video and poster are present, with their local file paths."""
    if not (_SHOWCASE_DIR and _SHOWCASE_JSON):
        return []
    try:
        items = json.loads(_SHOWCASE_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    clips = []
    for item in items if isinstance(items, list) else []:
        video = _SHOWCASE_DIR / Path(str(item.get("video", ""))).name
        poster = _SHOWCASE_DIR / Path(str(item.get("poster", ""))).name
        if not (video.is_file() and poster.is_file()):
            continue
        avatar = _AVATAR_DIR / f"{item.get('avatar')}.jpg" if _AVATAR_DIR else None
        clips.append({
            **item,
            "video_path": str(video),
            "poster_path": str(poster),
            "avatar_path": str(avatar) if avatar and avatar.is_file() else None,
        })
    return clips


def clip_caption(clip: dict) -> str:
    """Label on a sample's thumbnail (the language is in the details under the player)."""
    return clip.get("title") or clip.get("language") or "Sample"


def clip_details(clip: dict) -> str:
    """What the sample in the player is, and how it was made."""
    seconds = clip.get("seconds")
    length = f" · {seconds:.0f} s" if isinstance(seconds, (int, float)) else ""
    voice = _VOICE_LABELS.get(clip.get("voice"), clip.get("voice") or "a neural voice")
    engine = f"`{clip['engine']}`" if clip.get("engine") else "lip-sync"
    restore = " with GFPGAN" if clip.get("restore") == "gfpgan" else ""
    return (
        f"**Sample — {clip.get('title', '')}** · {clip.get('language', '')}{length}\n\n"
        f"> {clip.get('script', '')}\n\n"
        f"One generated portrait and this script ({voice}), rendered by this project's {engine} "
        f"engine{restore}. Nothing filmed or retouched. Your own video will play here."
    )


_READY = "**✓ Your video is ready.** Play it above, or save it with the download button."

_LOGO = (
    '<svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">'
    '<rect width="32" height="32" rx="8" fill="#0f172a"/>'
    '<circle cx="16" cy="12.5" r="5" fill="#fff"/>'
    '<path d="M6.5 26c1.2-5 5-7.5 9.5-7.5s8.3 2.5 9.5 7.5z" fill="#818cf8"/></svg>'
)


def _hero() -> str:
    languages = len({vid.split("-")[0] for _, vid in VOICE_CHOICES})
    return f"""
<div class="ar-hero">
  <div class="ar-brand">{_LOGO}<span>Avatar Renderer</span></div>
  <h1 class="ar-title">Turn one photo into a talking video</h1>
  <p class="ar-sub">Upload a portrait, type what it should say, and get an MP4 back with lip-sync to a
  natural voice. Free on Hugging Face ZeroGPU.</p>
  <div class="ar-badges">
    <span class="ar-badge"><i class="ar-dot"></i>Free on ZeroGPU</span>
    <span class="ar-badge">🤗 Signed in? Your own daily GPU time</span>
    <span class="ar-badge">🌍 {len(VOICE_CHOICES)} voices · {languages} languages</span>
    <span class="ar-badge">⚡ API: <code>/predict</code></span>
  </div>
  <div class="ar-links">
    <a href="{WEB_STUDIO_URL}" target="_blank" rel="noopener">Guided web studio ↗</a>
    <a href="{REPO_URL}" target="_blank" rel="noopener">Source on GitHub ↗</a>
  </div>
</div>"""


def _step(mark: str, title: str, hint: str = "") -> str:
    hint_html = f"<small>{hint}</small>" if hint else ""
    return f'<div class="ar-step"><span class="n">{mark}</span><div><b>{title}</b>{hint_html}</div></div>'


def _footer() -> str:
    return f"""
<div class="ar-footer">
  <div class="ar-cols">
    <div><h4>How it works</h4><p>The script becomes speech with a neural voice (edge-tts). With the default
    engine, Wav2Lip moves the lips to it and GFPGAN restores the face, on a ZeroGPU slot sized to your clip.</p></div>
    <div><h4>Free GPU time</h4><p>Signed in to Hugging Face, renders use your own daily ZeroGPU allowance
    (PRO accounts get more). Guests share a small allowance. Clips can be up to {MAX_AUDIO_SECONDS:.0f} seconds long.</p></div>
    <div><h4>Build with it</h4><p>Call <code>/predict</code> from <code>gradio_client</code> or
    <code>@gradio/client</code> (see “Use via API” below), or use the
    <a href="{WEB_STUDIO_URL}" target="_blank" rel="noopener">guided web studio</a>.</p></div>
  </div>
  <p class="ar-fine">Only use portraits of people who agreed to it. The sample portraits are generated images,
  not photos of real people. <a href="{REPO_URL}" target="_blank" rel="noopener">Source</a> · Apache-2.0</p>
</div>"""


def build_theme() -> gr.themes.Base:
    """Slate and indigo with Inter, like the web studio; light and dark."""
    gradient = "linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%)"
    gradient_hover = "linear-gradient(135deg, #4338ca 0%, #6d28d9 100%)"
    return gr.themes.Base(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.violet,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_lg,
    ).set(
        body_background_fill="#f8fafc",
        body_background_fill_dark="#020617",
        block_background_fill="#ffffff",
        block_background_fill_dark="#0f172a",
        block_border_color="#e2e8f0",
        block_border_color_dark="#1e293b",
        block_shadow="0 1px 2px rgba(15,23,42,.04), 0 12px 32px -20px rgba(15,23,42,.25)",
        block_shadow_dark="0 1px 2px rgba(0,0,0,.5)",
        block_radius="16px",
        block_label_text_weight="600",
        block_title_text_weight="600",
        input_background_fill="#ffffff",
        input_background_fill_dark="#020617",
        border_color_primary="#e2e8f0",
        border_color_primary_dark="#1e293b",
        button_primary_background_fill=gradient,
        button_primary_background_fill_hover=gradient_hover,
        button_primary_background_fill_dark=gradient,
        button_primary_background_fill_hover_dark=gradient_hover,
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_primary_border_color="transparent",
        button_primary_border_color_dark="transparent",
        button_primary_shadow="0 10px 24px -12px rgba(79,70,229,.7)",
        button_primary_shadow_hover="0 14px 30px -12px rgba(79,70,229,.85)",
        button_large_radius="14px",
        button_large_text_weight="600",
        slider_color="#6366f1",
        slider_color_dark="#818cf8",
        loader_color="#6366f1",
        color_accent_soft="#eef2ff",
        color_accent_soft_dark="rgba(99,102,241,.18)",
    )


_CSS = """
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
.ar-hero { text-align: center; padding: 32px 12px 18px; }
.ar-brand { display: inline-flex; align-items: center; gap: 10px; padding: 5px 14px 5px 5px; border-radius: 999px;
  font-weight: 600; font-size: .95rem; color: var(--body-text-color);
  background: var(--block-background-fill); border: 1px solid var(--border-color-primary); }
.dark .ar-brand svg rect { fill: #4f46e5; }
.ar-title { max-width: 820px; margin: 18px auto 12px !important; font-size: clamp(2rem, 4.2vw, 3.1rem) !important;
  font-weight: 800 !important; letter-spacing: -.035em; line-height: 1.06 !important;
  background: linear-gradient(120deg, #0f172a 0%, #312e81 50%, #6d28d9 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent !important; }
.dark .ar-title { background-image: linear-gradient(120deg, #f8fafc 0%, #c7d2fe 55%, #ddd6fe 100%); }
.ar-sub { max-width: 640px; margin: 0 auto !important; font-size: 1.075rem; line-height: 1.6;
  color: var(--body-text-color-subdued); }
.ar-badges { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 20px; }
.ar-badge { display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px;
  font-size: .85rem; font-weight: 500; color: var(--body-text-color);
  background: var(--block-background-fill); border: 1px solid var(--border-color-primary); }
.ar-badge code { font-size: .8rem; background: none; padding: 0; }
.ar-dot { width: 8px; height: 8px; border-radius: 50%; background: #22c55e; box-shadow: 0 0 0 3px rgba(34,197,94,.2); }
.ar-links { display: flex; flex-wrap: wrap; justify-content: center; gap: 22px; margin-top: 16px;
  font-size: .92rem; font-weight: 500; }
.ar-links a, .ar-footer a { color: #4f46e5 !important; text-decoration: none !important; }
.dark .ar-links a, .dark .ar-footer a { color: #a5b4fc !important; }
.ar-step { display: flex; align-items: flex-start; gap: 11px; margin: 12px 0 0; color: var(--body-text-color); }
.ar-step b { display: block; font-size: 1rem; font-weight: 650; line-height: 26px; }
.ar-step small { display: block; margin-top: 1px; font-size: .84rem; line-height: 1.45; color: var(--body-text-color-subdued); }
.ar-step .n { flex: none; display: inline-grid; place-items: center; width: 26px; height: 26px; border-radius: 50%;
  font-size: .8rem; font-weight: 700; color: #4338ca; background: #eef2ff; border: 1px solid #c7d2fe; }
.dark .ar-step .n { color: #c7d2fe; background: rgba(99,102,241,.18); border-color: rgba(129,140,248,.35); }
#ar-generate { min-height: 56px; font-size: 1.06rem; letter-spacing: -.01em; margin-top: 6px; }
.ar-note { margin: 2px 0 0 !important; text-align: center; font-size: .84rem; color: var(--body-text-color-subdued); }
#ar-video video { max-height: 560px; background: #0f172a; }
.ar-caption { padding: 2px 4px; font-size: .92rem; }
.ar-caption blockquote { margin: 8px 0 !important; padding: 2px 12px !important; border-left: 3px solid #818cf8 !important;
  font-style: italic; color: var(--body-text-color) !important; }
#ar-gallery .grid-wrap { height: auto !important; min-height: 0 !important; max-height: none !important; }
#ar-gallery .thumbnail-item { border-radius: 12px !important; }
.ar-footer { margin-top: 30px; padding: 24px 4px 4px; border-top: 1px solid var(--border-color-primary); }
.ar-cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 24px; }
.ar-cols h4 { margin: 0 0 6px !important; font-size: .95rem; font-weight: 650; color: var(--body-text-color); }
.ar-cols p { margin: 0 !important; font-size: .88rem; line-height: 1.6; color: var(--body-text-color-subdued); }
.ar-fine { margin: 18px 0 0 !important; text-align: center; font-size: .8rem; color: var(--body-text-color-subdued); }
"""


def build_ui() -> gr.Blocks:
    clips = load_showcase()
    first = clips[0] if clips else None
    methods = available_methods()
    max_chars_hint = round(MAX_AUDIO_SECONDS * 13.5, -2)

    with gr.Blocks(title="Avatar Renderer — talking avatars, free on ZeroGPU", theme=build_theme(), css=_CSS) as demo:
        gr.HTML(_hero(), padding=False)

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=320):
                gr.HTML(_step("1", "Portrait", "A clear, front-facing photo works best. "
                                               "Only use a picture of someone who agreed to it."), padding=False)
                image = gr.Image(type="filepath", label="Portrait", show_label=False, height=300,
                                 sources=["upload", "webcam", "clipboard"])

                gr.HTML(_step("2", "Words", "Type a script for a neural voice, or upload speech."), padding=False)
                with gr.Tabs() as source_tabs:
                    with gr.Tab("Type a script", id="tts"):
                        text = gr.Textbox(
                            label="Script",
                            placeholder="Hello! I'm your AI avatar. Type anything you'd like me to say.",
                            lines=4,
                            max_lines=10,
                            max_length=MAX_TEXT_CHARS,
                            info=f"Free renders take up to {MAX_AUDIO_SECONDS:.0f} seconds of speech, "
                                 f"roughly {max_chars_hint:.0f} characters.",
                        )
                        voice = gr.Dropdown(choices=VOICE_CHOICES, value=_DEFAULT_VOICE, label="Voice")
                        with gr.Accordion("Voice settings", open=False):
                            with gr.Row():
                                speed = gr.Slider(-50, 50, value=0, step=5, label="Speed %")
                                pitch = gr.Slider(-20, 20, value=0, step=2, label="Pitch (Hz)")
                    with gr.Tab("Upload audio", id="audio"):
                        audio = gr.Audio(type="filepath", label="Speech (used when the script is empty)",
                                         sources=["upload", "microphone"], elem_id="ar-audio")

                gr.HTML(_step("3", "Options"), padding=False)
                quality = gr.Dropdown(
                    choices=QUALITY_CHOICES,
                    value="standard",
                    label="Quality",
                    info="Strict tiers stop with an explanation rather than deliver a lower-quality video.",
                )
                with gr.Accordion("Advanced: engine and motion", open=False):
                    method = gr.Dropdown(
                        choices=methods, value=_default_method(methods), label="Lip-sync engine",
                        info="Engines that run on this Space. MuseTalk, LatentSync and Diff2Lip need the full GPU build.",
                        allow_custom_value=True,  # API callers may name any engine; unavailable ones error honestly
                    )
                    addons = gr.CheckboxGroup(
                        choices=ADDON_CHOICES,
                        value=[],
                        label="Naturalness add-ons",
                        info="Subtle head motion, blinking and gaze, to look less robotic.",
                    )
                btn = gr.Button("Generate video", variant="primary", size="lg", elem_id="ar-generate")
                gr.HTML('<p class="ar-note">Free on ZeroGPU. Signed in to Hugging Face, renders use your own daily '
                        'GPU time; guests share a small allowance.</p>', padding=False)

            with gr.Column(scale=6, min_width=320):
                gr.HTML(_step("▶", "Your video"), padding=False)
                out = gr.Video(
                    value=first["video_path"] if first else None,
                    show_label=False,
                    autoplay=True,
                    elem_id="ar-video",
                )
                status = gr.Markdown(
                    clip_details(first) if first else "Your video will appear here.",
                    elem_classes=["ar-caption"],
                )
                if clips:
                    gr.HTML(_step("★", "Samples", "Pick one to watch it, then make your own from the same photo."),
                            padding=False)
                    gallery = gr.Gallery(
                        value=[(c["poster_path"], clip_caption(c)) for c in clips],
                        columns=len(clips),
                        height="auto",
                        object_fit="cover",
                        allow_preview=False,
                        show_label=False,
                        show_download_button=False,
                        show_share_button=False,
                        show_fullscreen_button=False,
                        interactive=False,
                        elem_id="ar-gallery",
                    )
                    picked = gr.State(0)
                    use_clip = gr.Button("Use this photo and script", variant="secondary",
                                         visible=bool(first and first["avatar_path"]))

        gr.HTML(_footer(), padding=False)

        btn.click(
            generate,
            inputs=[image, audio, text, voice, speed, pitch, quality, addons, method],
            outputs=out,
            api_name="predict",
        ).success(lambda: _READY, outputs=status, api_name=False)

        if clips:
            def show_clip(evt: gr.SelectData):
                clip = clips[evt.index]
                return clip["video_path"], clip_details(clip), evt.index, gr.update(visible=bool(clip["avatar_path"]))

            def fill_from_clip(index):
                clip = clips[index or 0]
                voice_id = clip.get("voice") if clip.get("voice") in _VOICE_LABELS else _DEFAULT_VOICE
                return clip["avatar_path"], clip.get("script", ""), voice_id, gr.Tabs(selected="tts")

            gallery.select(show_clip, outputs=[out, status, picked, use_clip], api_name=False)
            use_clip.click(fill_from_clip, inputs=picked, outputs=[image, text, voice, source_tabs],
                           api_name=False)

    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.queue(max_size=20).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        # Sample clips and portraits, when read from a checkout of the repository.
        allowed_paths=[str(p) for p in (_SHOWCASE_DIR, _AVATAR_DIR) if p],
    )
