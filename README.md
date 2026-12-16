<div align="center">

<img src="docs/logo.svg" alt="Avatar Renderer MCP" width="180"/>

# Avatar Renderer MCP

### Turn any photo into a talking AI avatar

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://img.shields.io/badge/tests-107%20passed-brightgreen.svg)](#testing)

**One image. One audio clip. One realistic talking video.**

[Get Started](#get-started) · [How It Works](#how-it-works) · [Use Cases](#use-cases) · [Enterprise](#enterprise-ready) · [Docs](docs/)

</div>

---

## What is Avatar Renderer MCP?

Give it a **photo** and an **audio file** — it generates a video where the person speaks naturally, with synchronized lip movements, facial expressions, eye blinks, and body language.

No 3D modeling. No motion capture. No video editing. Just AI.

<img src="assets/2026-01-01-02-22-51.png" alt="Avatar Renderer Studio" width="800"/>

---

## Examples

One still portrait and a short script each. The voice, the lip movement, the blinks and the gestures are generated — nothing was filmed. Click a picture to play the clip.

<table>
  <tr>
    <td align="center" width="25%"><a href="frontend/public/showcase/welcome.mp4"><img src="frontend/public/showcase/welcome.jpg" alt="Product welcome" width="200"/></a></td>
    <td align="center" width="25%"><a href="frontend/public/showcase/lesson.mp4"><img src="frontend/public/showcase/lesson.jpg" alt="Lesson intro" width="200"/></a></td>
    <td align="center" width="25%"><a href="frontend/public/showcase/creator.mp4"><img src="frontend/public/showcase/creator.jpg" alt="Creator update" width="200"/></a></td>
    <td align="center" width="25%"><a href="frontend/public/showcase/brand.mp4"><img src="frontend/public/showcase/brand.jpg" alt="Brand announcement" width="200"/></a></td>
  </tr>
  <tr>
    <td align="center"><b>Product welcome</b><br/>English (US) · 11 s</td>
    <td align="center"><b>Lesson intro</b><br/>English (UK) · 11 s</td>
    <td align="center"><b>Creator update</b><br/>Spanish · 11 s</td>
    <td align="center"><b>Brand announcement</b><br/>German · 13 s</td>
  </tr>
</table>

Rendered by this repository's live engine (`wav2lip_stream` with GFPGAN mouth restoration) on a CPU. The portraits are generated images, not real people. The same clips play with sound on the [web page](https://avatar-renderer-mcp.vercel.app/); to render them again, run `make web-showcase`.

---

## Why Avatar Renderer MCP?

| | Traditional Video | Stock Avatars | **Avatar Renderer MCP** |
|---|---|---|---|
| **Setup time** | Hours/days | Minutes | Seconds |
| **Cost per video** | $50-500+ | $5-20 | Near zero |
| **Custom faces** | Requires actors | Generic | Any photo |
| **Languages** | Re-record | Limited | 23 languages built-in |
| **Expressions** | Manual | Robotic | AI-driven emotions |
| **Scale** | 1 at a time | Limited | Batch + queue, GPU-bound |

---

## Use Cases

**Content Creators** — Generate YouTube explainers, course lectures, and social media content using your own face without sitting in front of a camera.

**Enterprise & Marketing** — Produce multilingual product demos, training videos, and internal communications at scale. One photo, unlimited videos.

**News & Broadcasting** — Power virtual anchors and live news presenters with low-latency real-time rendering.

**Education** — Create personalized tutoring avatars that explain concepts in any of 23 supported languages.

**Customer Experience** — Build interactive AI assistants and chatbots with a human face for customer support, onboarding, and engagement.

**Game & Entertainment** — Animate NPCs, virtual influencers, and digital humans for games, VR, and immersive experiences.

---

## How It Works

<img src="docs/architecture.svg" alt="Pipeline Architecture" width="900"/>

Three simple steps:

1. **Upload** a portrait photo (any face, any angle)
2. **Provide** audio — record your own, type text for AI speech, or upload a file
3. **Render** — the AI handles lip-sync, expressions, eye movement, and body language

The system automatically picks the best rendering pipeline for your hardware and use case.

---

## Two Rendering Modes

| | Real-Time | High-Quality |
|---|---|---|
| **Speed** | Under 3 seconds | 10-30 seconds |
| **Best for** | Live streaming, chatbots | YouTube, marketing, courses |
| **GPU required** | No (CPU works) | Yes |
| **Output quality** | Great | Cinema-grade |

The **Auto** mode (default) picks the right one for you.

---

## Generation Methods

Pick a lip-sync engine per request (or `auto`); strict tiers never silently downgrade.

- **In-process (ZeroGPU / CPU)** — run on the preview Space:
  - `simple` — static portrait + audio (no lip-sync; preview only)
  - `wav2lip_fast` — Wav2Lip mouth blended into the portrait + per-frame GFPGAN; default for `standard`/`high_quality`
  - `wav2lip_raw` — Wav2Lip mouth blended into the portrait, without restoration
  - `wav2lip_band` — mouth region composited on a GFPGAN'd static base (anti-flicker)
  - `fullface` — adds subtle head motion + blink (static background)
- **Premium pipeline (GPU build / Colab)** — diffusion / latent lip-sync:
  `diff2lip`, `musetalk`, `latentsync`. Run them on a real GPU with the notebook below.

### Premium engines (MuseTalk · LatentSync · Diff2Lip) on a Colab GPU

[![Open premium notebook In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ruslanmv/avatar-renderer-mcp/blob/main/demo_colab_premium.ipynb)
&nbsp;`demo_colab_premium.ipynb`

The premium engines can't run on the ZeroGPU Space (it only GPU-accelerates
in-process code; these run as subprocesses needing their own repos + weights).
The notebook installs MuseTalk/Diff2Lip/FOMM (+ optional LatentSync) and renders
through the same `orchestrate()` engine selector used in production. **Free T4**
runs MuseTalk + Diff2Lip + Wav2Lip; **LatentSync** needs an A100/L4 (Colab Pro).
See [`COLAB_SETUP.md`](COLAB_SETUP.md).

> **Status:** `diff2lip`/`musetalk` now run end-to-end on a Colab T4 (FOMM motion →
> lip-sync → GFPGAN, no crashes); their mouth-motion compositing is still being
> finished. The Wav2Lip-family engines are the recommended, verified path today.

---

## Live avatar — talk to it (new in 0.2.0)

A conversation mode next to the offline renderer: you speak, the avatar listens,
answers in a voice with moving lips, and can be interrupted.

```bash
pip install -r requirements-live.txt
python -m app.live.server --port 8765      # open http://127.0.0.1:8765/live
python scripts/live_demo.py                # or record one conversation turn to an mp4
python scripts/edge_lab.py                 # measure mouth edges: engines and recordings side by side
```

Turn-taking with barge-in, sentence-by-sentence replies, head motion and
expression that follow what each sentence says, breathing, blinks, and per-turn
latency figures are in. The mouth is still the Wav2Lip model, with an optional
restoration pass for crisp lips (`LIVE_RESTORE`, real time only on a GPU);
SoulX-FlashHead and Ditto are being compared on a GPU before one of them
becomes the live engine. Design, measurements and limits:
[`docs/LIVE_AVATAR.md`](docs/LIVE_AVATAR.md).

---

## 10 Enhancement Modules

<img src="docs/enhancements-banner.svg" alt="Enhancement Modules" width="800"/>

What makes avatars look **alive** instead of robotic:

| Enhancement | What it does | Needs setup? |
|---|---|---|
| **Emotion Detection** | Reads audio tone to drive happy, sad, surprised expressions | No |
| **Eye Gaze & Blink** | Natural blink patterns and subtle eye movements | No |
| **Body Gestures** | Breathing, shoulder sway, and speech-synced motion | No |
| **MuseTalk Lip-Sync** | Next-gen lip-sync at 30+ FPS | Model download |
| **LivePortrait** | Fine-grained expression control | Model download |
| **LatentSync** | Sharper lip movements via latent-space AI | Model download |
| **Hallo3 Cinematic** | Hollywood-quality rendering (CVPR 2025) | Model download |
| **CosyVoice TTS** | Emotion-matching voice synthesis in 23 languages | Server setup |
| **Viseme Guided** | Phonetically accurate mouth shapes | Data input |
| **3D Gaussian Splatting** | Next-gen 3D avatar rendering | Model download |

The first three work **immediately** with zero configuration.

---

## Get Started

> **UI note:** Use `make launch` for the supported local interface. The legacy Tk desktop GUI is deprecated and kept only for low-level debugging.

### Option A: One-Command Install

```bash
git clone https://github.com/ruslanmv/avatar-renderer-mcp.git
cd avatar-renderer-mcp
make install
```

`make install` no longer installs PyAudio by default, so macOS users do not need
PortAudio headers just to set up the renderer. If you want the optional local
audio playback backend used by the TTS test GUI, install PortAudio first
(`brew install portaudio`) and then install PyAudio in the virtual environment.

### Option B: Modern Web Launcher

```bash
make launch
```

Opens the supported browser-based studio with text-to-speech, avatar selection, and one-click rendering. This is the only supported local UI. The old Tk desktop GUI is deprecated because it uses an outdated design and is unstable on WSL/X11.

### Option C: API Server

```bash
make run
```

Starts a REST API at `http://localhost:8080`. Send a photo and audio, get a video back.

```bash
curl -X POST http://localhost:8080/render \
  -H 'Content-Type: application/json' \
  -d '{"avatarPath": "photo.png", "audioPath": "speech.wav"}'
```

### Option D: AI Agent Integration (MCP)

Built-in [Model Context Protocol](https://modelcontextprotocol.io/) support. AI agents can call the `render_avatar` tool directly:

```bash
make run-stdio
```

---

## Built-in Text-to-Speech

Don't have audio? Just type text. The built-in Chatterbox TTS engine generates natural speech in **23 languages**:

Arabic, Chinese, Danish, Dutch, English, Finnish, French, German, Greek, Hebrew, Hindi, Italian, Japanese, Korean, Malay, Norwegian, Polish, Portuguese, Russian, Spanish, Swedish, Swahili, Turkish

Choose from multiple voice profiles (female, male, neutral) with adjustable speed and tone.

---

## Enterprise Ready

Built for production from day one:

- **Docker** — GPU-ready container with CUDA 12.4
- **Kubernetes** — Helm charts and manifests included
- **Auto-Scaling** — KEDA-based scaling on demand
- **Distributed Processing** — Celery task queue with Redis/RabbitMQ
- **Cloud Storage** — S3/COS integration for output delivery
- **Health Monitoring** — Prometheus metrics and structured logging
- **CI/CD** — GitHub Actions with 107 automated tests

```bash
# Docker
docker run --gpus all -p 8080:8080 avatar-renderer:latest

# Kubernetes
helm upgrade --install avatar-renderer ./charts/avatar-renderer
```

---

## Frontend

A **Next.js** page is included: the examples above, a three-step form to make your own video, and nothing to install for the visitor.

```bash
cd frontend && npm install && npm run dev
```

Deploy `frontend/` to **Vercel**; rendering stays on the Hugging Face Space or your own GPU backend. Details in [frontend/README.md](frontend/README.md).

---

## Performance

Figures below are **targets on a modern data-center GPU** (e.g. NVIDIA T4 / A10G)
for short clips; actual latency and throughput depend on clip length, resolution,
enabled enhancements, and hardware. Run `python scripts/benchmark.py` to measure
your own environment.

| Metric | Target (GPU) |
|---|---|
| Rendering latency (real-time mode) | ~1–3 s for short clips |
| Rendering latency (high-quality) | ~10–30 s |
| Throughput | Tens of videos/hour per GPU (clip-length dependent) |
| Supported languages | 23 |
| Enhancement modules | 10 |

---

## Documentation

| Document | Description |
|---|---|
| [LIVE_AVATAR.md](docs/LIVE_AVATAR.md) | Live conversation mode — design, how to run it, measured latency, what is missing |
| [ENHANCEMENTS.md](docs/ENHANCEMENTS.md) | All 10 enhancement modules — usage, API, and custom extensions |
| [QUALITY_MODES.md](docs/QUALITY_MODES.md) | Rendering modes comparison and configuration |
| [SETUP_GUIDE.md](docs/SETUP_GUIDE.md) | Detailed installation and setup instructions |
| [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Common issues and solutions |
| [AVATAR_IMPROVEMENTS_ANALYSIS.md](docs/AVATAR_IMPROVEMENTS_ANALYSIS.md) | Technical research and architecture decisions |

---

## Testing

```bash
# Full test suite
make test

# Quick enhancement tests (no GPU needed, runs in <1s)
python -m pytest tests/test_enhancements.py -v
```

The full suite (107 tests) runs in CI on every push — no GPU or model downloads required.

---

## Roadmap

- [x] 10 enhancement modules for lifelike avatars
- [x] 23-language text-to-speech
- [x] Desktop app with visual studio
- [x] CI/CD with automated testing
- [ ] WebRTC real-time streaming
- [ ] Multi-GPU distributed rendering
- [ ] 3D Gaussian Splatting production pipeline

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes and run `make test`
4. Open a Pull Request

---

## License

[Apache License 2.0](LICENSE) — free for personal and commercial use.

---

## Author

**Ruslan Magana Vsevolodovna**

[Website](https://ruslanmv.com) · [GitHub](https://github.com/ruslanmv) · [Email](mailto:contact@ruslanmv.com)

---

## Acknowledgments

Built on the shoulders of outstanding open-source research:

[FOMM](https://github.com/AliaksandrSiarohin/first-order-model) · [SadTalker](https://github.com/OpenTalker/SadTalker) · [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) · [Diff2Lip](https://github.com/soumik-kanad/diff2lip) · [GFPGAN](https://github.com/TencentARC/GFPGAN) · [LivePortrait](https://github.com/KwaiVGI/LivePortrait) · [MuseTalk](https://github.com/TMElyralab/MuseTalk) · [LatentSync](https://github.com/bytedance/LatentSync) · [Hallo3](https://github.com/fudan-generative-vision/hallo3) · [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) · [Audio2Face](https://github.com/NVIDIA/Audio2Face-3D)

---

<div align="center">
  <strong>Made with care by <a href="https://ruslanmv.com">Ruslan Magana Vsevolodovna</a></strong>
  <br><br>
  <sub>One photo. One voice. Infinite possibilities.</sub>
</div>
