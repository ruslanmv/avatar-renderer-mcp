# Testing the engines on a Colab GPU

## On-demand CLI

Use this optional path for one test from a Linux or macOS checkout. Claude Code
can run the commands below from the repository root. No public endpoint or
notebook server is required. Install [uv](https://docs.astral.sh/uv/) for automatic
CLI provisioning with uvx, or install `google-colab-cli==0.8.1` in an isolated
environment. An installed `colab` takes precedence.

1. Run `python scripts/colab_on_demand.py status`. This checks account access
   without provisioning a VM. If it succeeds, skip login.
2. For first login run `python scripts/colab_on_demand.py connect` in a private
   interactive terminal on the same host. Open Google's link and enter the
   one-time code only in that terminal. The CLI needs a secure OS keyring to
   reuse this grant. A second account check verifies reuse. Do not send codes
   or tokens to Claude, paste them in chat or commit credentials.
3. For headless environments with preconfigured Google Application Default
   Credentials use `python scripts/colab_on_demand.py --adc status` and add
   `--adc` before each subcommand. See the [official CLI scopes](https://github.com/googlecolab/google-colab-cli#global-options).
   Without a secure login path continue local tests and report GPU blocked.

Only run the following commands when GPU costs and the workload are authorized.
[Colab rules](https://research.google.com/colaboratory/faq.html) prohibit deepfake
creation on managed runtimes and further restrict remote operation on free
runtimes. Use a self-managed environment for unsupported workloads.

```bash
# Optional CUDA check. This allocates its own T4 and does no rendering.
python scripts/colab_on_demand.py smoke

# One eligible offline test. Use a pushed HEAD, PNG and PCM WAV.
python scripts/colab_on_demand.py render --engine musetalk \
  --image character.png --audio test.wav --out output/test.mp4
```

Each job uses a fresh named T4. Render checks CUDA, uploads only the specified
media, fetches the exact pushed HEAD from ruslanmv/avatar-renderer-mcp, runs
the existing setup and strict high_quality render, verifies both streams with
FFmpeg, downloads the MP4 and attempts teardown even on errors. Local changes
to the renderer are excluded. The local connector and worker script run as
checked out. Review both before use. Engine choices are musetalk, diff2lip
and latentsync. Setup downloads core weights each time and may take minutes.
GPU availability, memory and model access are not guaranteed.

After a forced interruption or cleanup warning, check `colab sessions` and
run `colab stop -s NAME` for the printed session only, or use Google's runtime
manager. Keep authentication consistent with the original command. A missing
account, blocked network or failed render is not a successful GPU test.

## Temporary job server

This repo can be tested on a **real GPU** from your local Claude Code session by
turning a Colab GPU runtime into a small, **token-authenticated, allowlisted**
HTTP job server reachable over a Cloudflare quick tunnel. No SSH, no arbitrary
shell — Colab is used as intended (notebook-driven compute), and Claude Code
calls the API with `curl`.

> Why not run the premium engines on the HF ZeroGPU Space? ZeroGPU only
> GPU-accelerates in-process code inside `@spaces.GPU`. MuseTalk/LatentSync/Diff2Lip
> run as subprocesses needing their own repos + multi-GB weights, so they can't use
> that allocation. A persistent Colab GPU runs them natively.

## Architecture

```
Local machine                         Google Colab GPU runtime
┌────────────────────┐                ┌───────────────────────────────────────┐
│ Claude Code        │                │ FastAPI job server (colab/colab_gpu_   │
│  • edits repo      │   HTTPS+token  │ server.py), allowlisted endpoints:     │
│  • commits/pushes  │ ─────────────► │   /git/pull  /setup  /gpu/check        │
│  • curl client     │                │   /engines   /render/sample            │
│ scripts/claude_    │ ◄───────────── │   /jobs/{id} /artifact/{name} /logs    │
│  colab_client.sh   │   JSON / mp4   │                                        │
└────────────────────┘                │ render_one.py → app.render.orchestrate │
        ▲                             │ (same engine registry as production)   │
        │ public URL + token          │ scripts/colab_gpu_setup.sh installs     │
        │                             │ engine repos + weights                 │
   Cloudflare Quick Tunnel  ◄─────────┤ uvicorn :8080                          │
   (trycloudflare.com)                └───────────────────────────────────────┘
```

## Components (in this repo)

| File | Role |
|---|---|
| `colab/Avatar_Renderer_GPU_Server.ipynb` | Launcher: GPU check, clone, install, **token**, start server + tunnel, print URL |
| `colab/colab_gpu_server.py` | FastAPI server — auth, background jobs, allowlisted endpoints, artifact download |
| `colab/render_one.py` | Fixed-argv render CLI the server calls → `orchestrate()` (no shell) |
| `scripts/colab_gpu_setup.sh` | Clones engine repos + downloads weights (reuses `download_enhancements.sh`) |
| `scripts/claude_colab_client.sh` | Local `curl` client (`GET`/`POST`/`DOWNLOAD`/`wait`) |

## Endpoints (all require `X-Colab-Token`, except `/ping`)

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/ping` | — | liveness (no auth) |
| GET | `/health` | — | GPU/VRAM/torch/repo summary |
| GET | `/engines` | — | registry: availability + commercial license |
| POST | `/git/pull` | `{branch}` | `{job_id}` |
| POST | `/gpu/check` | — | `{job_id}` (nvidia-smi + torch) |
| POST | `/setup` | `{engines:[…], core_weights}` | `{job_id}` |
| POST | `/render/sample` | `{engine,quality_mode,text\|audio_path,use_sample,…}` | `{job_id, expected_artifact}` |
| POST | `/bakeoff/run` | `{candidate,portrait\|image_path,clip_id,text\|audio_path,…}` | `{job_id, expected_artifact, expected_result}` |
| POST | `/upload` (multipart) | `file=@…` | `{name}` (saved to INPUT_DIR) |
| GET | `/jobs/{id}` | — | status, returncode, **log tail**, artifact url |
| GET | `/artifact/{name}` | — | the rendered `.mp4` |
| GET | `/logs/{name}` | — | tail of a log file |

Background-job model: long actions (`/setup`, `/render/sample`) return a `job_id`
immediately; poll `/jobs/{id}` (or use the client's `wait`) so the tunnel never
times out.

## Workflow loop

1. Claude Code edits code locally, commits, pushes the branch.
2. You open `colab/Avatar_Renderer_GPU_Server.ipynb` in Colab (GPU runtime).
3. The notebook prints `PUBLIC_URL` + `TOKEN` and the two `export` lines.
4. Paste the exports into the terminal where Claude Code runs.
5. Claude Code drives the server:
   ```bash
   scripts/claude_colab_client.sh GET  /health
   scripts/claude_colab_client.sh POST /git/pull '{"branch":"claude/project-review-9nn71"}'
   scripts/claude_colab_client.sh POST /setup    '{"engines":["musetalk","diff2lip"]}'
   scripts/claude_colab_client.sh GET  /engines              # confirm available:true
   JID=$(scripts/claude_colab_client.sh POST /render/sample \
     '{"engine":"musetalk","quality_mode":"high_quality","text":"Hello from Colab GPU"}' \
     | python3 -c 'import sys,json;print(json.load(sys.stdin)["job_id"])')
   scripts/claude_colab_client.sh wait $JID
   scripts/claude_colab_client.sh DOWNLOAD /artifact/<name> /tmp/out.mp4
   ```
6. Claude Code reads `/jobs/{id}` logs, fixes the code, repeats.
7. Stop the notebook's last cell (or disconnect the runtime) when done.

## Engine bake-off (new-engine candidates vs. what ships today)

`scripts/bakeoff.py` renders a fixed test set — three bundled portraits × three
clips (one window, a bilabial-heavy sentence, a ~60 s paragraph) — with each
candidate on the Colab GPU and writes `bakeoff_out/report.md` plus every video.
It only calls the allowlisted endpoints and needs no ML dependencies locally.

```bash
# first run: pull the branch, install the candidates
# (EchoMimicV3-Flash ~25 GB, SoulX-FlashHead Lite ~8 GB, Ditto ~2.3 GB of weights)
python scripts/bakeoff.py --branch <branch> --setup
# only the two streaming candidates for the live avatar, against today's default
python scripts/bakeoff.py --branch <branch> --setup --candidates flashhead_lite,ditto,engine:wav2lip_fast
# add the Apache-2.0 FlashHead variant (6.5 GB more)
python scripts/bakeoff.py --setup --candidates flashhead_lite,flashhead_pro,ditto
# resume / re-run (finished pairs are skipped; --force re-renders)
python scripts/bakeoff.py
# quick smoke test
python scripts/bakeoff.py --portraits professional.png --clips short
```

After a `/git/pull` that changes `colab/colab_gpu_server.py`, **restart the
notebook's server cell** — uvicorn does not reload, so new endpoints such as
`/bakeoff/run` only exist after a restart.

| Candidate | What runs |
|---|---|
| `echomimic3_flash` | EchoMimicV3-Flash via its own `infer_flash.py` (`colab/bakeoff_run.py`), in a separate venv under `external_deps/echomimic_v3/.venv` |
| `flashhead_lite` | SoulX-FlashHead 1.3B, Lite weights, via its own `generate_video.py` (`--audio_encode_mode stream`), venv under `external_deps/SoulX-FlashHead/.venv`. Output is always 512×512. **Research / non-commercial** (LTX-Video 0.9 VAE) |
| `flashhead_pro` | the same with the Pro weights and the Wan 2.1 VAE — the Apache-2.0 variant. Opt-in (`--candidates …,flashhead_pro`) |
| `ditto` | Ditto via its own `inference.py`, PyTorch backend, venv under `external_deps/ditto-talkinghead/.venv`. Keeps the portrait's resolution. Code Apache-2.0; the bundled InsightFace detectors are **non-commercial** |
| `engine:<name>` | a production engine through `render_one.py` → `orchestrate()` (strict tier by default, so a pipeline engine that cannot run fails instead of being replaced) |

Every candidate is measured the same way: wall time, peak GPU memory
(`nvidia-smi`, 0.5 s poll) and the model-free metrics in
`colab/bakeoff_metrics.py` (upper-face motion, lip↔audio correlation, sharpness,
identity drift, seam jumps). The metrics are proxies — the videos decide.

Known limits of the EchoMimicV3 run: the upstream script renders one window of
≤81 frames (3.24 s) and reloads all weights per process, so longer clips are
rendered as consecutive independent windows and the reported time is an upper
bound for a warm worker. `seam_jump_ratio` shows how visible those window
boundaries are.

SoulX-FlashHead and Ditto are the **streaming** candidates for the live avatar
(`docs/LIVE_AVATAR.md`): they generate head motion, blinks and expression
themselves, in chunks of about a second (FlashHead) or 0.2 s (Ditto). The
bake-off runs them offline to judge the picture first. Known limits of these runs:

- FlashHead loads and compiles its model in every process, so a short clip
  mostly measures start-up; its script also exits 0 when its own ffmpeg step
  fails, which the runner reports as a failure instead of trusting the exit code.
- Ditto runs on its PyTorch backend (upstream's TensorRT engines need TensorRT
  8.6 and an Ampere+ GPU), which is slower than the numbers upstream publishes.
  Its config file is a pickle from the model repo, loaded by upstream code on
  the Colab VM.
- Neither setup has been run yet: the install steps follow the upstream sources
  and requirement files, and the first `/setup` on a real Colab session is the
  test. The setup log prints `[OK]` / `[FAIL]` per step, including an import
  smoke test.
- The report ends with a **Licences** section: a candidate can look best and
  still not be usable in a product.

## Security model

1. **No SSH. No arbitrary-shell endpoint.** Only the allowlisted actions above.
2. Every request requires `X-Colab-Token` (constant-time compared).
3. The token is **regenerated every session** (`secrets.token_urlsafe(32)`).
4. `engine` / `quality_mode` are validated against allowlists; the render argv is
   built by the server (never from caller-supplied shell).
5. File access is restricted to `INPUT_DIR` / `ARTIFACT_DIR` with name sanitization
   (no path traversal).
6. Keep the tunnel URL private; quick tunnels are for short testing only.
7. Stop the tunnel + server (or disconnect) after the session.

## VRAM guide

| GPU | Engines |
|---|---|
| **T4** (free, 16 GB) | `simple`, `wav2lip_fast`, `wav2lip_raw`, `wav2lip_band`, `fullface`, `diff2lip`, **`musetalk`** |
| **A100 / L4** (Pro) | all of the above **+ `latentsync`** |
| **bake-off: `flashhead_lite` / `flashhead_pro`** | upstream gives speed (Lite: 96 fps on an RTX 4090) but no memory figure; community reports are around 5–6 GB for Lite. A T4 should fit; unverified |
| **bake-off: `ditto`** | about 3 GB reported; a T4 should be enough. Unverified here |
| **bake-off: `echomimic3_flash`** | upstream states 12 GB minimum; an independent benchmark measured a 33.7 GB peak at 768 px on an L40S — so a T4 run is untested (try `--size 512`) and L4/A100 is the safe choice |
