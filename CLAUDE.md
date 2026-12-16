# Avatar Renderer MCP — project instructions

Photo + audio → talking-avatar video. Multi-engine lip-sync with a strict
production contract.

## Architecture (engine selection)

- `app/engines.py` — engine registry (`registry`) with availability + capability probes.
- `app/compliance.py` — per-engine license guard (`assert_engine_allowed`, `is_commercial_safe`).
- `app/render.py` — `orchestrate(face_image, audio, out_path, quality_mode, engine, commercial)`
  is the production entry point: `select_engine` → run → soft fallback (non-strict) → quality gate.
  `render_method(method, …)` runs a specific method (bake-off / UI selector).
- `app/lipsync.py` — in-process Wav2Lip. The model gets a tight face crop
  (`_model_crop_box`) and only its mouth region is blended back through a feathered
  mask (`_mouth_blend_mask`); everything else stays the source pixels. `full_face=True`
  (default) runs GFPGAN on every frame; `full_face=False` composites the mouth onto a
  static GFPGAN'd base (anti-flicker).
- `app/modes.py` — quality tiers. **Strict tiers** (`high_quality`/`premium`/`cinematic`)
  must NEVER silently downgrade — they raise instead.

In-process engines (run on ZeroGPU/CPU): `simple`, `wav2lip_fast`, `wav2lip_raw`,
`wav2lip_band`, `fullface`. Pipeline engines (need repos + weights + GPU):
`diff2lip`, `musetalk`, `latentsync`, `wav2lip`.

## Live avatar (`app/live/`, since 0.2.0)

Conversation mode: microphone in, talking avatar out. See `docs/LIVE_AVATAR.md`.

- `contract.py` — live engine contract (`feed` = model, ahead of playback; `present` =
  display clock) and `live_registry`. Built in: `wav2lip_stream`. `flashhead` and `ditto`
  are registered but unavailable until the bake-off picks one.
- `session.py` — `LiveSession.step(mic)`: turn detection → ASR → LLM → TTS → engine, with
  barge-in and a playout buffer. The microphone is the clock; tests run it with
  `threaded=False` and fake providers (`tests/test_live.py`).
- `direction.py` — per sentence, what the words call for (tone tag from the LLM or rules;
  nod / shake / beat / question cues timed from TTS word boundaries). Engine-neutral: passed
  to `feed(direction=)` and `perform()`. Motion must come from here, not from timers.
- `presence.py` (posture, breathing, painted blinks, gaze, tone), `turn.py` (end of turn), `providers.py`
  (faster-whisper, Claude, edge-tts), `server.py` (`/live` page + `/live/ws`).
- Run: `python -m app.live.server`, or `LIVE_ENABLED=1` to mount it in `app/api.py`.
  Demo recording: `python scripts/live_demo.py`. Extra packages: `requirements-live.txt`.
- Mouth restoration (`restore=off|auto|gfpgan`, env `LIVE_RESTORE`, default `auto` = only on CUDA):
  GFPGAN redraws the composed mouth; only where the mouth step changed the photo is kept. About
  1 s/frame on CPU, so on CPU it is for recordings and the lab, not for conversation.
- Edge bench: `python scripts/edge_lab.py --clip name=live:<engine>?opt=val --clip name=video:<file>`
  (also `offline:<method>`) → `output/edge_lab/report.md` + `crops.png`. Use it before and after any
  change to compositing; judge edges by its numbers and close-ups, not by eye on a full frame.
- Measuring a conversation (handoff Phase 0, `docs/LIVE_AVATAR.md` → *Measuring a conversation*):
  `fixtures.py` (fixed turns `natural15`, `long60`, `listen_only`, `barge_in`; audio frozen under
  `output/fixtures` by `python -m app.live.fixtures`, checksums recorded per run),
  `LiveSession(trace=True)` + `trace.py` (`scripts/live_demo.py --fixture <name> --trace-dir <dir>` →
  `user.wav`, `avatar.wav`, `timeline.jsonl`, `run.json` with the latency summary), `qa.py`
  (lips against the avatar's own audio, mouth at rest while the user talks, head/torso/joint motion;
  run by the edge lab with `video:<file>?trace=<dir>` and by the bake-off as `conversation`).
  Who speaks comes from the audio, not from the mouth. A metric that cannot be measured is `null`
  with a reason — never 0 or "pass"; the body check passes only on joints from a pose model
  (`POSE_LANDMARKER_TASK`), never on warp amplitude.
- Frame contract: `feed()` must return exactly one frame per 40 ms of audio, numbered from 0, one
  size. The session reports anything else as an `error` event; do not pad, trim or renumber.
- A provider or engine that fails is reported as an `error` event — same honesty rule as
  the strict tiers; do not swap in a stand-in silently.

## Rules

- Premium/strict tiers must not fall back to `simple`/Wav2Lip silently. Keep the
  honest-error behavior.
- Don't commit secrets/tokens. Don't push to branches other than the one assigned.
- Run tests with coverage opts off if needed: `python -m pytest tests/ -q -o addopts=""`.

## GPU testing via the temporary Colab server

Local CUDA is usually unavailable here. To validate engines on a real GPU, use the
**temporary Colab GPU job server** (see `docs/COLAB_GPU_TESTING.md`). When these env
vars are present, prefer it over assuming local GPU:

- `COLAB_GPU_URL` — the trycloudflare/ngrok URL printed by the Colab notebook
- `COLAB_GPU_TOKEN` — the per-session secret

Allowlisted client commands (never request arbitrary shell from the server):

```bash
scripts/claude_colab_client.sh GET  /health
scripts/claude_colab_client.sh GET  /engines
scripts/claude_colab_client.sh POST /git/pull      '{"branch":"<branch>"}'
scripts/claude_colab_client.sh POST /setup         '{"engines":["musetalk","diff2lip"]}'
scripts/claude_colab_client.sh POST /render/sample '{"engine":"musetalk","quality_mode":"high_quality","text":"Hi"}'
scripts/claude_colab_client.sh wait <job_id>
scripts/claude_colab_client.sh DOWNLOAD /artifact/<name> /tmp/out.mp4
```

Engine bake-off (same allowlisted endpoints, plus `POST /bakeoff/run`; see
`docs/COLAB_GPU_TESTING.md`): `python scripts/bakeoff.py --branch <branch> --setup`
renders the fixed test set with EchoMimicV3-Flash, SoulX-FlashHead Lite, Ditto and the
current engines and writes `bakeoff_out/report.md` (`flashhead_pro` is opt-in via
`--candidates`). Setup names: `echomimic3`, `flashhead`, `flashhead_pro`, `ditto`. Restart the notebook's server cell after pulling
a change to `colab/colab_gpu_server.py`.

Typical loop: edit → commit/push branch → `/git/pull` → `/setup` (once) →
`/render/sample` → `wait` → `/artifact` → inspect → fix. If an engine errors,
read `/jobs/<id>` log and run `/setup` for it; do not downgrade the tier to hide it.
