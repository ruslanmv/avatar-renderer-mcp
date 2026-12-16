# Claude Code handoff: efficient, high-quality face + upper-body avatars

**Status:** implementation specification, not implemented or benchmarked by the author of this handoff.  
**Reviewed baseline:** `dev-v0.2.0`, commit `0202d8f7aa59d6c88d30e169f366be505cb3f548`.  
**Priority:** realistic human presence AND low compute/latency; body quality is a first-class requirement, not an optional cosmetic enhancement.

## 1. Product decision

Build a believable waist-up conversational digital human: natural face, jaw, eyes, neck, shoulders, chest and, when visible, arms/hands. It must listen, think, speak, pause and accept interruptions without becoming a statue. Prefer restrained, meaningful motion over constant movement. Keep the person's identity, glasses, clothing and fixed-camera background stable. Do not promise whole-body walking or unseen hands from a tight headshot.

Keep MCP, REST, existing UI, offline interfaces, ASR/LLM/TTS providers, turn-taking, `LiveSession`, `StreamSession`, performance direction and the existing Colab job server. Do not rewrite the platform or train a foundation model. The current Wav2Lip renderer is a research/legacy baseline; do not make further pixel-warp or GFPGAN tuning the primary development strategy.

Support two explicit input modes:
- **Photo:** one image + supplied audio, no external driving video. Target shoulders/chest when visible, waist-up gestures only with appropriate source framing and a capable backend. Head-only models may be useful baselines, not a successful body result.
- **Video reference (optional, recommended for live high realism):** consented footage of the same person, preferably 30–90 s waist-up in a fixed camera, natural idle/listening and speech gestures. Use the existing real body movement, with a lightweight audio-driven facial renderer. This is a different product capability, not a hidden fallback for a photo request.

Do NOT require a large multi-stage diffusion stack for normal operation. Prefer a single compact warm neural renderer, or a cached reference-video/body-motion approach with a single lightweight face pass. Expensive diffusion is an offline quality reference or explicitly selected offline tier, not the live default. No mandatory high-end multi-GPU system or per-frame face restoration.

## 2. Evidence and limits

Reviewed user-provided `demo.mp4` (14.88 s, 768×768, 25 FPS) and `demo_v4.mp4` (14.00 s, 768×768, 25 FPS; 350 frames). New clip shows better mouth detail, more head movement and small shoulder movement, but body remains visibly rigid and coupled to head shifts. Limited jaw/cheek articulation, unnatural mouth interior/teeth, restrained expression and lack of independent shoulder/torso gestures remain. No hands are adequately visible in the tight source portrait; do not claim hand quality from this clip. Optical-flow displacement is not anatomical motion.

The repository's [live design and measurements](LIVE_AVATAR.md) report, for the development CPU, not independently reproduced here:

| Metric | First demo | v3 | v4 | Generated reference |
|---|---:|---:|---:|---:|
| Lip edge (relative detail) | 0.43 | 0.71 | 0.76 | 0.95 |
| Chin detail | 0.26 | 0.70 | 0.69 | 0.90 |
| Patch ratio | 0.58 | 0.88 | 0.88 | 0.75 |
| Engine ms/frame | — | 30 | 1048 | — |

The 35× CPU cost of v4 over v3 buys modest edge improvement (0.05); at 25 FPS the frame budget is 40 ms. The docs also report about 3.0–3.4 s from question end to first reply on CPU with a scripted LLM; GPU performance and real LLM end-to-end behavior are unverified. These are measurements from the docs, not a GPU benchmark. The generated reference has different speech and is a visual reference only, not a controlled A/V or latency comparison.

**Correct interpretation of the original demo:** `scripts/live_demo.py:19–21,182–194` mixes microphone/user and generated avatar speech. A closed avatar mouth during user speech is correct listening behavior. Do not diagnose the first speech segment as a proven lip-sync failure. Reproduce using separate tracks and session events before asserting a defect. The supplied video files are not included in this PR; obtain the originals from the owner if needed, or reproduce a deterministic fixture with existing bundled portraits and consented audio. Do not publish private video/audio or credentials.

## 3. Source-level findings and required repairs

| Priority | Baseline source | Finding | Required action |
|---|---|---|---|
| P0 | [app/live/presence.py:32–48,625–672](../app/live/presence.py#L625-L672) | Shared clock and matte are improvements, but the body follows head displacement and breathing via a 2D remap. Cannot reveal occluded surfaces, move arms or reproduce cloth deformation. | Preserve behavioral direction, retire pixel warp as primary quality renderer. Use genuine learned upper-body motion or recorded real body motion. |
| P0 | [app/live/wav2lip_stream.py:164–247](../app/live/wav2lip_stream.py#L164-L247) | 96 px mouth; frequency split, color suppression, sharpening and GFPGAN improve appearance, not learned articulation. Restoration is prohibitively slow on CPU. | Legacy mode only; no default GFPGAN on new engine; profile GPU restore separately and enable only if measured quality gain justifies cost. |
| P0 | [app/live/contract.py:161–205](../app/live/contract.py#L161-L205) | Only Wav2Lip streaming adapter is implemented; FlashHead and Ditto availability is hard-coded false. Head generation does not establish body capability. | Integrate ONE winning backend after measurement. Never report pending engines as available. Add explicit body/input/cost capabilities and strict selection. |
| P0 | [app/live/wav2lip_stream.py:249–298](../app/live/wav2lip_stream.py#L249-L298) | Whole utterance buffer/mel and RMS recomputed on feed; running peak + silence gate can suppress quiet phonemes. Last mel windows reused. | For legacy, regression-test quiet speech and tails; use bounded incremental feature windows, hysteretic VAD only for actual silence, preserve absolute sample offsets. New models should receive continuous native audio conditioning, not legacy mouth gating. |
| P0 | [app/live/session.py:244–307](../app/live/session.py#L244-L307) | TTS voice is sentence-buffered; each sentence calls feed(final=True). Audio paired by enumeration, not validated frame index; fewer frames can reach eos without an explicit failure. | Validate exact frame count/index/sample coverage; separate sentence boundary from stream reset; bound queues; preserve epoch/cancel semantics; explicit error or documented, aligned recovery on mismatch. |
| P0 | [app/live/session.py:364–456](../app/live/session.py#L364-L456) | Playout relies on speed estimate after first batch and may stall under load; silent/idle output masks shortages. | Instrument queue depth, actual presentation times, p95/p99 latency, underruns, drops and interruptions; admission-control slow backends rather than selling them as real-time. |
| P0 | [app/quality.py](../app/quality.py), [scripts/edge_lab.py](../scripts/edge_lab.py) | Offline QA covers first 120 frames and checks face/artifacts, not actual A/V correspondence. Edge lab can use mouth change as speech proxy when labels absent; cannot detect speech with frozen lips. | Full-duration segmented evaluation using isolated avatar audio, landmark motion, identity, AV sync, body articulation and human review. Keep edge metrics as secondary diagnostics. |
| P0 | [app/compliance.py](../app/compliance.py), [app/live/server.py:94–102](../app/live/server.py#L94-L102), [app/render.py](../app/render.py) | Live selection/open and non-strict offline fallbacks need actual commercial/capability enforcement. Registry lists Wav2Lip/Lite/Ditto restrictions; Pro/EchoMimic marked verify. | Fail closed for commercial mode at selection/open/fallback, include model/dependency variant and weight license evidence; no silent static or head-only fallback when body requested. Audit offline entry points and forward transcript/reference/viseme/required enhancements consistently. |
| P1 | [app/live/direction.py](../app/live/direction.py) | Useful per-sentence tone and timed gestures; approximate word timing if true boundaries absent. | Reuse cues where supported; prefer actual TTS timestamps; don't double-apply procedural motion over a model's own face/body movement. Record unsupported controls. |
| P1 | [app/live/server.py:1–30,105–130](../app/live/server.py#L105-L130) | JPEG per frame over WebSocket; 512px transport cap, no congestion control; browser quality may differ from local MP4. | Benchmark render-only versus transport separately; maintain demo WebSocket, plan H.264/VP8 WebRTC with audio clock for public production after renderer passes gates. No protocol rewrite in first spike. |

Read `CLAUDE.md` before editing. The baseline already has strict-tier no-downgrade rules; preserve them, and add tests for the live capability/quality contracts rather than duplicate orchestration.

## 4. Choose the most efficient architecture by evidence

### A. Low-compute reference-video live avatar (recommended first product experiment)

Record/import a short waist-up clip with fixed framing, neutral-to-warm expressions, natural independent shoulder/torso/hand motion and clean background. Cache pose landmarks, face crops/affines, latent features (if the selected model supports it), segmentation, keyframes and timestamps at avatar creation. Use consented, licensed motion. Require enough coverage of idle, listening and speaking; prioritize natural closed-mouth listening segments. A lightweight state-aware clip scheduler selects compatible motion segments, uses pose/velocity continuity and avoids conspicuous repeated loops. During speech, drive facial articulation from the supplied audio with a lightweight renderer (MuseTalk on moving video is a candidate; benchmark its actual adapter and licenses). Do not apply a static portrait mask to the body, do not animate hands independently with unrelated timers, do not replay visibly speaking footage during idle, do not dissolve across incompatible mouths or produce two mouths. Preserve real background and clothing; no whole-frame generative inference on every frame. This requires reference video, and gesture semantics are limited by the capture library. It is an experiment, not a guaranteed solution.

### B. Photo-only compact neural avatar

Use one learned renderer that handles coordinated face and visible body motion, ideally audio-to-motion/latent reenactment with cached identity features; compare small models before large diffusion. Existing candidates: SoulX-FlashHead Lite/Pro and Ditto for head quality and speed, EchoMimicV3-Flash for generative quality/visible body. FlashHead and Ditto must NOT be advertised as upper-body solutions without passing the body test; FlashHead's wrapper is 512 square center-crop, which may cut off torso/hands. EchoMimic is an offline candidate until proven warm and fast. Consider EchoMimicV2 or another truly upper-body model only if initial candidates cannot meet the required framing and only after checking whether extra motion inputs are needed. Do not install every alternative at once.

### C. Offline comparison/reference

EchoMimicV3-Flash already has a runner; its stock ~25 GB weight set is reloaded every 81-frame (3.24 s) window, independent windows are naively concatenated, and final -shortest can truncate. Do not confuse disk download size with peak VRAM. Warm the model once, keep temporal state/overlap, validate exact audio length and continuity, or reject if not feasible. Heavier InfiniteTalk/LongCat-style models are optional offline visual references only, not required dependencies. No expensive model should block the live MVP.

### Decision rule

Prototype A and one viable B candidate on identical inputs. Prefer the lowest compute candidate that meets **both** motion and quality gates. If A wins, release a clearly labeled video-reference live mode and continue photo-only research separately. If no photo-based body renderer meets budget, say so and keep photo-only offline/legacy modes explicit. Do not combine head-only and static body into a feature called realistic upper-body generation. Do not recommend buying bigger GPUs before profiling. Never treat a high model FPS marketing figure as end-to-end throughput.

## 5. Engineering budget and acceptance gates (provisional, calibrate on hardware)

Assume one 16 GB consumer/cloud GPU (T4 as accessible baseline; L4/A10/RTX 4060 Ti 16 GB or comparable as optional comparison), one active avatar session, 25 FPS and a fixed 768×768 or 720p waist-up output. These are proposed targets, not claims or user-specified hardware. Report native versus output resolution; face/hand crop must be readable. CPU mode is lightweight research/demo only unless it independently meets the same live gates. No multi-GPU, no mandatory 24–80 GB VRAM for normal live mode. Measure total worker/ASR/encoder memory, not just model tensor allocation.

| Metric | Go/no-go target for live | Notes |
|---|---|---|
| Warm renderer throughput | ≥30 generated/presentable FPS sustained for 60 s | 25 FPS output with 20% headroom; distinguish native vs repeated/interpolated frames. |
| Warm render cost | mean ≤33 ms/frame; report p95/p99 and chunk wall time | For chunk engines use delivered unique frames divided by time, do not claim per-frame latency from amortized cost. |
| VRAM | peak ≤12 GiB render worker; ≤14 GiB combined on 16 GB | Include reserve, report nvidia-smi and allocator peaks. No OOM/offload thrash. |
| Audio-to-first-frame (warm, input audio ready) | p95 ≤800 ms goal, ≤1200 ms maximum for live | Count lookahead, buffering, inference, decode and ready-to-present; record cold startup separately. |
| User end-of-speech to audible reply | p50 ≤2 s goal, p95 ≤3 s provisional | Measure ASR, EOT, LLM, TTS, queue and rendering; report real providers vs scripted separately; no false promises. |
| Interruption | p95 ≤500 ms from sustained user speech to last old output; no stale epoch frames/audio | Account for detection and client buffer. |
| Mid-sentence underruns | 0 in fixed scripted 60 s and 5-turn run at target load | Log all repeated/dropped frames and silent gaps. |
| A/V duration | audio coverage exact (frame padding ≤40 ms); no clipping or omitted phonemes | Use isolated avatar audio, sample/PTS assertions. |
| A/V sync | median absolute offset ≤40 ms, p95 ≤80 ms on voiced windows | Calibrate SyncNet-style estimator and human review; no offset metric for silence. |
| Face and identity | ≥99% valid face for suitable frontal clips; identity similarity no worse than baseline after calibration | Also inspect glasses/hair/teeth; do not use universal uncalibrated embedding thresholds. |
| Body articulation | Independent neck/shoulder/torso motion, coherent breathing and meaningful gestures where requested; no persistent frozen body | Body-region tracking must show non-rigid/local joint motion beyond camera/head translation, with stable background. Hands assessed only when visible. |
| Quality human review | ≥80% preference for candidate over v4 in blinded paired trials (≥5 reviewers × ≥6 clips if possible) | Separate face, body, speech and overall; no critical artifact (double mouth, broken hands, teleporting torso, identity switch); report sample size and uncertainty. |
| Stability | 60 s clip and 5-turn conversation without visible chunk seams or identity drift | Include idle, quiet speech, interruptions, glasses, contrasting lighting and visible hands. |

Offline mode is allowed slower only if explicit. Set an initial warm offline budget of RTF ≤5 (render ≤5 s per second of video) on the same single GPU, no mandatory per-frame restorer; if not met, mark experimental and report actual cost. Do not optimize offline at the expense of the live tier. Quality/performance thresholds can be adjusted with owner approval and documented measurements, not silently loosened.

## 6. Implementation phases and files

### Optional GPU access for Claude Code

Keep development and unit tests local. For a single permitted GPU check or
strict offline render, follow [On-demand CLI](COLAB_GPU_TESTING.md#on-demand-cli).
The connector checks account access without allocating compute. Only a
`smoke` or `render` request starts a T4. Each job attempts to release its own VM.
Use the existing server for the full comparison workflow. A CUDA check alone
does not verify a render or live conversation quality.

### Phase 0 — reproducible baseline and observability (first commit)

- Extend `scripts/live_demo.py` to optionally export separate `user.wav`, `avatar.wav`, mixed preview, and timestamped JSON/JSONL of speaker state, sentence/cues, sample offsets, produced/presented frame IDs, engine/variant, configuration, hardware and timing. Preserve existing CLI. Keep outputs gitignored and local; no private data in artifacts.
- Add a frozen fixture audio (or reproducibly generated and cached by checksum) and reference portrait(s): original professional headshot, waist-up relaxed presenter with visible hands, glasses/neutral and expressive smile. Add 10–15 s natural text including pauses, bilabials M/B/P, quiet words, and a 60 s long test. Include a listen-only and barge-in turn. Compare exact same PCM across candidates, same seed where meaningful, same framing and output clock. No hallucinated reference voice.
- Add timing spans to `app/live/session.py`: monotonic ASR/LLM/TTS/render/planning/queue/present times, chunk first/last frame latency, cold vs warm. Track audio sample/frame counts and epoch IDs; reject bad frames rather than hiding them.
- Extend `scripts/edge_lab.py` and bake-off JSON with explicit avatar speech masks from actual audio/events, full duration windows, calibrated lip-motion/audio sync, head/neck/shoulder/elbow/wrist keypoints (visible only), torso-relative motion, background drift, seam score, identity, human rubric; label unavailable metrics as null/failed, not zero/perfect. Separate actual articulation from optical flow/warp amplitude. Use lightweight metrics offline, never in the hot live path except cheap health counters.
- Add synthetic unit fixtures where still face + speech fails, still face + user voice passes listening, and rigid translation of a portrait does not count as body articulation.

### Phase 1 — bounded bake-off (before a new dependency becomes default)

Use existing `scripts/bakeoff.py`, `colab/bakeoff_run.py`, and `docs/COLAB_GPU_TESTING.md`. Start with short clips; no full model sweep or repeated costly runs until candidates pass. Confirm the GPU server is available through the existing allowlisted client; if no GPU credentials, finish CPU tests and record GPU blocked. Never print tokens or request arbitrary remote shell. Pin upstream revisions and weights/checksums. Existing candidate lists and CLI flags are real; the video-reference adapter and isolated audio override are proposed additions.

Run separately so setup cannot install all candidates unnecessarily:

```bash
# With COLAB_GPU_URL and COLAB_GPU_TOKEN configured, on the assigned PR branch:
python scripts/bakeoff.py --branch <assigned-branch> --setup \
  --candidates echomimic3_flash --portraits professional.png --clips short \
  --size 512 --out-dir bakeoff_out/short-echo

python scripts/bakeoff.py --branch <assigned-branch> --setup \
  --candidates flashhead_pro --portraits professional.png --clips short \
  --size 512 --out-dir bakeoff_out/short-pro

# Only if needed for research comparison (licensing currently restricted):
python scripts/bakeoff.py --branch <assigned-branch> --setup \
  --candidates ditto --portraits professional.png --clips short \
  --size 512 --out-dir bakeoff_out/short-ditto
```

These commands are smoke tests, not approval of head-only performance; add a consented local waist-up photo path via --portraits and compare again. Verify actual model constraints (FlashHead ignores size and center-crops); preserve framing by explicit preprocessing or reject it for body mode. Existing cold runner timings are not sufficient: separate cold load/compile, warm generation, postprocess and output; measure first chunk and sustained 60 s, not just offline average. Compare v3 restore-off and v4 restoration, then only survivors with medium/long60 and realistic capture. New video-reference prototype must be benchmarked with the same audio and visible body framing; do not compare a talking head against a waist-up crop unfairly. Add a `--max-candidates`/budget or use existing selective flags and job timeout. Produce report.md/json + comparable MP4s, contact sheets and failure reasons; never commit weights/large binaries. Choose one winner per capability; document why rejected candidates failed. Stop spending if no candidate meets budget.

### Phase 2 — implement ONE winning adapter

- Extend `app/live/contract.py`: capabilities include supported input type(s), motion scope (face/head/upper_body), real native FPS/resolution and chunk/lookahead, warm memory/throughput measurements, own-motion/idle/listen support, verified license key/variant, readiness reason. A head-only backend cannot satisfy an upper-body request. Unknown/failed license blocks commercial. Keep backward compatible defaults for legacy tests.
- New backend module under `app/live/` (e.g. `video_reference_stream.py` OR `neural_stream.py`, not both production implementations before evidence). Implement open/close, feed, present, perform, cancel, reset; add a separate end-of-sentence marker if needed instead of resetting identity/motion at each sentence. Use lazy imports, one resident GPU worker/model, bounded per-session caches/queues, pinned revisions. No global mutable per-avatar state shared across sessions. Validate shapes/sample offsets/epoch; preserve source aspect and visible body. Do not make undocumented upstream patch permanent; isolate and test it.
- Keep audio sample clock canonical: 16k mono input, 24k output, 640 input/960 output samples per frame at 25 FPS. Native differing FPS must have an explicit PTS/resampling policy; no duplicated frames presented as model throughput. Return exact sequential frame indices or explicit error. Pad only terminal partial frame, never trim user silence to hide errors. Preserve sample-aligned cues and the audio supplied by TTS. Use true model continuation across chunks; do not independently regenerate each sentence from the first still. Idle/listening should be genuine motion (capture or learned), not static or unrelated fake body motion.
- Direction is a control interface, not a second renderer: use supported controls and report unsupported ones; no double motion or overlaid fake eyes on neural frames. Ensure lips are at rest during actual listening and thinking. Motion amplitude should not be maximized to game quality metrics.
- For capture approach: implement import/cache with consent, reject unstable camera/missing visible anatomy as needed, pose-aware clip transitions with cooldown/no obvious repetition, deterministic seeds, preserve temporal alignment and real body/hand articulation. Evaluate lip correction across changing face crops; avoid overlay seams. Use no new avatar training unless approved and measured necessary.
- For generative approach: persistent session state, short chunks matching native model requirements, bounded overlap, audio context carry-over, preserve reference identity; reject unsupported incremental APIs rather than pretending offline generation streams. Avoid per-frame disk PNG round trips and repeated ffmpeg/GPU model loading.
- GPU optimization order: profile first, cache identity/latents/masks and audio features, use inference_mode/eval; mixed precision supported by actual GPU (T4 FP16 not assumed BF16), tune small batches/chunks for latency, optional compiled/ONNX/TensorRT path only after reproducible baseline and dependency compatibility. No lossy quantization without A/B quality evidence. Transfer to CPU once per output frame if needed, avoid repeated conversions and CPU/GPU sync. Optional enhancements require measured incremental benefit. Enforce memory limits and admission control.

### Phase 3 — integrate and verify

- Route live registry/server and offline registry through consistent capabilities/licensing. Add explicit `motion_scope` and `input_mode` selection, no silent fallback to static or noncommercial engine. Preserve legacy explicitly named research mode and existing REST/MCP API compatibility; report requested vs actual engine, variant, source mode, native resolution, restoration, degradation reason and model revisions.
- In `app/live/session.py`, bounded queues/backpressure with cancellation that unblocks producers and no stale output after barge-in; serialize per-session renderer state as needed. Ensure underrun behavior is observable. Preserve browser audio-clock scheduling. Measure transport at actual displayed resolution and latency; defer WebRTC integration until engine go/no-go, then use an existing media stack instead of building codecs.
- Add `tests/test_live.py`, `tests/test_engines.py`, `tests/test_edge_lab.py`, offline QA/contract regression tests: fake fast/slow/short/extra-frame engines; sequential, chunked, final short audio, quiet phonemes; empty/all-silent input; 2 consecutive utterances without discontinuity; cancel/reset mid-batch with no stale frames; license rejection on direct selection and fallback; invalid source framing/missing weights; own-motion no double-warp; max queue and session cleanup; no silent fallback. Keep CPU CI offline, no required network/GPU; opt-in GPU acceptance tests and logs separate.
- Run `python -m pytest tests/ -q -o addopts=""`. Existing tests must pass (do not assume README's historical test count). Add targeted test output and actual GPU measurements to PR; if unavailable, mark as pending. Do not claim real-time because tests use a fake engine.
- Update README, CLAUDE.md, docs/LIVE_AVATAR.md and QUALITY_MODES.md with actual capability matrix, source requirements, hardware limits, cold/warm performance, model license sources, limitations and a reproducible demo command. Remove/qualify marketing claims not proven by output.

## 7. Benchmarks and artifacts required before merging the implementation

- [ ] Baseline v3 and v4 reproduced on identical cached audio; isolated user/assistant tracks and event timeline.
- [ ] Waist-up reference and photo benchmarks; head-only results clearly labeled; hands visible where tested.
- [ ] Short smoke tests, 60 s continuity and 5-turn conversation; use exact PCM and identical framing.
- [ ] Warm/cold GPU, p50/p95/p99 stage latency, unique FPS, RTF, peak VRAM, actual audio/visual coverage, underruns and barge-in table.
- [ ] Side-by-side clips, mouth and hand close-ups, pose trajectories, background and identity checks, independent human preference rubric.
- [ ] Commercial-license decision with pinned code, weights, VAE/detectors/training-data constraints and links; Wav2Lip and FlashHead Lite currently blocked, Ditto bundled detector blocked; do not simply flip verify to true.
- [ ] Quality gates and failure paths tested; unchanged existing APIs; CPU tests pass and opt-in GPU status explicit.
- [ ] Choose one default ONLY if it passes body, visual quality AND compute gates. Otherwise document no-go, prefer capture mode or narrow release scope; never advertise upper body if only the head moves.

## 8. Direct task for Claude Code

Read this document and CLAUDE.md, check the exact branch/diff, then implement Phase 0 as a small tested commit. Use the existing GPU bake-off tooling to choose a candidate rather than downloading a large stack blindly. Implement the lowest-cost qualifying upper-body solution behind the existing contract. Keep a working legacy mode and report failures honestly. Do not rewrite the server, train a new foundation model, add more procedural image-warp features as the primary solution, or make expensive per-frame GFPGAN the default.

Work in incremental commits on the assigned branch. At each checkpoint report files changed, exact commands, test results, benchmark hardware and actual measurements, visual defects and blockers. If GPU access, suitable consented footage or license verification is missing, complete the independent code/tests and provide exact reproduction commands; do not invent results or launch unauthorized cloud resources. Do not merge this PR yourself or push to dev-v0.2.0/main directly.

**Definition of done:** A real, observable improvement in both face and visible body on the same speech, with stable identity/background and a measured feasible single-GPU latency/cost budget. If that is not achievable with photo-only models, make that constraint explicit and deliver the video-reference alternative only after it passes the same tests. A sharper mouth on a frozen body, a larger output resolution, or a successful MP4 alone is not success.
