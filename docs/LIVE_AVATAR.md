# Live avatar (v0.2.0) — talk to the avatar

Until 0.2.0 the renderer was offline only: a photo and an audio file in, an mp4
out. This adds a second mode, in `app/live/`: a conversation. You speak, the
avatar listens, thinks, answers in a voice with moving lips, and can be
interrupted.

```
 microphone ─► turn detector ─► speech recognition ─► language model ─► voice ─► avatar engine
 (16 kHz)      who is talking,    faster-whisper        Claude, streamed,  edge-tts   Wav2Lip today;
               barge-in                                  sentence by        per        FlashHead / Ditto
                                                         sentence           sentence   after the bake-off
                                                                                         │
 screen + speakers ◄── presence (posture, breathing, blinks, gaze) ◄── playout buffer ◄──┘
                              ▲
                       direction: per sentence, what the words call for
                       (tone, nod, shake, emphasis, question) — app/live/direction.py
```

## Try it

```bash
pip install -r requirements-live.txt          # faster-whisper, edge-tts, anthropic, websockets
ant auth login                                # or set ANTHROPIC_API_KEY  (LIVE_LLM=echo runs without)

python -m app.live.server --port 8765         # then open http://127.0.0.1:8765/live
```

or record one conversation turn to a file, with the latency of every stage printed:

```bash
python scripts/live_demo.py --out output/live_demo/demo.mp4
python scripts/live_demo.py --barge-in "Sorry, one more thing." --reply "A long scripted answer…"
python scripts/live_demo.py --reply "[warm] Sure, happy to help. [sorry] I'm sorry, I can not make phone calls yet."
```

The recording holds both voices — the user's question and the avatar's answer —
so a strip under the picture says whose turn it is (`--no-captions` removes it).
While the user talks the avatar is listening and its mouth is closed; that is
not missing lip-sync.

To serve it from the main API instead, start that with `LIVE_ENABLED=1`.

## What makes a talking avatar feel real

In order of how much each one matters, and where this version stands:

| # | What | Why | In 0.2.0 |
|---|---|---|---|
| 1 | **Response time** | A gap over about a second reads as "a machine is processing". | Measured per turn and reported to the client. On the test laptop (CPU only) the gap is about 3 s; see the numbers below for where it goes. |
| 2 | **Turn-taking** | Answering too early interrupts; not being interruptible feels like a recording. | Energy-based end-of-turn with an adaptive noise floor; barge-in stops the avatar within about half a second; a hook for a learned end-of-turn model. |
| 3 | **Never frozen** | A still face between answers is the strongest "this is a photo" cue. | Breathing that moves chest and shoulders, changes of posture, symmetric blinks and small glances, all on the output clock, so they do not jump when speech starts or stops. |
| 4 | **Motion that means something** | A head that sways on a timer looks as synthetic as a still one. | Each sentence is performed: a nod on "yes", a shake on "not", a dip and a new posture on the stressed words, brows and a tilt on a question, a tone (warm, sorry, curious…) that relaxes afterwards. See *Performance direction*. |
| 5 | **Listening behaviour** | People nod and react while the other person talks. | A lean in, brows a touch up, a nod at the user's pauses. Nothing learned. |
| 6 | **Mouth and face quality** | Sharp teeth, lips that close on b/m/p, a jaw that drops. | The mouth is still Wav2Lip's 96-pixel model: no teeth, small openings. Its edge is now invisible (see *Edges*), but this is the weakest part and the reason for the bake-off. |
| 7 | **Voice** | Prosody carries the emotion the face has to match. | edge-tts neural voices: clear, not expressive, about a second to first audio. |

Items 1–5 are engineering and are in this release. Item 6 needs a generative
model that produces the whole head from audio; the candidates are SoulX-FlashHead
and Ditto, and they are in the bake-off (`docs/COLAB_GPU_TESTING.md`) before any
of them gets a live adapter.

## Design

### The engine contract — `app/live/contract.py`

An offline engine is a function. A live engine is a session opened once on a
portrait:

```python
session = live_registry.get("wav2lip_stream").open("portrait.png")
for frame in session.feed(pcm16k, final=True):      # the model; may run ahead of playback
    ...
image = session.present(frame, mode="speaking")      # once per displayed frame, in order
image = session.present(None, mode="listening")      # nothing to say: still alive
```

`feed` and `present` are separate on purpose. `feed` is the expensive call and
runs ahead on a worker thread. `present` runs on the display clock, so anything
that has to be continuous across speech and silence lives there. An engine that
generates its own head motion (`own_motion=True`) simply returns the frame from
`present`; the session does not change.

`lookahead_ms` is how much audio the model needs beyond the frame it draws —
the delay the engine adds to every answer. Wav2Lip: 200 ms. FlashHead works in
0.96 s chunks, Ditto in 0.2 s steps.

`feed` must return exactly one frame per 40 ms of audio, numbered from 0, all
one size. The session checks it; a breach is an `error` event, not a quietly
shorter sentence.

**What an engine can do.** Each engine states what it is opened on (`inputs`:
`portrait`, `reference_video`), what its *model* generates (`motion_scope`:
`face`, `head` or `upper_body`), its native rate and size, and `measured` —
warm figures from a real run on named hardware, `None` until there is one.
`live_registry.select(engine, motion_scope=, input_type=, commercial=)` returns
an engine that meets the request or raises with the reason for each engine.
There is no fallback to a lesser one, and a licence that is not known to allow
commercial use blocks a commercial request.

| Engine | Model generates | Available | Commercial |
|---|---|---|---|
| `wav2lip_stream` | `face` — a 96 px mouth; head and shoulders are the photograph warped by `presence.py` | yes | no (LRS2 weights) |
| `flashhead` | `head` | no — adapter pending the bake-off | Lite no, Pro to verify |
| `ditto` | `head` | no — adapter pending the bake-off | no as shipped |

Nothing registered generates an upper body, so `scope=upper_body` is refused
today. That is the honest state, and the gap the handoff
(`docs/CLAUDE_HANDOFF_EFFICIENT_BODY_AVATAR.md`) is about.

### Performance direction — `app/live/direction.py`

What the avatar does with its head and face comes from the sentence, not from a
timer. For every sentence the session builds a `Direction`:

| Part | From | Example |
|---|---|---|
| Tone: `neutral warm happy excited curious concerned sorry serious` | A tag the language model writes in front of each sentence (`[sorry] I can't do that yet.`). The tag is stripped before the voice and the transcript see it. Without a tag: punctuation and a small English word list. | `[warm]` lifts the mouth corners and brows; `[sorry]` lowers them, dips the head and makes gestures smaller |
| Nod | An affirmation in the first three words | "**Yes**, of course." |
| Shake | The first negation | "I can **not** make calls." |
| Beat: a quick dip, and a new head posture | The loudest moment of the content words, at most one per 0.9 s | "I can answer **questions**…" |
| Brows up + head tilt, held past the last word | A question | "What would you like to start with**?**" |
| Blink | The end of the sentence | |

Timing comes from the voice: edge-tts reports when each word starts
(`synthesize_timed`), and the stressed syllable is the loudness peak inside the
word. A voice without word timings gets an estimate spread over the voiced part
of the audio. `Direction` is engine-neutral — it is handed to the engine with
the audio (`feed(…, direction=…)`) and again when the sentence's first frame is
shown (`perform`). A generative engine with emotion, gaze or pose controls
(Ditto has them) can take it directly; the 2D layer below performs it today.

### Presence — `app/live/presence.py`

The layer that turns one frame of the portrait into the frame for this instant:

- **Posture.** The head settles into a new posture (roll about the base of the
  neck, a small shift and turn) at the start of a sentence and on stressed
  words; rarely and smaller when idle. Each change rides a critically damped
  spring, so there is no jump and no overshoot.
- **Breathing** lifts chest and shoulders (0.24 Hz); the head rides on them, and
  the shoulders take part of every head movement.
- **Turns and nods** are drawn as parallax: the middle of the face moves further
  than the outline of the head.
- **Blinks** are painted lids (the eye's own skin colour coming down, with a lash
  line), the same size on both eyes, 1.6 s apart at least and 3.8 s on average.
  Stretching skin over the eye — the first version — dragged a glasses rim or a
  shadow across one eye more than the other, which read as a wink.
- **Gaze**: small glances; eyes go up and aside while thinking.
- **Tone**: mouth corners, brows and lids ease to the sentence's tone in 0.35 s
  and stay 0.9 s after it before relaxing.
- **Only the person moves.** A GrabCut matte seeded from the face confines the
  motion; the top corners of the frame are the source pixels, bit for bit. If
  the matte fails its sanity check the layer moves 40 % less.

All of it is one displacement field at quarter resolution and one Lanczos
resample per frame: 8–13 ms per 768×768 frame on a laptop CPU.

### Edges — `app/live/wav2lip_stream.py`

The lip model redraws a 96-pixel face; pasting that back through a feathered
mask left a soft patch around the mouth and a magenta line inside the lips. Now:

- The model's output and the photo are each split into a low band (shape, shade)
  and a high band (texture). The low band is taken from the model where it
  changed anything; the high band only where the change is strong (the lips and
  the opening). Everywhere else the photo's own skin texture stays.
- The model paints the inside of the mouth magenta (blue far above green); blue
  is capped there. Sharpening is applied to luminance only.

| Skin texture kept, relative to the photo | Before | Now |
|---|---|---|
| Upper lip | 0.60 | 0.95 |
| Chin | 0.32 | 0.77 |
| Cheek beside the mouth | 0.73 | 1.00 |
| Area of the picture the mouth step alters | 3.8 % | 2.4 % |

**Restoration (v4).** What is left after that is the mouth itself: drawn at 96
pixels and enlarged three times, its lips have no crisp border and the opening
has no teeth. With `restore=gfpgan` a face-restoration network redraws the
composed face at 512 pixels, and only the lips, their border and the opening are
taken from it (where the mouth step changed the photo strongly); chin and
upper-lip skin stay as above. The alignment the network needs is computed once
per portrait from the eye positions, so nothing is detected per frame, and
frames that do not speak are not touched at all.

It is not free: about 1.2 s per frame on the development laptop's CPU, against
0.04 s available. `LIVE_RESTORE=auto` (the default) therefore turns it on only
when CUDA is there. On a CPU, ask for it by name for a recording or for the
lab. It has not been timed on a GPU yet. Asked for by name and not loadable is
an error, not a silent skip.

## The edge lab — `scripts/edge_lab.py`

Edges were being judged by eye on full frames, which is how a soft mouth passed
for good twice. The lab renders the same four sentences through any number of
*connectors*, aligns every frame to the portrait and measures:

```bash
python scripts/edge_lab.py --clip v3=live:wav2lip_stream?restore=off \
                           --clip v4=live:wav2lip_stream?restore=gfpgan \
                           --clip reference=video:output/live_demo/demo_fixed.mp4
```

| Connector | What it is |
|---|---|
| `live:<engine>?option=value` | A live engine, options passed to `engine.open()` |
| `offline:<method>` | An offline method of `app.render.render_method` (`fullface`, `musetalk`, …) |
| `video:<file>?source=<image>` | Any recording — an older demo, a hosted service's output, a generated reference. Without `source=` it is compared with its own first frame. |

| Column | Meaning |
|---|---|
| lip edge | Fine detail of the mouth against the broader shapes it sits on, × the still. 1 = as crisp as the photo. |
| upper lip, chin, cheeks | Fine skin detail kept, × the still |
| patch | Lower-face detail against forehead detail. Below 1 the mouth region reads as a smooth patch on a sharp face. |
| flicker | Frame-to-frame change of fine detail on skin that is not the mouth (grey levels) |
| mouth jitter | Frame-to-frame jerk inside the mouth |
| background | How much the wall moves (grey levels) |
| magenta % | Dark purple pixels in the mouth: a lip-model artefact |
| ms/frame | Engine cost |

It writes `report.md`, `report.json`, `crops.png` (mouth close-ups, one row per
clip) and the rendered clips to `output/edge_lab/`. Clips are rendered as fast as
the machine goes, not in real time: the lab measures the picture,
`scripts/live_demo.py` measures the delay. A connector that fails is listed as
failed; the others still run.

### What it measured (development laptop, portrait `professional.png`)

| Clip | lip edge | upper lip | chin | patch | flicker | mouth jitter | magenta % | ms/frame |
|---|---|---|---|---|---|---|---|---|
| First live demo (`demo.mp4`) | 0.43 | 0.46 | 0.26 | 0.58 | 0.76 | 11.2 | 0.41 | – |
| v3: frequency-split compositing | 0.71 | 0.89 | 0.70 | 0.88 | 0.87 | 7.8 | 0.10 | 30 |
| v4: v3 + restoration on lips and opening | 0.76 | 0.89 | 0.69 | 0.88 | 0.91 | 7.6 | 0.00 | 1048 |
| Generated reference (`demo_fixed.mp4`, against its own first frame) | 0.95 | 0.89 | 0.90 | 0.75 | 2.11 | 15.8 | 0.00 | – |

- The compositing change (v3) is where most of the edge problem went: the soft
  patch around the mouth (`patch` 0.58 → 0.88) and the lost chin texture
  (0.26 → 0.70).
- Restoration (v4) adds crisper lips (0.71 → 0.76) and removes the last purple
  pixels without costing skin texture — at 35 times the compute. The lab is also
  what set where it applies: used wherever the mouth step changed anything, it
  smoothed the chin (0.67 → 0.59 on the tuning sentence); restricted to lips
  and opening it does not (0.66).
- The reference is still ahead where it counts: lip edge 0.95, and teeth, which
  no column here captures and the close-ups show plainly. That gap is the lip
  model's, not the compositing's — see *Against a generated reference*.
- The reference flickers and moves its background more than we do (2.1 against
  0.9; 0.49 against 0.00): a generated video redraws every pixel every frame.


### Turn-taking — `app/live/turn.py`

20 ms frames, energy against a noise floor that adapts to the room. Events:
`speech_start`, `pause` (a nod), `speech_end` (carries the utterance, with
240 ms of pre-roll so the first consonant is not cut). The silence that ends a
turn is 640 ms by default; `end_of_turn=` accepts a function that returns the
probability the user is done and moves that wait between 320 and 1400 ms.
While the avatar speaks, 300 ms of sustained speech is needed to interrupt, so a
cough does not.

### The session — `app/live/session.py`

`step(mic_chunk)` is the whole interface: hand in the microphone audio that
arrived, get back exactly that much output. The microphone is the clock, so the
same code runs behind a socket in real time and faster than real time in a test.

- The reply runs on a worker thread: recognise → stream the model's text → cut
  it into sentences → voice → engine. Speaking starts when the first sentence is
  ready, not the whole answer. The voice for the next sentence is synthesised
  while the engine renders the current one.
- **Playout buffer.** A sentence starts playing only when enough of it is
  rendered to finish without stalling, given the engine's measured speed. A fast
  engine starts at once. A slow one produces a longer pause between sentences
  instead of a frozen mouth mid-word.
- **Barge-in** drops everything queued, resets the engine, and records only what
  was actually said in the conversation history.
- Provider failures become `error` events; nothing is swapped in silently.
- `LiveSession(trace=True)` records every stage and every frame shown; see
  *Measuring a conversation*.

### Providers — `app/live/providers.py`

Three small interfaces (`transcribe`, `reply`, `synthesize`); the defaults are
faster-whisper, Claude through the Anthropic SDK, and edge-tts.

- Claude: model `claude-opus-5-5`, effort `low` (a spoken reply is a sentence or
  two; `LIVE_LLM_MODEL` / `LIVE_LLM_EFFORT` change them). Server-side refusal
  fallback is on (`fallbacks="default"`), so a declined request is re-run on the
  recommended fallback model instead of returning nothing.
- `LIVE_LLM=echo` replaces the model with a stand-in that repeats the user, for
  testing without credentials.

### Transport — `app/live/server.py`

One WebSocket. The browser sends 16 kHz int16 microphone audio continuously and
receives one message per video frame: a JPEG plus that frame's 40 ms of voice.
The page plays the audio through a jitter buffer and shows frame *k* when sample
*k × 960* is playing, so lips follow the audio clock. The wire format is at the
top of the module.

This is right for a laptop, a LAN or a tunnel. It is not a production transport:
there is no congestion control, no packet-loss concealment, and JPEG frames cost
about 4.7 Mbit/s at 512 px (measured: 23 kB per frame). For the public internet, put the same session behind
WebRTC (LiveKit or Pipecat both fit: the session only needs audio in and
frames + audio out).

## Measuring a conversation — fixtures, traces, checks

The edge lab says how the mouth region looks. It does not say whether the lips
move with the voice, whether the avatar is quiet while the user talks, whether
anything below the chin moves, or how long anything takes — and the first demo
was misread for exactly that reason (one mixed sound track, a closed mouth, and
no way to tell listening from failing). Three pieces close that gap.

### Fixed conversations — `app/live/fixtures.py`

| Fixture | What it is for |
|---|---|
| `natural15` | A natural ~15 s answer with pauses, lip closures (m, b, p) and quiet words |
| `long60` | A one-minute answer: stability, seams, sustained speed, stalls |
| `listen_only` | The user talks for ~12 s: what the avatar does while it listens |
| `barge_in` | The user interrupts a long answer |

The text lives in the repository; the audio does not. `python -m app.live.fixtures`
synthesises every sentence once into `output/fixtures/` (gitignored) and writes
their SHA-256 to `manifest.json`; `providers.FrozenTTS` then returns the same
samples to every run and every engine, and each run records the checksums it
used. Copy that folder to compare on another machine — do not regenerate it.
Portraits: `professional` (glasses, closed mouth), `educator` (glasses, open
smile, busy background), `creator` (smile with teeth). All three are
head-and-shoulders. **There is no waist-up portrait or reference video with
visible hands**, and one can only be added with the consent of the person in it;
until then nothing measured here says anything about arms or hands
(`fixtures.MISSING`).

### The trace — `LiveSession(trace=True)`

```bash
python -m app.live.fixtures                      # once: freeze the audio
python scripts/live_demo.py --fixture natural15 --engine-opt restore=off \
    --out output/phase0/natural15_v3.mp4 --trace-dir output/phase0/natural15_v3
```

To check speaker separation, use `demo_roles` with the same portrait. Ava asks
the question off camera. Andrew answers and asks a follow-up. This fixture allows
a one-second pause threshold so a short break after “Hi!” stays in the user turn.
The live server keeps its usual threshold.

```bash
python -m app.live.fixtures demo_roles
python scripts/live_demo.py --fixture demo_roles --engine-opt restore=off \
    --out output/demo_roles.mp4 --trace-dir output/demo_roles
```

Check that the face listens through the entire user track and articulates only
the avatar track. Use `mixed.wav` for playback only. The recorder counts existing
quiet frames toward the one-second ending after the last audible reply frame.
It never cuts off a reply to meet that target.

`--trace-dir` writes, next to the recording:

| File | Content |
|---|---|
| `user.wav`, `avatar.wav` | The two voices, **separately**, both starting at video frame 0 (frame *i* = samples *i*·640 at 16 kHz and *i*·960 at 24 kHz) |
| `mixed.wav` | What the mp4 plays |
| `timeline.jsonl` | One record per event, on one monotonic clock: `turn_start`, `asr`, `llm_first_token`, `tts` (with planning time), `render` (frames expected and delivered, first/last frame, cold or warm, gaps between frames, tone and cues), `present` (every output frame: sentence, frame number, time in the queue, cost of `present`, queue depth, sample positions, stall kind), `barge_in`, `turn_end`, `error`, and the user's speech in microphone samples |
| `run.json` | Engine, options and variant, fixture, hardware, commit, clock, audio checksums, the summary below, per-turn metrics |

The session now enforces the frame contract: a sentence of *n* frames of audio
must come back as exactly *n* frames numbered 0…*n*−1 of one size. Fewer, more,
or out of order is an `error` event and the reply stops — it used to end the
sentence quietly. `app/live/trace.py` reduces a trace to the figures the product
is judged on (`summarise`): engine time from audio ready to first frame (cold
and warm apart), render cost and frames per second, end of user speech to
audible reply and interruption to silence (both counted on the microphone
clock), stalls, and whether every frame was shown with the audio it was made for.

### Conversation checks — `app/live/qa.py`

Run by the edge lab on every clip (`&trace=<dir>` tells it whose voice is where)
and by the bake-off on every render (`conversation` in the result JSON):

```bash
python scripts/edge_lab.py --out output/phase0/lab \
  --clip "natural15=video:output/phase0/natural15_v3.mp4?source=notebook_assets/avatars/professional.png&trace=output/phase0/natural15_v3" \
  --clip "reference=video:output/live_demo/demo_fixed.mp4"
python scripts/edge_lab.py --fixture natural15 --clip v3=live:wav2lip_stream?restore=off \
                           --clip v4=live:wav2lip_stream?restore=gfpgan      # two variants, identical samples
```

| Check | How | Verdict |
|---|---|---|
| lips | Mouth change per frame beyond the forehead's, in frames where the **avatar's audio** has speech; mouth opening against loudness (r, and the offset in ms) | fail below 1.0 grey levels or r < 0.2 |
| listening | The same mouth measure in frames where the **user's audio** has speech | fail above 0.6 |
| head vs torso, torso bends, slides | Tracked points: the head against the torso's own motion, how far torso points are from where a rigid torso would put them, and the motion of the whole person — % of face width | — |
| body | Fails when nothing moves relative to the torso. Passes **only** on joints: an elbow or wrist seen by a pose model travelling ≥ 8 % of shoulder width against the shoulders | pass / fail / not judged |
| background, seam, last/first | Drift of tracked background points; frame change at sentence starts against an ordinary frame of speech; sharpness of the last ten seconds against the first | — |

Rules: speech comes from the audio, never from how the mouth looks (without any
audio the old guess is used and labelled `mouth_proxy`, and the lip verdict is
withheld). A value that cannot be measured is `null` with its reason under
`unavailable` and prints as `n/a` — never 0, never a pass. Sliding or warping a
photograph is motion but not articulation, so the body check cannot pass without
joints. Joints need `pip install mediapipe` and
`POSE_LANDMARKER_TASK=<pose_landmarker_full.task>`; identity needs a
face-embedding model (not installed); preference needs people (`--ratings`).
The lip offset is a proxy (an opening mouth leads its sound), good for comparing
clips on the same audio, not a SyncNet measurement.

### Baseline on the development laptop (16 CPU cores, no GPU; 2026-12-16)

Not a GPU benchmark: no GPU server was configured when this was measured, so
every GPU gate of the handoff is still open. This is the legacy engine on a
CPU, measured with the tools above so that the next engine has something exact
to be compared with.

Live path at real-time pace, `wav2lip_stream` with `restore=off`, faster-whisper
`base` on the CPU, portrait `professional`. The reply is scripted and the voice
comes from the frozen cache, so **these latencies contain no language-model and
no voice-service time** — a real conversation is slower by both.

| Fixture | Sentences | Audio ready → first frame: cold / warm p50 / warm p95 | Render, warm | End of user speech → reply heard | Stalled mid-sentence | Waiting between sentences | Every frame with its audio |
|---|---|---|---|---|---|---|---|
| `natural15` | 4 | 493 / 540 / 621 ms | 47.7 ms/frame = 21.2 fps | 2.81 s | 0 | 68 frames | yes |
| `listen_only` | 2 | 609 / 492 / 492 ms (one warm sentence) | 55.0 ms/frame = 18.2 fps | 3.44 s | 0 | 10 frames | yes |
| `barge_in` | 5 | 583 / 307 / 351 ms | 50.1 ms/frame = 22.6 fps | 2.52 s, 2.13 s | 0 | 12 frames | yes |
| `long60` | 14 | 509 / 458 / 633 ms | 48.4 ms/frame = 20.4 fps | 2.99 s | 0 | 301 frames (12 s) | yes |

The interruption stopped the old answer 272 ms after the user began to speak
(one sample) and no frame of it was shown afterwards. `present` (the presence
warp) costs 10–14 ms per frame, 17–24 ms at the 99th percentile, on the same
CPU the engine renders on — which is why the engine manages 30 ms per frame
alone in the lab and 48 in a conversation.

Conversation checks (`n/a` = not measured, never a pass):

| Clip | lips | Mouth, avatar speaking | lip↔voice r | Offset | Mouth, user speaking | listening | Head vs torso | Torso bends | Slides | body |
|---|---|---|---|---|---|---|---|---|---|---|
| `natural15`, recorded turn | pass | 6.13 | 0.73 | −83 ms | 0.15 | pass | 5.6 % | 0.07 % | 2.9 % | n/a |
| `listen_only` | pass | 5.72 | 0.79 | n/a (2.6 s of speech) | 0.13 | pass | 3.0 % | 0.06 % | 1.7 % | n/a |
| `barge_in` | pass | 4.29 | 0.75 | n/a (3 s of speech) | 0.33 | pass | 4.0 % | 0.08 % | 2.7 % | n/a |
| `long60` | pass | 6.14 | 0.63 | −76 ms | 0.08 | pass | 7.5 % | 0.08 % | 3.2 % | n/a |
| v3, the `natural15` answer in the lab | pass | 6.63 | 0.67 | −81 ms | – | n/a | 6.9 % | 0.05 % | 2.7 % | n/a |
| v4, the same samples | pass | 6.16 | 0.67 | −81 ms | – | n/a | 6.9 % | 0.05 % | 2.7 % | n/a |
| Generated reference (`demo_fixed.mp4`, other speech) | pass | 9.09 | 0.49 | −160 ms | – | n/a | 22.7 % | 4.56 % | 8.8 % | n/a |

- **The body is rigid, and now there is a number for it.** Our torso deforms by
  0.05–0.08 % of the face width — it moves as one piece — against 4.6 % in the
  generated reference; the head moves 3–7.5 % against the torso where the
  reference moves 22.7 %. Warping the photograph further would raise the second
  figure and leave the first where it is.
- Lips and listening pass: the mouth moves with the avatar's own voice and rests
  (0.08–0.33) while the user talks — the first demo's "lip-sync failure" during
  the question was the avatar listening.
- The pose model sees the nose and both shoulders in every frame and no elbow
  or wrist in any clip, so `body` is not judged anywhere. It cannot be until
  there is waist-up material.
- Over the minute of `long60` nothing drifts: per ten seconds the mouth activity
  stays between 5.7 and 6.8 and the face sharpness between 221 and 230.
- v4 against v3 on identical samples: lip edge 0.74 → 0.77, purple pixels
  0.12 % → 0, chin 0.72 → 0.71, at 1587 ms per frame against 30 (the machine
  was busy; 1048 when idle). Motion and lip figures are the same, as they must be.
- The legacy mouth gate was suspected of closing the mouth on quiet words. On
  the fixtures it does so on 2 of 1675 speech frames (0.1 %); a word under 12 %
  of the loudest frame would be closed, and a test now pins the range that is safe.

Against the handoff's gates (16 GB GPU targets; measured here on a CPU):

| Gate | Target | Measured | Status |
|---|---|---|---|
| Warm throughput | ≥ 30 fps for 60 s | 20.4 fps over `long60` | not met on CPU; GPU not measured |
| Warm render cost | ≤ 33 ms/frame | 48 ms mean, 54 ms p95 (30 ms engine alone) | not met on CPU; GPU not measured |
| VRAM | ≤ 12 GiB | – | not measured: no GPU |
| Audio ready → first frame, warm | p95 ≤ 800 ms | 351–633 ms, worst 730 ms | met on CPU by the legacy engine |
| End of user speech → reply | p50 ≤ 2 s | 2.1–3.4 s without model or voice time | not met |
| Interruption | p95 ≤ 500 ms, no stale output | 272 ms, 0 stale frames, one sample | met once; a p95 needs more runs |
| Mid-sentence underruns | 0 in 60 s | 0 — with 12 s of waiting between sentences | met, by an engine slower than real time |
| A/V sync | median ≤ 40 ms | not measurable here; the proxy reads −76…−83 ms (reference −160 ms) | not measured: needs a SyncNet-class estimator |
| Body articulation | visible, independent | torso rigid; no joints in frame | not met |
| Human preference over v4 | ≥ 80 % | – | not run |
| 60 s stability | no drift | sharpness last/first 0.96 | met by the legacy engine |

Open, and why: the GPU bake-off (`python scripts/bakeoff.py --branch <branch> --setup`)
needs `COLAB_GPU_URL` and `COLAB_GPU_TOKEN`, which were not set; no engine has
been selected and none of FlashHead, Ditto or EchoMimicV3 has run. Body and hand
quality need a consented waist-up photograph or reference video. Identity needs a
face-embedding model, A/V sync a SyncNet-class one, preference people.

## Measured on the development laptop (CPU only, no GPU)

One spoken question, `wav2lip_stream`, faster-whisper `base`, edge-tts, a
scripted reply in place of the model (`scripts/live_demo.py`):

| Stage | Time |
|---|---|
| Silence before the turn is considered over | 640 ms |
| Speech recognition (4 s question) | about 1.1 s |
| Voice, first sentence (online service) | about 1.0 s |
| First frames from the engine | about 0.3–0.4 s |
| **From the end of the question to the first word** | **about 3.0–3.4 s** |

The engine ran between 0.7× and 1.3× real time across runs on this CPU, so on a
machine like it the avatar pauses between sentences — and when the machine was
busy with something else, two recordings had pauses of ten seconds and more.
`app.live.session` logs the time of every voice and render at DEBUG level. Barge-in stopped the avatar
about 0.5 s after the user started talking.

None of this has been run on a GPU yet, and the Claude provider has not been run
at all (no credentials on the development machine): its request was checked
against the installed SDK, not sent. With a GPU, speech recognition drops to
roughly 0.15–0.25 s and the engine stops being a bottleneck, which leaves the
voice service and the model's first token as the largest parts.

## Against a generated reference

`output/live_demo/demo_fixed.mp4` is the same portrait animated by a hosted
image-to-video model from a text prompt: 15 s, 960×960, with a voice the model
invented. It is the look to aim for, so it was measured with the same tracker as
our recordings (head position, roll and scale from tracked points on the upper
face; mouth opening in the stabilised picture; ranges are 2nd–98th percentile):

| | Reference | Before (`demo_v2.mp4`) | Now (`demo_v3.mp4`) |
|---|---|---|---|
| Head, side to side (% of face width) | 24.6 | 2.9 | 8.1 |
| Head, up and down (% of face width) | 9.1 | 1.7 | 3.9 |
| Head roll (degrees) | 14.7 | 1.3 | 6.9 |
| Shoulders, vertical (% of face width) | 6.3 | 1.1 | 2.5 |
| Mouth opening, largest (% of face height) | 10.2 | 5.6 | 7.3 (same lip model: measurement spread) |
| Blinks | eyes not in step in the tracker | both eyes together | both eyes together |

About half of the reference's side-to-side and roll range is a single large lean
around 10–12 s; outside it the head moves a few percent and two or three degrees
per phrase, which is the range the presence layer now works in.

What that comparison does not close, and cannot with this engine:

- **The mouth.** The reference opens wide and shows teeth. Wav2Lip draws a small
  dark opening. No amount of warping adds teeth.
- **Real head turns and large leans.** A photograph warped in 2D has no far side
  of the face; beyond a few degrees it looks like a cut-out swinging.
- **Their method is not a live engine.** The reference took a text prompt, made
  its own audio and rendered offline. A conversation needs a model that is
  driven by *our* audio and keeps up with it. That is what SoulX-FlashHead and
  Ditto are (and EchoMimicV3 offline); `scripts/bakeoff.py` renders this same
  portrait with each of them on a GPU so the result can be put beside the
  reference. The direction above is already what such an engine needs as input.

## Not in this release

- **A generative live engine.** `flashhead` and `ditto` are registered but
  unavailable; the adapters are written after the bake-off shows which one is
  worth it.
- **Speculative recognition**: start transcribing at the first pause instead of
  at end of turn. Worth about 0.4 s.
- **A learned end-of-turn model** (the hook exists).
- **Streaming voice**: edge-tts returns a whole sentence. A streaming TTS removes
  most of that second.
- **Learned listening behaviour** (reacting to what the user is saying, not only to their pauses).
- **Tone in the voice.** The face follows the sentence's tone; edge-tts does not.
- **The same edge treatment in the offline renderer** (`app/lipsync.py` still uses the plain feathered blend).
- **WebRTC.**
- **Browser page verification.** The socket was tested with a client that speaks
  the same protocol; the page's scripts parse, but the page itself has not been
  opened in a browser.

## Licences

| Engine | Use |
|---|---|
| `wav2lip_stream` | Research / personal only — the Wav2Lip weights were trained on LRS2. |
| `flashhead` (Lite weights) | Research / non-commercial — Lite needs the LTX-Video 0.9 VAE. |
| `flashhead` (Pro weights) | Code, Pro weights and the Wan 2.1 VAE are Apache-2.0. The variant to pick for a product; verify before shipping. |
| `ditto` | Code Apache-2.0; the model repo bundles InsightFace detectors, which are non-commercial. |

`app/compliance.py` holds the table the code checks. No live engine available
today is cleared for commercial use.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `LIVE_ENABLED` | off | Mount `/live` in the main API (`app/api.py`). |
| `LIVE_TOKEN` | none | Require `?token=` on the socket. Set it before binding anything but localhost. |
| `LIVE_MAX_SESSIONS` | 2 | Concurrent conversations (each holds a model). |
| `LIVE_PORTRAIT_DIR` | `notebook_assets/avatars` | The only portraits a client can ask for, by name. |
| `LIVE_ENGINE` | first available | Live engine name. |
| `LIVE_MOTION_SCOPE` | `face` | The least a session may ask of an engine's model: `face`, `head` or `upper_body`. A client can raise it with `?scope=`, not lower it. |
| `LIVE_COMMERCIAL` | off | `1`: every session must use an engine cleared for commercial use (a client can also ask with `?commercial=1`). With the engines available today that refuses every session. |
| `LIVE_RESTORE` | `auto` | Mouth restoration for `wav2lip_stream`: `off`, `gfpgan`, or `auto` (on only with CUDA). About 1.2 s per frame on a laptop CPU. |
| `LIVE_MAX_SIDE` / `LIVE_JPEG_QUALITY` | 512 / 80 | Size and quality of frames sent. |
| `LIVE_GREETING` | none | Said by the avatar when a session opens. |
| `LIVE_LLM` | `claude` | `echo` for the stand-in. |
| `LIVE_LLM_MODEL` / `LIVE_LLM_EFFORT` | `claude-opus-5-5` / `low` | |
| `LIVE_ASR_MODEL` / `LIVE_ASR_DEVICE` / `LIVE_ASR_LANGUAGE` | `base` / `auto` / detect | `auto` uses the GPU only if a transcription actually runs there. |
| `LIVE_TTS_VOICE` | `en-US-AndrewNeural` | Any edge-tts voice. |

Browsers only give a page the microphone on `https://` or `localhost`. Use
headphones if the avatar hears itself: echo cancellation is requested from the
browser but not guaranteed.
