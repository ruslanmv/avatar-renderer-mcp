---
title: Avatar Renderer
emoji: 🎭
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: "5.50.0"
python_version: "3.10"
app_file: space_app.py
pinned: true
license: apache-2.0
short_description: Photo + script → talking-avatar video, free on ZeroGPU
---

# Avatar Renderer — free on ZeroGPU

Turn a **portrait photo** and a **script** (or an audio clip) into a talking-avatar
video. It runs on Hugging Face **ZeroGPU**, so it is free to use:

- **Signed in to Hugging Face?** The GPU time comes from your own free daily
  allowance (more with PRO). Sign in at the top of this page.
- **Not signed in?** You can still try it on a small guest allowance.
- **Prefer a guided studio?** <https://avatar-renderer-mcp.vercel.app/#studio> —
  sign in with your Hugging Face account there and create a video in three steps.

Short scripts render fastest and use the least GPU time (up to about 45 seconds of
speech per video).

## API

`/predict` (used by the web studio through `@gradio/client`):

```js
import { Client } from "@gradio/client";
const app = await Client.connect("ruslanmv/avatar-renderer", { hf_token }); // your token → your quota
const res = await app.predict("/predict", [image, null, "Hello!", "en-US-AriaNeural", 0, 0, "standard", [], "wav2lip_fast"]);
```

Arguments: image, audio, text, voice, speed (%), pitch (Hz), quality tier, add-ons, engine.
If `text` is set it is spoken with edge-tts; otherwise the audio file is used.

## How it renders

`generate()` synthesizes speech outside the GPU window, then asks ZeroGPU for only as
much GPU time as the clip needs and runs the repository's multi-engine orchestrator
(`app.render.orchestrate`): in-process Wav2Lip with GFPGAN, head motion and blinks.
The premium engines (MuseTalk, LatentSync, Diff2Lip) need the full GPU build
(`hf/`, see `hf/README_GPU_DEPLOY.md`); they are not offered on this Space, and asking
for one through the API returns an error instead of a lower-quality substitute.

## Samples

The clips under the player are the ones the web studio shows: one generated portrait
and a short script each, rendered by this project's live engine (`wav2lip_stream`)
with GFPGAN — nothing filmed or retouched. *Use this photo and script* fills the form
so you can render the same portrait yourself. They are made by
`scripts/web_showcase.py`; the deploy copies them from `frontend/public/showcase`.

Deployed from [github.com/ruslanmv/avatar-renderer-mcp](https://github.com/ruslanmv/avatar-renderer-mcp)
(`zerogpu/`) by `scripts/deploy_hf_space.py`.
