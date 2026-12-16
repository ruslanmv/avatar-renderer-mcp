# Avatar Renderer MCP — Frontend

The public page for Avatar Renderer MCP, deployed on Vercel. It is a Next.js 14 app
(React 18, Tailwind CSS) with no backend of its own: videos are rendered on the
Hugging Face Space and the browser talks to it directly.

## What is on the page

| Section | Component | Notes |
|---|---|---|
| Header | `components/Header.tsx` | Section links, Hugging Face sign-in (only when the backend has auth on) |
| Hero | `components/Hero.tsx` | First showcase clip, silent autoplay with a sound button |
| Examples | `components/Showcase.tsx` | Clips from `lib/showcase.json`; one plays at a time |
| Create | `components/Studio.tsx` | Face, script or audio, options; preview and result stay beside the form |
| Use cases | `components/UseCases.tsx` | Four cards with public-domain photographs |
| How it works | `components/HowItWorks.tsx` | Three steps and links to the repository and the Space |
| Footer | `components/Footer.tsx` | Links and picture credits |

Content (sample avatars, voices, options, photo credits) lives in `lib/content.ts`.

## Run it

Node.js 18 or later.

```bash
npm install
npm run dev      # http://localhost:3000
npm run build    # what Vercel runs
```

## Configuration

All optional; without them the page uses the deployed Space.

| Variable | Default | Purpose |
|---|---|---|
| `NEXT_PUBLIC_HF_SPACE` | `ruslanmv/avatar-renderer` | Space (`owner/name` or URL) that renders the video (`lib/gradioClient.ts`) |
| `NEXT_PUBLIC_AVATAR_API_BASE` | `https://ruslanmv-avatar-renderer.hf.space` | Backend used for sign-in (`lib/api.ts`) |

A visitor can paste their own Hugging Face token under *Options*; it stays in
their browser and makes the render run on their ZeroGPU quota.

## Pictures and videos

Everything is served from `public/`, so nothing on the page depends on a
third-party image service.

- `public/avatars/` — the sample faces: generated portraits (not real people),
  copied from `notebook_assets/avatars/`. To add one, put a square JPG there and
  add it to `AVATARS` in `lib/content.ts`. It needs a clear, front-facing face.
- `public/photos/` — photographs for the use-case cards, CC0. Sources and
  authors are in `public/photos/CREDITS.md`; keep that file up to date when you
  change a photo.
- `public/showcase/` and `lib/showcase.json` — the example clips. They are
  rendered by this repository's own engine; regenerate them from the repository
  root with:

  ```bash
  make web-showcase                               # all clips
  python scripts/web_showcase.py --only welcome   # one clip
  python scripts/web_showcase.py --restore off    # quick preview
  ```

  The clips (portrait, voice, script) are defined at the top of
  `scripts/web_showcase.py`. It needs ffmpeg and `requirements-live.txt`; with
  mouth restoration it takes about one second per frame on a CPU.

## Deploying

Import the repository in Vercel with `frontend/` as the root directory
(`vercel.json` is already set up), or run `vercel` from this folder. The backend
cannot run on Vercel: it needs a GPU, model weights and ffmpeg.

## Styling

Light theme, one accent colour (indigo), Inter via `next/font`. Shared classes
(`btn-primary`, `btn-secondary`, `field`, `card`, `section-title`, …) are defined
in `app/globals.css`.
