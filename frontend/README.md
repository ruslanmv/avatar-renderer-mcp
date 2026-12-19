# Avatar Renderer MCP — Frontend

The public page for Avatar Renderer MCP, deployed on Vercel. It is a Next.js 14 app
(React 18, Tailwind CSS) with no backend of its own: videos are rendered on the
Hugging Face Space and the browser talks to it directly.

## What is on the page

| Section | Component | Notes |
|---|---|---|
| Header | `components/Header.tsx` | Section links, "Sign in with Hugging Face" / account (`components/HuggingFaceLogin.tsx`) |
| Hero | `components/Hero.tsx` | First showcase clip, silent autoplay with a sound button |
| Examples | `components/Showcase.tsx` | Clips from `lib/showcase.json`; one plays at a time |
| Create | `components/Studio.tsx` | Account panel, face, script or audio, options; preview, progress and result stay beside the form |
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

## Sign-in and who pays for the GPU

Videos render on the ZeroGPU Space, which is free to use. ZeroGPU gives every
Hugging Face account its own daily GPU allowance, and visitors who are not signed
in share a smaller guest allowance. So the studio asks visitors to **sign in with
their Hugging Face account**: the render request then carries their token and the
GPU time comes from their own free quota, which keeps the site free for everyone
however many people use it. Guests can still create videos.

How it works (`lib/hfAuth.ts`, `lib/auth.tsx`):

- OAuth 2.0 authorization code flow with PKCE, entirely in the browser — no
  backend and no client secret. The token is kept in the visitor's browser and sent
  only to Hugging Face (huggingface.co and the Space).
- Client ID: by default the site's own Client ID Metadata Document,
  `/.well-known/oauth-cimd` (`app/.well-known/oauth-cimd/route.ts`). Hugging Face
  fetches it, so sign-in works on any public https deployment with nothing to
  register. It cannot work on localhost (or on previews behind Vercel's deployment
  protection); there, set `NEXT_PUBLIC_HF_OAUTH_CLIENT_ID` or paste an access token.
- "Sign in with Hugging Face & create" keeps the form (picture and audio up to
  1.5 MB each) across the trip to Hugging Face and starts the render on return
  (`lib/studioDraft.ts`).
- Errors from the Space are explained in plain words: quota used up (with a
  sign-in button for guests), all GPUs busy, Space restarting, input too long.

## Configuration

All optional; without them the page uses the deployed Space and the metadata document.

| Variable | Default | Purpose |
|---|---|---|
| `NEXT_PUBLIC_HF_SPACE` | `ruslanmv/avatar-renderer` | Space (`owner/name` or URL) that renders the video (`lib/gradioClient.ts`) |
| `NEXT_PUBLIC_HF_OAUTH_CLIENT_ID` | — (metadata document) | A registered OAuth app's client ID; redirect URI `https://<site>/` (and `http://localhost/` for development) |
| `NEXT_PUBLIC_HF_OAUTH_SCOPES` | `openid profile` | Scopes asked for at sign-in |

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
