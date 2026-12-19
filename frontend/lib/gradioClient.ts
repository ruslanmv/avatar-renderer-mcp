// lib/gradioClient.ts
// ---------------------------------------------------------------------------
// Runs inference against the Hugging Face ZeroGPU Gradio Space's /predict API.
// The browser uploads the image + audio directly to the Space and gets back a
// video URL — Vercel hosts no GPU; all inference happens on the Space.
//
// With the visitor's Hugging Face token (lib/auth.tsx) the GPU time comes from
// their own free daily quota; without one, from the small guest allowance.
// ---------------------------------------------------------------------------

import { Client } from '@gradio/client';

// "owner/space" id, or a full https URL to the Space.
export const HF_SPACE = process.env.NEXT_PUBLIC_HF_SPACE || 'ruslanmv/avatar-renderer';
export const HF_SPACE_PAGE = /^https?:\/\//.test(HF_SPACE) ? HF_SPACE : `https://huggingface.co/spaces/${HF_SPACE}`;

// ----- cross-site requests to the Space --------------------------------------
// @gradio/client sends every request with `credentials: "include"`, and its JSON
// and Authorization headers make the browser ask first (a CORS preflight). On
// *.hf.space that preflight is answered by Hugging Face's proxy, which does not
// send `Access-Control-Allow-Credentials`, so the browser blocks every call from
// another site ("Could not resolve app config"). Nothing here needs cookies — the
// visitor's token travels in the Authorization header — so requests to the Space
// are sent without them. Covers the client's own fetches and its event stream,
// which builds a Request and calls the global fetch.
let spaceRequestsFixed = false;

function isSpaceUrl(raw: string): boolean {
  try {
    const host = new URL(raw, window.location.href).hostname;
    const configured = /^https?:\/\//.test(HF_SPACE) ? new URL(HF_SPACE).hostname : null;
    return host.endsWith('.hf.space') || host === configured;
  } catch {
    return false;
  }
}

export function sendSpaceRequestsWithoutCookies(): void {
  if (spaceRequestsFixed || typeof window === 'undefined') return;
  spaceRequestsFixed = true;
  const original = window.fetch.bind(window);
  window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
    if (input instanceof Request) {
      if (input.credentials === 'include' && isSpaceUrl(input.url) && !init?.credentials) {
        return original(new Request(input, { credentials: 'omit' }), init);
      }
    } else if (init?.credentials === 'include' && isSpaceUrl(String(input))) {
      return original(input, { ...init, credentials: 'omit' });
    }
    return original(input, init);
  };
}

/** What the render is doing, for the progress overlay. */
export type RenderStage =
  | { kind: 'connecting' }
  | { kind: 'waking' }
  | { kind: 'queued'; ahead: number; eta: number | null }
  | { kind: 'rendering'; desc: string | null };

export type RenderErrorKind =
  | 'quota' // daily ZeroGPU allowance used up
  | 'busy' // no GPU free right now / queue full
  | 'too_long' // the render ran out of its GPU time slot
  | 'auth' // the token was refused
  | 'space_down' // the Space is building, paused or broken
  | 'input' // the Space refused the inputs, with its own explanation
  | 'cancelled'
  | 'failed';

export class RenderError extends Error {
  kind: RenderErrorKind;
  constructor(kind: RenderErrorKind, message: string) {
    super(message);
    this.name = 'RenderError';
    this.kind = kind;
  }
}

export interface GenerateOptions {
  image: File | Blob;
  audio?: File | Blob | null;
  /** If set, synthesized to speech by the backend (edge-tts) and used as audio. */
  text?: string;
  voice?: string;
  speed?: number; // -50..50 (%)
  pitch?: number; // -20..20 (Hz)
  quality?: string;
  enhancements?: string[];
  /** Lip-sync engine id (zerogpu/space_app.py METHOD_CHOICES). */
  method?: string;
  /** HF token → run on the visitor's own ZeroGPU quota. */
  hfToken?: string | null;
  onStage?: (stage: RenderStage) => void;
  signal?: AbortSignal;
}

/** Text of whatever the Gradio client threw or reported (it is not always an Error). */
function describe(err: unknown): string {
  if (!err) return '';
  if (typeof err === 'string') return err;
  if (err instanceof Error) return err.message;
  const e = err as { title?: unknown; message?: unknown; detail?: unknown };
  const parts: string[] = [];
  if (typeof e.title === 'string' && e.title && e.title !== 'Error') parts.push(e.title);
  if (typeof e.message === 'string') parts.push(e.message);
  else if (Array.isArray(e.message)) parts.push(e.message.map((m) => m?.message).filter(Boolean).join(' '));
  if (typeof e.detail === 'string') parts.push(e.detail);
  return parts.join(': ');
}

export function classifyError(err: unknown, spaceProblem: string | null = null): RenderError {
  if (err instanceof RenderError) return err;
  const text = describe(err).trim();
  const has = (re: RegExp) => re.test(text);
  if (has(/quota/i)) return new RenderError('quota', text);
  if (has(/no gpu (was )?available|queue is full|currently busy|too many requests|\b429\b/i)) return new RenderError('busy', text);
  if (has(/gpu task aborted|exceeded .*duration/i)) return new RenderError('too_long', text);
  if (has(/\b40[13]\b|unauthori[sz]ed|not authorized|forbidden|invalid (credentials|token|user token)/i)) {
    return new RenderError('auth', text);
  }
  // The client's own connection messages (@gradio/client constants) and the Space's states.
  if (
    spaceProblem ||
    has(
      /space metadata could not be loaded|could not get (space status|api info)|could not resolve app config|cannot destructure property 'config'|connection errored out|config_error|build_error|runtime_error|paused|space (is )?not running|failed to fetch|networkerror|load failed/i,
    )
  ) {
    return new RenderError('space_down', text || spaceProblem || 'The Space is not running.');
  }
  if (has(/please (provide|type|use|shorten)|characters long|seconds long|portrait image/i)) {
    return new RenderError('input', text.replace(/^Error:\s*/, ''));
  }
  return new RenderError('failed', text || 'The video could not be generated.');
}

function videoUrl(data: unknown): string {
  // Gradio 5's Video output is { video: <FileData|str>, subtitles }. Normalize
  // across shapes: {url}, {path}, "url", { video: {url|path} | "url" }.
  const out: any = Array.isArray(data) ? data[0] : data;
  const v = out?.video ?? out;
  const url = (typeof v === 'string' ? v : null) || v?.url || v?.path || null;
  if (!url || !/^https?:\/\//.test(url)) {
    throw new RenderError('failed', 'The GPU backend did not return a playable video.');
  }
  return url;
}

/**
 * Generate a talking-avatar video on the GPU backend.
 * @returns a playable video URL hosted on the Space.
 */
export async function generateAvatar(opts: GenerateOptions): Promise<string> {
  const stage = (s: RenderStage) => opts.onStage?.(s);
  const cancelled = () => new RenderError('cancelled', 'Cancelled.');
  let spaceProblem: string | null = null;

  sendSpaceRequestsWithoutCookies();
  stage({ kind: 'connecting' });
  let client: Client;
  try {
    client = await Client.connect(HF_SPACE, {
      ...(opts.hfToken ? { hf_token: opts.hfToken as `hf_${string}` } : {}),
      events: ['data', 'status'],
      status_callback: (s) => {
        if (s.status === 'space_error' || s.status === 'paused') spaceProblem = s.detail;
        else if (s.status !== 'running') stage({ kind: 'waking' });
      },
    });
  } catch (err) {
    throw classifyError(err, spaceProblem);
  }
  if (opts.signal?.aborted) throw cancelled();

  // Positional args match space_app.generate(
  //   image, audio, text, voice, speed, pitch, quality, addons, method)
  const job = client.submit(
    '/predict',
    [
      opts.image,
      opts.audio ?? null,
      opts.text ?? '',
      opts.voice ?? 'en-US-AriaNeural',
      opts.speed ?? 0,
      opts.pitch ?? 0,
      opts.quality ?? 'auto',
      opts.enhancements ?? [],
      opts.method ?? 'wav2lip_fast',
    ],
    undefined,
    undefined,
    true, // all events: queue position and progress, not only the result
  );
  const abort = () => void job.cancel();
  opts.signal?.addEventListener('abort', abort, { once: true });
  const whenAborted = new Promise<never>((_, reject) => {
    opts.signal?.addEventListener('abort', () => reject(cancelled()), { once: true });
  });
  whenAborted.catch(() => {});

  // Step the iterator by hand. In @gradio/client 1.x, leaving a `for await` loop
  // (break or throw) calls the iterator's return(), which waits forever.
  const events = job[Symbol.asyncIterator]();

  try {
    let result: unknown;
    let gotData = false;
    let complete = false;
    for (;;) {
      const { value: msg, done } = await Promise.race([events.next(), whenAborted]);
      if (done || !msg) break;
      if (msg.type === 'data') {
        result = msg.data;
        gotData = true;
      } else if (msg.type === 'status') {
        if (msg.stage === 'error') throw classifyError(msg);
        if (msg.stage === 'complete') complete = true;
        else if (msg.stage === 'pending' || msg.stage === 'generating') {
          const started = msg.original_msg === 'process_starts' || Boolean(msg.progress_data?.length);
          if (!started && typeof msg.position === 'number' && msg.stage === 'pending') {
            stage({ kind: 'queued', ahead: msg.position, eta: typeof msg.eta === 'number' ? msg.eta : null });
          } else {
            stage({ kind: 'rendering', desc: msg.progress_data?.[0]?.desc ?? null });
          }
        }
      }
      if (gotData && complete) break;
    }
    if (opts.signal?.aborted) throw cancelled();
    if (!gotData) throw new RenderError('failed', 'The GPU backend closed the connection before the video was ready.');
    return videoUrl(result);
  } catch (err) {
    throw opts.signal?.aborted ? cancelled() : classifyError(err);
  } finally {
    opts.signal?.removeEventListener('abort', abort);
  }
}
