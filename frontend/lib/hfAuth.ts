// lib/hfAuth.ts
// ---------------------------------------------------------------------------
// "Sign in with Hugging Face", entirely in the browser: the OAuth 2.0
// authorization code flow with PKCE for a public client — no client secret and
// no backend of our own.
//
// Why sign in: videos render on a ZeroGPU Space. A request that carries the
// visitor's own Hugging Face token is billed to THEIR free daily GPU quota
// instead of the small shared guest allowance, so the studio stays free for
// everyone however many people use it.
//
// Client ID, in order:
//   1. NEXT_PUBLIC_HF_OAUTH_CLIENT_ID — an OAuth app created at
//      https://huggingface.co/settings/applications/new with "<site>/" as its
//      redirect URI (use this for localhost: add http://localhost/ as well).
//   2. Otherwise this site's Client ID Metadata Document,
//      "<site>/.well-known/oauth-cimd" (app/.well-known/oauth-cimd/route.ts).
//      Hugging Face fetches that address, so it needs a public https site: it
//      works on the Vercel deployment with no setup, not on localhost.
//
// The access token stays in this browser (localStorage) and is sent only to
// Hugging Face: huggingface.co and the Space.
// ---------------------------------------------------------------------------

const HUB = 'https://huggingface.co';
const SESSION_KEY = 'hf_session';
const PENDING_KEY = 'hf_oauth_pending';
const LEGACY_TOKEN_KEY = 'hf_token'; // tokens pasted in earlier versions of the page
const PENDING_MAX_AGE_MS = 30 * 60 * 1000;
const EXPIRY_MARGIN_MS = 60 * 1000;

export const OAUTH_SCOPES = process.env.NEXT_PUBLIC_HF_OAUTH_SCOPES || 'openid profile';
const CONFIGURED_CLIENT_ID = process.env.NEXT_PUBLIC_HF_OAUTH_CLIENT_ID || '';

export interface HfUser {
  username: string;
  name: string;
  avatarUrl: string | null;
  isPro: boolean;
}

export interface HfSession {
  token: string;
  /** Milliseconds since the epoch; null when unknown (a pasted access token). */
  expiresAt: number | null;
  user: HfUser | null;
  source: 'oauth' | 'token';
}

export interface SignInResult {
  session: HfSession;
  /** Where on the page to go back to, e.g. "#studio". */
  returnTo: string;
  /** What the visitor was doing when they left to sign in, e.g. "generate". */
  intent: string | null;
}

interface Pending {
  state: string;
  verifier: string;
  clientId: string;
  redirectUri: string;
  returnTo: string;
  intent: string | null;
  createdAt: number;
}

// ----- where we are --------------------------------------------------------

function redirectUri(): string {
  return `${window.location.origin}/`;
}

function oauthClientId(): string {
  return CONFIGURED_CLIENT_ID || `${window.location.origin}/.well-known/oauth-cimd`;
}

/** Whether "Sign in with Hugging Face" can work on this address. */
export function canSignIn(): boolean {
  if (typeof window === 'undefined') return false;
  if (CONFIGURED_CLIENT_ID) return true;
  const { protocol, hostname } = window.location;
  return protocol === 'https:' && hostname !== 'localhost' && hostname !== '127.0.0.1';
}

// ----- PKCE helpers --------------------------------------------------------

function base64url(bytes: Uint8Array): string {
  let s = '';
  bytes.forEach((b) => (s += String.fromCharCode(b)));
  return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function randomString(bytes: number): string {
  const b = new Uint8Array(bytes);
  crypto.getRandomValues(b);
  return base64url(b);
}

async function sha256(text: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return base64url(new Uint8Array(digest));
}

// ----- session storage -----------------------------------------------------

function readJson<T>(key: string): T | null {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : null;
  } catch {
    return null;
  }
}

function saveSession(session: HfSession): void {
  window.localStorage.setItem(SESSION_KEY, JSON.stringify(session));
  window.localStorage.removeItem(LEGACY_TOKEN_KEY);
}

/** The stored session, or null when there is none or it has expired. */
export function getSession(): HfSession | null {
  if (typeof window === 'undefined') return null;
  const session = readJson<HfSession>(SESSION_KEY);
  if (session?.token) {
    if (session.expiresAt && session.expiresAt - EXPIRY_MARGIN_MS < Date.now()) {
      window.localStorage.removeItem(SESSION_KEY);
      return null;
    }
    return session;
  }
  const legacy = window.localStorage.getItem(LEGACY_TOKEN_KEY)?.trim();
  return legacy ? { token: legacy, expiresAt: null, user: null, source: 'token' } : null;
}

/** True when a session was stored but has run out (checked before rendering). */
export function sessionExpired(session: HfSession | null): boolean {
  return Boolean(session?.expiresAt && session.expiresAt - EXPIRY_MARGIN_MS < Date.now());
}

export function signOut(): void {
  window.localStorage.removeItem(SESSION_KEY);
  window.localStorage.removeItem(LEGACY_TOKEN_KEY);
}

// ----- the flow ------------------------------------------------------------

/** Leave for Hugging Face's consent page; it sends the visitor back to "<site>/". */
export async function startSignIn({
  returnTo = '#studio',
  intent = null,
}: { returnTo?: string; intent?: string | null } = {}): Promise<void> {
  const pending: Pending = {
    state: randomString(16),
    verifier: randomString(48),
    clientId: oauthClientId(),
    redirectUri: redirectUri(),
    returnTo,
    intent,
    createdAt: Date.now(),
  };
  window.localStorage.setItem(PENDING_KEY, JSON.stringify(pending));
  const params = new URLSearchParams({
    client_id: pending.clientId,
    redirect_uri: pending.redirectUri,
    response_type: 'code',
    scope: OAUTH_SCOPES,
    state: pending.state,
    code_challenge: await sha256(pending.verifier),
    code_challenge_method: 'S256',
  });
  window.location.assign(`${HUB}/oauth/authorize?${params.toString()}`);
}

/**
 * Finish a sign-in when Hugging Face has sent the visitor back (?code=…&state=…).
 * Returns null when the address carries no answer to a sign-in started here.
 */
export async function completeSignInFromUrl(): Promise<SignInResult | null> {
  const url = new URL(window.location.href);
  const code = url.searchParams.get('code');
  const error = url.searchParams.get('error');
  if (!code && !error) return null;

  const pending = readJson<Pending>(PENDING_KEY);
  if (!pending || Date.now() - pending.createdAt > PENDING_MAX_AGE_MS) {
    window.localStorage.removeItem(PENDING_KEY);
    return null;
  }

  // Consume the attempt and clean the address bar before anything can fail.
  window.localStorage.removeItem(PENDING_KEY);
  window.history.replaceState(null, '', `${url.pathname}${pending.returnTo || ''}`);

  if (error) {
    if (error === 'access_denied') throw new Error('Sign-in was cancelled.');
    throw new Error(url.searchParams.get('error_description') || `Sign-in failed (${error}).`);
  }
  if (url.searchParams.get('state') !== pending.state) {
    throw new Error('Sign-in could not be verified. Please try again.');
  }

  const res = await fetch(`${HUB}/oauth/token`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      grant_type: 'authorization_code',
      code: code as string,
      redirect_uri: pending.redirectUri,
      client_id: pending.clientId,
      code_verifier: pending.verifier,
    }).toString(),
  });
  if (!res.ok) {
    throw new Error(`Hugging Face did not complete the sign-in (${res.status}). Please try again.`);
  }
  const body = (await res.json()) as { access_token?: string; expires_in?: number };
  if (!body.access_token) throw new Error('Hugging Face did not return a sign-in token. Please try again.');

  const session: HfSession = {
    token: body.access_token,
    expiresAt: body.expires_in ? Date.now() + Number(body.expires_in) * 1000 : null,
    user: await fetchUserInfo(body.access_token),
    source: 'oauth',
  };
  saveSession(session);
  return { session, returnTo: pending.returnTo, intent: pending.intent };
}

async function fetchUserInfo(token: string): Promise<HfUser | null> {
  try {
    const res = await fetch(`${HUB}/oauth/userinfo`, { headers: { Authorization: `Bearer ${token}` } });
    if (!res.ok) return null;
    const u = await res.json();
    if (!u?.preferred_username) return null;
    return {
      username: u.preferred_username,
      name: u.name || u.preferred_username,
      avatarUrl: u.picture || null,
      isPro: Boolean(u.isPro),
    };
  } catch {
    return null;
  }
}

/** Use a pasted access token (huggingface.co/settings/tokens) instead of signing in. */
export async function sessionFromToken(token: string): Promise<HfSession> {
  const t = token.trim();
  if (!t.startsWith('hf_')) throw new Error('A Hugging Face token starts with “hf_”.');
  let user: HfUser | null = null;
  const res = await fetch(`${HUB}/api/whoami-v2`, { headers: { Authorization: `Bearer ${t}` } }).catch(() => null);
  if (res && (res.status === 401 || res.status === 403)) {
    throw new Error('Hugging Face did not accept that token.');
  }
  if (res?.ok) {
    const u = await res.json();
    const avatar: string | null = u?.avatarUrl || null;
    user = u?.name
      ? {
          username: u.name,
          name: u.fullname || u.name,
          avatarUrl: avatar && avatar.startsWith('/') ? `${HUB}${avatar}` : avatar,
          isPro: Boolean(u.isPro),
        }
      : null;
  }
  const session: HfSession = { token: t, expiresAt: null, user, source: 'token' };
  saveSession(session);
  return session;
}
