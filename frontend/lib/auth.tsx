'use client';

// lib/auth.tsx
// ---------------------------------------------------------------------------
// App-wide Hugging Face sign-in state. Wrap the app in <AuthProvider> (see
// app/layout.tsx) and read it anywhere with useAuth().
//
// On load it finishes a sign-in if Hugging Face has just sent the visitor back,
// otherwise it reads the stored session. The token it holds is passed to the
// Space so renders use the visitor's own free ZeroGPU quota (lib/hfAuth.ts).
// ---------------------------------------------------------------------------

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  canSignIn as canSignInHere,
  completeSignInFromUrl,
  getSession,
  sessionExpired,
  sessionFromToken,
  signOut as clearSession,
  startSignIn,
  type HfSession,
  type HfUser,
  type SignInResult,
} from './hfAuth';

interface AuthState {
  /** False until the stored session is read (and a returning sign-in finished). */
  ready: boolean;
  user: HfUser | null;
  isSignedIn: boolean;
  /** Whether "Sign in with Hugging Face" works on this address (not on plain localhost). */
  canSignIn: boolean;
  /** The last sign-in problem, for the visitor. */
  error: string | null;
  clearError: () => void;
  /** Leave to sign in. `intent` comes back once through takeIntent() (e.g. "generate"). */
  signIn: (opts?: { intent?: string; returnTo?: string }) => Promise<void>;
  signOut: () => void;
  /** Use a pasted access token instead of signing in. */
  connectToken: (token: string) => Promise<void>;
  /** A token that is still valid, or null (an expired session is dropped with a message). */
  currentToken: () => string | null;
  /** Drop a session Hugging Face no longer accepts, telling the visitor why. */
  expire: (message: string) => void;
  takeIntent: () => string | null;
  /** Called before leaving to sign in, e.g. to keep a half-filled form. */
  setBeforeSignIn: (fn: (() => Promise<void> | void) | null) => void;
}

const AuthContext = createContext<AuthState | null>(null);

// One completion per page load, shared by React's double-run of effects in development.
let completion: Promise<SignInResult | null> | null = null;

export function AuthProvider({ children }: { children: ReactNode }) {
  const [ready, setReady] = useState(false);
  const [session, setSession] = useState<HfSession | null>(null);
  const [canSignIn, setCanSignIn] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const intent = useRef<string | null>(null);
  const beforeSignIn = useRef<(() => Promise<void> | void) | null>(null);

  useEffect(() => {
    setCanSignIn(canSignInHere());
    completion ??= completeSignInFromUrl();
    completion
      .then((result) => {
        if (result) {
          intent.current = result.intent;
          setSession(result.session);
          const id = result.returnTo.startsWith('#') ? result.returnTo.slice(1) : '';
          if (id) requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView());
        } else {
          setSession(getSession());
        }
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : 'Sign-in failed. Please try again.');
        setSession(getSession());
      })
      .finally(() => setReady(true));
  }, []);

  const signIn = useCallback(async (opts?: { intent?: string; returnTo?: string }) => {
    setError(null);
    try {
      await beforeSignIn.current?.();
    } catch {
      /* keeping the draft is a convenience; never block sign-in on it */
    }
    await startSignIn({ intent: opts?.intent ?? null, returnTo: opts?.returnTo ?? '#studio' });
  }, []);

  const signOut = useCallback(() => {
    clearSession();
    setSession(null);
    setError(null);
  }, []);

  const connectToken = useCallback(async (token: string) => {
    setSession(await sessionFromToken(token));
    setError(null);
  }, []);

  const expire = useCallback((message: string) => {
    clearSession();
    setSession(null);
    setError(message);
  }, []);

  const currentToken = useCallback(() => {
    if (!session) return null;
    if (sessionExpired(session)) {
      expire('Your Hugging Face sign-in has expired. Sign in again to use your own GPU time.');
      return null;
    }
    return session.token;
  }, [session, expire]);

  const value = useMemo<AuthState>(
    () => ({
      ready,
      user: session?.user ?? null,
      isSignedIn: Boolean(session),
      canSignIn,
      error,
      clearError: () => setError(null),
      signIn,
      signOut,
      connectToken,
      currentToken,
      expire,
      takeIntent: () => {
        const i = intent.current;
        intent.current = null;
        return i;
      },
      setBeforeSignIn: (fn) => {
        beforeSignIn.current = fn;
      },
    }),
    [ready, session, canSignIn, error, signIn, signOut, connectToken, currentToken, expire],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used within <AuthProvider>');
  return ctx;
}
