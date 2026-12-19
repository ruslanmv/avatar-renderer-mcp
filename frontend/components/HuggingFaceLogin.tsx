'use client';

// components/HuggingFaceLogin.tsx
// ---------------------------------------------------------------------------
// Header account widget (lib/auth.tsx):
//  • signed out → "Sign in with Hugging Face" (back to the studio afterwards)
//  • signed in  → avatar, @username and "Sign out"
//  • sign-in not possible on this address (plain localhost) → nothing; the
//    studio offers a pasted access token instead.
// ---------------------------------------------------------------------------

import { LogOut } from 'lucide-react';
import HfMark from './HfMark';
import { useAuth } from '../lib/auth';

export default function HuggingFaceLogin() {
  const { ready, isSignedIn, user, canSignIn, signIn, signOut } = useAuth();

  if (!ready) return null;

  if (isSignedIn) {
    return (
      <div className="flex items-center gap-2">
        {user?.avatarUrl ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={user.avatarUrl} alt="" className="h-8 w-8 rounded-full border border-slate-200" />
        ) : (
          <HfMark className="text-xl" />
        )}
        <span className="hidden text-sm font-medium text-slate-700 lg:inline">
          {user ? `@${user.username}` : 'Signed in'}
        </span>
        <button
          type="button"
          onClick={signOut}
          className="rounded-lg p-2 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
          aria-label="Sign out of Hugging Face"
          title="Sign out"
        >
          <LogOut className="h-4 w-4" />
        </button>
      </div>
    );
  }

  if (!canSignIn) return null;

  return (
    <button
      type="button"
      onClick={() => signIn({ returnTo: '#studio' })}
      className="btn-secondary whitespace-nowrap px-3 sm:px-4"
    >
      <HfMark />
      <span className="hidden sm:inline">Sign in with Hugging Face</span>
      <span className="sm:hidden">Sign in</span>
    </button>
  );
}
