'use client';

// components/HuggingFaceLogin.tsx
// ---------------------------------------------------------------------------
// Sign-in widget driven by the shared auth context (lib/auth.tsx).
//
//  • logged out → "Sign in with Hugging Face"
//  • logged in  → "@username" + "Sign out" (and a one-time welcome on signup)
//  • auth disabled on the backend → renders nothing, so the same build works
//    against an open dev backend and a protected production backend.
// ---------------------------------------------------------------------------

import { LogIn, LogOut } from 'lucide-react';
import { useAuth } from '../lib/auth';

export default function HuggingFaceLogin() {
  const { loading, authEnabled, isAuthenticated, user, justSignedUp, login, logout } = useAuth();

  // Hide entirely while loading or when auth is turned off on the backend.
  if (loading || !authEnabled) return null;

  if (isAuthenticated) {
    return (
      <div className="flex items-center gap-3">
        <span className="hidden text-sm text-slate-600 sm:inline">
          {justSignedUp ? 'Welcome, ' : ''}
          {user?.username ? `@${user.username}` : 'Signed in'}
        </span>
        <button
          onClick={logout}
          className="btn-secondary"
        >
          <LogOut size={15} />
          Sign out
        </button>
      </div>
    );
  }

  return (
    <button
      onClick={login}
      className="btn-secondary"
    >
      <LogIn size={16} />
      <span className="hidden sm:inline">Sign in with Hugging Face</span>
      <span className="sm:hidden">Sign in</span>
    </button>
  );
}
