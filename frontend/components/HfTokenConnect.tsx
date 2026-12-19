'use client';

// components/HfTokenConnect.tsx
// ---------------------------------------------------------------------------
// Alternative to "Sign in with Hugging Face": paste an access token so renders
// run on the visitor's own ZeroGPU quota. Needed on addresses where OAuth
// sign-in cannot work (plain localhost); optional everywhere else. The token is
// kept in this browser only (lib/hfAuth.ts).
// ---------------------------------------------------------------------------

import { useState } from 'react';
import { Loader2 } from 'lucide-react';
import { useAuth } from '../lib/auth';

export default function HfTokenConnect() {
  const { connectToken } = useAuth();
  const [value, setValue] = useState('');
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const connect = async () => {
    setBusy(true);
    setProblem(null);
    try {
      await connectToken(value);
      setValue('');
    } catch (err) {
      setProblem(err instanceof Error ? err.message : 'That token could not be used.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="flex gap-2">
        <input
          type="password"
          value={value}
          onChange={(e) => {
            setValue(e.target.value);
            setProblem(null);
          }}
          placeholder="hf_…"
          aria-label="Hugging Face access token"
          aria-invalid={Boolean(problem)}
          autoComplete="off"
          className="field"
          onKeyDown={(e) => e.key === 'Enter' && value.trim() && connect()}
        />
        <button type="button" onClick={connect} disabled={busy || !value.trim()} className="btn-primary shrink-0">
          {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
          Use token
        </button>
      </div>
      <p className={`mt-1.5 text-xs ${problem ? 'text-red-700' : 'text-slate-500'}`}>
        {problem ? `${problem} ` : 'A read token is enough. It is kept in this browser only. '}
        <a
          href="https://huggingface.co/settings/tokens"
          target="_blank"
          rel="noreferrer"
          className="font-medium text-indigo-600 hover:text-indigo-800"
        >
          Create a token
        </a>
      </p>
    </div>
  );
}
