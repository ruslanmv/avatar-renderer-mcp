'use client';

// components/HfTokenConnect.tsx
// ---------------------------------------------------------------------------
// Lets a user connect their Hugging Face token so ZeroGPU inference runs on
// THEIR quota (passed to Client.connect). Token is stored only in localStorage.
// ---------------------------------------------------------------------------

import { useEffect, useState } from 'react';
import { Check, KeyRound } from 'lucide-react';
import { getHfToken, setHfToken, clearHfToken } from '../lib/hfToken';

export default function HfTokenConnect() {
  const [connected, setConnected] = useState(false);
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState('');
  const [invalid, setInvalid] = useState(false);

  useEffect(() => {
    setConnected(Boolean(getHfToken()));
  }, []);

  const connect = () => {
    const t = value.trim();
    if (!t.startsWith('hf_')) {
      setInvalid(true);
      return;
    }
    setHfToken(t);
    setConnected(true);
    setOpen(false);
    setInvalid(false);
    setValue('');
  };

  const disconnect = () => {
    clearHfToken();
    setConnected(false);
  };

  if (connected) {
    return (
      <div className="flex min-h-[2.75rem] items-center justify-between gap-3 rounded-lg border border-emerald-200 bg-emerald-50 px-3">
        <span className="flex items-center gap-1.5 text-sm font-medium text-emerald-800">
          <Check className="h-4 w-4" aria-hidden="true" /> Using your token
        </span>
        <button type="button" onClick={disconnect} className="text-sm font-medium text-slate-600 hover:text-slate-900">
          Disconnect
        </button>
      </div>
    );
  }

  if (!open) {
    return (
      <>
        <button type="button" onClick={() => setOpen(true)} className="btn-secondary w-full">
          <KeyRound className="h-4 w-4" aria-hidden="true" /> Use my own token
        </button>
        <p className="mt-1.5 text-xs text-slate-500">Optional. Renders on your own ZeroGPU quota.</p>
      </>
    );
  }

  return (
    <div>
      <div className="flex gap-2">
        <input
          type="password"
          value={value}
          onChange={(e) => {
            setValue(e.target.value);
            setInvalid(false);
          }}
          placeholder="hf_…"
          aria-label="Hugging Face access token"
          aria-invalid={invalid}
          autoComplete="off"
          className="field"
          onKeyDown={(e) => e.key === 'Enter' && connect()}
        />
        <button type="button" onClick={connect} className="btn-primary shrink-0">
          Connect
        </button>
      </div>
      <p className={`mt-1.5 text-xs ${invalid ? 'text-red-700' : 'text-slate-500'}`}>
        {invalid ? 'A Hugging Face token starts with “hf_”. ' : 'Kept in this browser only. '}
        <a
          href="https://huggingface.co/settings/tokens"
          target="_blank"
          rel="noreferrer"
          className="font-medium text-indigo-600 hover:text-indigo-800"
        >
          Get a token
        </a>
      </p>
    </div>
  );
}
