'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, Download, ExternalLink, Loader2, RefreshCw, Upload, Wand2, X } from 'lucide-react';

import HfMark from './HfMark';
import HfTokenConnect from './HfTokenConnect';
import { useAuth } from '../lib/auth';
import { HF_SPACE_PAGE, classifyError, generateAvatar, type RenderErrorKind, type RenderStage } from '../lib/gradioClient';
import { saveDraft, takeDraft } from '../lib/studioDraft';
import { AVATARS, ENHANCEMENTS, QUALITY_MODES, SAMPLE_SCRIPT, VOICES } from '../lib/content';

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
// About 40 seconds of speech: what one free render on the GPU Space accepts (45 s).
const MAX_SCRIPT_CHARS = 600;

const QUALITY_HINTS: Record<string, string> = {
  auto: 'The best engine the free GPU Space offers.',
  real_time: 'Quickest render, uses the least GPU time.',
  high_quality: 'Strict: it stops with an explanation rather than deliver a lower-quality video.',
};

interface Failure {
  kind: RenderErrorKind;
  detail: string;
  signedIn: boolean;
}

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <section className="card p-6 sm:p-7">
      <h3 className="flex items-center gap-3 text-lg font-semibold text-slate-900">
        <span className="flex h-7 w-7 items-center justify-center rounded-full bg-slate-900 text-sm font-semibold text-white">
          {n}
        </span>
        {title}
      </h3>
      <div className="mt-5">{children}</div>
    </section>
  );
}

/** Who pays for the GPU time: the visitor's Hugging Face account, or the guest allowance. */
function AccountPanel() {
  const { ready, isSignedIn, user, canSignIn, error, clearError, signIn, signOut } = useAuth();
  if (!ready) return <div className="mt-10 h-[5.5rem]" aria-hidden="true" />;

  if (isSignedIn) {
    return (
      <div className="mt-10 flex flex-col gap-3 rounded-2xl border border-emerald-200 bg-emerald-50 p-5 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3">
          {user?.avatarUrl ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={user.avatarUrl} alt="" className="h-10 w-10 rounded-full border border-emerald-200" />
          ) : (
            <HfMark className="text-3xl" />
          )}
          <div>
            <p className="font-semibold text-slate-900">
              Signed in{user ? ` as @${user.username}` : ' with Hugging Face'}
              {user?.isPro && (
                <span className="ml-2 rounded-full bg-indigo-600 px-2 py-0.5 align-middle text-xs font-semibold text-white">PRO</span>
              )}
            </p>
            <p className="text-sm text-slate-600">Your videos render on your own free daily GPU time on Hugging Face.</p>
          </div>
        </div>
        <button type="button" onClick={signOut} className="btn-secondary shrink-0">
          Sign out
        </button>
      </div>
    );
  }

  return (
    <div className="card mt-10 p-5">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex gap-3">
          <HfMark className="mt-0.5 text-3xl" />
          <div>
            <p className="font-semibold text-slate-900">Free for everyone</p>
            <p className="mt-0.5 max-w-2xl text-sm leading-relaxed text-slate-600">
              {canSignIn
                ? 'Sign in with your Hugging Face account and your videos render on your own free daily GPU time — no credit card, and you can create an account on the way. Or try it as a guest on a small shared allowance.'
                : 'Add a Hugging Face access token and your videos render on your own free daily GPU time. Or try it as a guest on a small shared allowance.'}
            </p>
          </div>
        </div>
        {canSignIn && (
          <button type="button" onClick={() => signIn()} className="btn-secondary shrink-0">
            <HfMark /> Sign in with Hugging Face
          </button>
        )}
      </div>

      {error && (
        <p role="alert" className="mt-3 flex items-center gap-2 text-sm text-red-700">
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          {error}
          <button type="button" onClick={clearError} className="text-slate-500 hover:text-slate-800" aria-label="Dismiss">
            <X className="h-4 w-4" />
          </button>
        </p>
      )}

      {canSignIn ? (
        <details className="mt-3">
          <summary className="cursor-pointer text-sm font-medium text-slate-600 hover:text-slate-900">
            Use an access token instead
          </summary>
          <div className="mt-3 max-w-md">
            <HfTokenConnect />
          </div>
        </details>
      ) : (
        <div className="mt-4 max-w-md">
          <HfTokenConnect />
        </div>
      )}
    </div>
  );
}

function stageText(stage: RenderStage | null): { title: string; detail: string | null } {
  switch (stage?.kind) {
    case 'waking':
      return { title: 'Starting the GPU Space…', detail: 'After a quiet period this takes a minute or two.' };
    case 'queued':
      return {
        title: stage.ahead > 0 ? `In line: ${stage.ahead} ahead of you` : 'You are next in line',
        detail: stage.eta ? `About ${Math.max(1, Math.round(stage.eta))} s to go.` : 'Free GPUs are shared; it is worth the wait.',
      };
    case 'rendering':
      return { title: stage.desc ? `${stage.desc}…` : 'Rendering on the GPU…', detail: null };
    default:
      return { title: 'Connecting to the GPU…', detail: null };
  }
}

function failureText(f: Failure): { title: string; body: string } {
  switch (f.kind) {
    case 'quota':
      return f.signedIn
        ? {
            title: 'You have used today’s free GPU time',
            body: 'It refills 24 hours after your first render of the day, and a shorter script needs less of it. Hugging Face PRO accounts get eight times more.',
          }
        : {
            title: 'Today’s free guest GPU time is used up',
            body: 'Sign in with Hugging Face and the video renders on your own free daily GPU time instead.',
          };
    case 'busy':
      return { title: 'All free GPUs are busy right now', body: 'Please try again in a minute.' };
    case 'too_long':
      return { title: 'The render ran out of GPU time', body: 'Try a shorter script — up to about 40 seconds of speech works best.' };
    case 'auth':
      return { title: 'Please sign in again', body: 'Hugging Face no longer accepts the sign-in this page had.' };
    case 'space_down':
      return {
        title: 'The video service is not available right now',
        body: 'The GPU Space may be restarting after an update. Please try again in a few minutes.',
      };
    case 'input':
      return { title: 'Please check your input', body: '' };
    default:
      return { title: 'The video could not be generated', body: '' };
  }
}

export default function Studio({
  selectedAvatar,
  onSelectAvatar,
}: {
  selectedAvatar: string;
  onSelectAvatar: (id: string) => void;
}) {
  const auth = useAuth();
  const [avatarFile, setAvatarFile] = useState<File | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [script, setScript] = useState(SAMPLE_SCRIPT);
  const [audioSource, setAudioSource] = useState<'tts' | 'upload'>('tts');
  const [voice, setVoice] = useState(VOICES[0][0]);
  const [speed, setSpeed] = useState(0);
  const [qualityMode, setQualityMode] = useState('auto');
  const [enhancements, setEnhancements] = useState<string[]>(
    ENHANCEMENTS.filter((e) => !e.extra).map((e) => e.id),
  );

  const [isGenerating, setIsGenerating] = useState(false);
  const [stage, setStage] = useState<RenderStage | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [renderedAs, setRenderedAs] = useState<'account' | 'guest' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [autoStart, setAutoStart] = useState(false);
  const preview = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);

  const sample = AVATARS.find((a) => a.id === selectedAvatar) ?? AVATARS[0];

  // A picture the visitor uploaded is shown from memory; the address is released when it changes.
  const uploadedUrl = useMemo(() => (avatarFile ? URL.createObjectURL(avatarFile) : null), [avatarFile]);
  useEffect(() => () => {
    if (uploadedUrl) URL.revokeObjectURL(uploadedUrl);
  }, [uploadedUrl]);

  useEffect(() => {
    if (!isGenerating) return;
    const started = Date.now();
    setElapsed(0);
    const timer = setInterval(() => setElapsed(Math.round((Date.now() - started) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [isGenerating]);

  // Keep the form when the visitor leaves to sign in, from here or from the header.
  const form = useRef({ fields: { avatar: sample.id, script, audioSource, voice, speed, qualityMode, enhancements }, avatarFile, audioFile });
  form.current = { fields: { avatar: sample.id, script, audioSource, voice, speed, qualityMode, enhancements }, avatarFile, audioFile };
  const { setBeforeSignIn, ready, takeIntent } = auth;
  useEffect(() => {
    setBeforeSignIn(() => saveDraft(form.current.fields, form.current.avatarFile, form.current.audioFile));
    return () => setBeforeSignIn(null);
  }, [setBeforeSignIn]);

  // Back from signing in: restore the form, and start the render that was asked for.
  useEffect(() => {
    if (!ready) return;
    const intent = takeIntent();
    takeDraft().then((draft) => {
      if (!draft) return;
      onSelectAvatar(draft.avatar);
      setScript(draft.script);
      setAudioSource(draft.audioSource);
      setVoice(draft.voice);
      setSpeed(draft.speed);
      setQualityMode(draft.qualityMode);
      setEnhancements(draft.enhancements);
      setAvatarFile(draft.image);
      setAudioFile(draft.audio);
      const lost = [draft.imageDropped && 'picture', draft.audioDropped && 'audio file'].filter(Boolean);
      if (lost.length) {
        setNotice(`Your ${lost.join(' and ')} was too large to keep while you signed in. Please add it again.`);
      } else if (intent === 'generate') {
        setAutoStart(true);
      }
    });
    // Runs once, when the sign-in state is known.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready]);

  const useText = audioSource === 'tts';
  const scriptLength = script.trim().length;
  const missing = useText
    ? !scriptLength
      ? 'Write the text the avatar should say.'
      : scriptLength > MAX_SCRIPT_CHARS
        ? `Shorten the script to ${MAX_SCRIPT_CHARS} characters or fewer.`
        : null
    : audioFile
      ? null
      : 'Choose an audio file.';

  const chooseSample = (id: string) => {
    onSelectAvatar(id);
    setAvatarFile(null);
    setNotice(null);
  };

  const chooseUpload = (file: File | null) => {
    setError(null);
    setNotice(null);
    if (file && file.size > MAX_IMAGE_BYTES) {
      setError('That picture is larger than 10 MB. Please choose a smaller one.');
      return;
    }
    setAvatarFile(file);
  };

  const loadSample = async (): Promise<File> => {
    const response = await fetch(sample.img);
    if (!response.ok) throw new Error(`Could not load the sample picture “${sample.name}”.`);
    const blob = await response.blob();
    return new File([blob], `${sample.id}.jpg`, { type: blob.type || 'image/jpeg' });
  };

  const generate = useCallback(async () => {
    if (isGenerating || missing) return;
    const token = auth.currentToken();
    const controller = new AbortController();
    abort.current = controller;
    setIsGenerating(true);
    setStage({ kind: 'connecting' });
    setError(null);
    setFailure(null);
    setNotice(null);
    setVideoUrl(null);
    preview.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    try {
      // Rendering happens on the Hugging Face Space; with a token, on the visitor's own ZeroGPU quota.
      const url = await generateAvatar({
        image: avatarFile ?? (await loadSample()),
        audio: useText ? null : audioFile,
        text: useText ? script.trim() : '',
        voice,
        speed,
        quality: qualityMode,
        enhancements,
        hfToken: token,
        onStage: setStage,
        signal: controller.signal,
      });
      setVideoUrl(url);
      setRenderedAs(token ? 'account' : 'guest');
    } catch (err) {
      const e = classifyError(err);
      if (e.kind !== 'cancelled') {
        if (e.kind === 'auth' && token) auth.expire('Hugging Face no longer accepts your sign-in. Please sign in again.');
        setFailure({ kind: e.kind, detail: e.message, signedIn: Boolean(token) });
      }
    } finally {
      abort.current = null;
      setIsGenerating(false);
      setStage(null);
    }
    // loadSample reads `sample`, which `selectedAvatar` drives.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isGenerating, missing, auth, avatarFile, audioFile, useText, script, voice, speed, qualityMode, enhancements, selectedAvatar]);

  // "Sign in & create": once the form is back, render without another click.
  useEffect(() => {
    if (!autoStart || !auth.isSignedIn) return;
    setAutoStart(false);
    if (!missing) generate();
  }, [autoStart, auth.isSignedIn, missing, generate]);

  const signInAndCreate = () => auth.signIn({ intent: 'generate' });

  const toggleEnhancement = (id: string) =>
    setEnhancements((prev) => (prev.includes(id) ? prev.filter((e) => e !== id) : [...prev, id]));

  const offerSignIn = auth.ready && !auth.isSignedIn && auth.canSignIn;
  const { title: stageTitle, detail: stageDetail } = stageText(stage);
  const failed = failure ? failureText(failure) : null;
  const failureDetail = failure && (failure.kind === 'quota' || failure.kind === 'input' || failure.kind === 'failed') ? failure.detail : null;

  return (
    <section id="studio" className="border-y border-slate-200 bg-slate-50 py-20 sm:py-24">
      <div className="container-page">
        <p className="eyebrow">Create</p>
        <h2 className="section-title">Make your own video — free</h2>
        <p className="section-lead">
          Three steps. The video is rendered on a Hugging Face GPU Space and comes back as an MP4 you can download.
        </p>

        <AccountPanel />

        <div className="mt-8 grid items-start gap-8 lg:grid-cols-[1fr_24rem]">
          <div className="space-y-6">
            <Step n={1} title="Choose a face">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {AVATARS.map((avatar) => {
                  const active = !avatarFile && avatar.id === sample.id;
                  return (
                    <button
                      key={avatar.id}
                      type="button"
                      onClick={() => chooseSample(avatar.id)}
                      aria-pressed={active}
                      className={`overflow-hidden rounded-xl border bg-white text-left transition ${
                        active ? 'border-indigo-600 ring-2 ring-indigo-600' : 'border-slate-200 hover:border-slate-400'
                      }`}
                    >
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={avatar.img} alt="" className="aspect-square w-full object-cover" loading="lazy" />
                      <span className="block truncate px-3 py-2 text-sm font-medium text-slate-900" title={avatar.desc}>
                        {avatar.name}
                      </span>
                    </button>
                  );
                })}

                <label
                  className={`flex cursor-pointer flex-col overflow-hidden rounded-xl border bg-white transition focus-within:ring-2 focus-within:ring-indigo-500 ${
                    avatarFile ? 'border-indigo-600 ring-2 ring-indigo-600' : 'border-dashed border-slate-300 hover:border-slate-500'
                  }`}
                >
                  <span className="flex aspect-square w-full items-center justify-center bg-slate-50">
                    {uploadedUrl ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={uploadedUrl} alt="" className="h-full w-full object-cover" />
                    ) : (
                      <Upload className="h-6 w-6 text-slate-400" aria-hidden="true" />
                    )}
                  </span>
                  <span className="block truncate px-3 py-2 text-sm font-medium text-slate-900">
                    {avatarFile ? avatarFile.name : 'Upload'}
                  </span>
                  <input
                    type="file"
                    className="sr-only"
                    accept="image/png, image/jpeg"
                    onChange={(e) => chooseUpload(e.target.files?.[0] ?? null)}
                  />
                </label>
              </div>
              <p className="mt-4 text-sm text-slate-500">
                Upload a PNG or JPG up to 10 MB. A clear, front-facing face works best. Only use a picture of a person
                who has agreed to it.
              </p>
            </Step>

            <Step n={2} title="Add the words">
              <div role="tablist" aria-label="Audio source" className="inline-flex rounded-lg border border-slate-300 bg-white p-1">
                {(
                  [
                    ['tts', 'Type a script'],
                    ['upload', 'Upload audio'],
                  ] as const
                ).map(([value, label]) => (
                  <button
                    key={value}
                    type="button"
                    role="tab"
                    aria-selected={audioSource === value}
                    onClick={() => setAudioSource(value)}
                    className={`rounded-md px-4 py-1.5 text-sm font-medium transition-colors ${
                      audioSource === value ? 'bg-slate-900 text-white' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {useText ? (
                <div className="mt-5 space-y-5">
                  <div>
                    <div className="flex items-baseline justify-between">
                      <label htmlFor="script" className="label">
                        Script
                      </label>
                      <button
                        type="button"
                        onClick={() => setScript(SAMPLE_SCRIPT)}
                        className="text-sm font-medium text-indigo-600 hover:text-indigo-800"
                      >
                        Use the sample text
                      </button>
                    </div>
                    <textarea
                      id="script"
                      value={script}
                      onChange={(e) => setScript(e.target.value)}
                      rows={5}
                      className="field resize-y leading-relaxed"
                      placeholder="What should the avatar say?"
                      aria-describedby="script-count"
                    />
                    <p
                      id="script-count"
                      className={`mt-1.5 text-xs ${scriptLength > MAX_SCRIPT_CHARS ? 'font-medium text-red-700' : 'text-slate-500'}`}
                    >
                      {scriptLength} / {MAX_SCRIPT_CHARS} characters · short scripts render fastest
                    </p>
                  </div>

                  <div className="grid gap-5 sm:grid-cols-2">
                    <div>
                      <label htmlFor="voice" className="label">
                        Voice
                      </label>
                      <select id="voice" value={voice} onChange={(e) => setVoice(e.target.value)} className="field">
                        {VOICES.map(([id, label]) => (
                          <option key={id} value={id}>
                            {label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label htmlFor="speed" className="label">
                        Speaking speed: {speed > 0 ? `+${speed}` : speed}%
                      </label>
                      <input
                        id="speed"
                        type="range"
                        min={-50}
                        max={50}
                        step={5}
                        value={speed}
                        onChange={(e) => setSpeed(parseInt(e.target.value, 10))}
                        className="mt-2.5 w-full accent-indigo-600"
                      />
                    </div>
                  </div>
                </div>
              ) : (
                <div className="mt-5">
                  <label htmlFor="audio" className="label">
                    Audio file
                  </label>
                  <input
                    id="audio"
                    type="file"
                    accept="audio/*"
                    onChange={(e) => {
                      setAudioFile(e.target.files?.[0] ?? null);
                      setNotice(null);
                    }}
                    className="block w-full text-sm text-slate-600 file:mr-4 file:cursor-pointer file:rounded-lg file:border-0 file:bg-slate-900 file:px-4 file:py-2 file:text-sm file:font-semibold file:text-white hover:file:bg-slate-700"
                  />
                  <p className="mt-2 text-xs text-slate-500">
                    {audioFile ? `Selected: ${audioFile.name}` : 'WAV or MP3, up to 45 seconds. The avatar will lip-sync to it.'}
                  </p>
                </div>
              )}
            </Step>

            <Step n={3} title="Options">
              <div className="max-w-sm">
                <label htmlFor="quality" className="label">
                  Quality
                </label>
                <select id="quality" value={qualityMode} onChange={(e) => setQualityMode(e.target.value)} className="field">
                  {QUALITY_MODES.map(([id, label]) => (
                    <option key={id} value={id}>
                      {label}
                    </option>
                  ))}
                </select>
                {QUALITY_HINTS[qualityMode] && <p className="mt-1.5 text-xs text-slate-500">{QUALITY_HINTS[qualityMode]}</p>}
              </div>

              <fieldset className="mt-6">
                <legend className="label">Motion</legend>
                <div className="flex flex-wrap gap-x-6 gap-y-2">
                  {ENHANCEMENTS.filter((e) => !e.extra).map((e) => (
                    <label key={e.id} className="flex items-center gap-2 text-sm text-slate-700">
                      <input
                        type="checkbox"
                        checked={enhancements.includes(e.id)}
                        onChange={() => toggleEnhancement(e.id)}
                        className="h-4 w-4 rounded border-slate-300 accent-indigo-600"
                      />
                      {e.label}
                    </label>
                  ))}
                </div>
              </fieldset>

              <details className="mt-6 rounded-lg border border-slate-200 bg-slate-50 px-4 py-3">
                <summary className="cursor-pointer text-sm font-medium text-slate-700">Experimental models</summary>
                <p className="mt-2 text-xs text-slate-500">
                  These need extra models on the backend and have no effect where they are not installed.
                </p>
                <div className="mt-3 flex flex-wrap gap-x-6 gap-y-2">
                  {ENHANCEMENTS.filter((e) => e.extra).map((e) => (
                    <label key={e.id} className="flex items-center gap-2 text-sm text-slate-700">
                      <input
                        type="checkbox"
                        checked={enhancements.includes(e.id)}
                        onChange={() => toggleEnhancement(e.id)}
                        className="h-4 w-4 rounded border-slate-300 accent-indigo-600"
                      />
                      {e.label}
                    </label>
                  ))}
                </div>
              </details>
            </Step>
          </div>

          {/* Preview and result stay next to the controls. */}
          <aside ref={preview} className="card p-5 lg:sticky lg:top-24" aria-live="polite">
            <div className="relative overflow-hidden rounded-xl bg-slate-100">
              {videoUrl ? (
                <video src={videoUrl} className="aspect-square w-full bg-black object-contain" controls autoPlay playsInline />
              ) : (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={uploadedUrl ?? sample.img}
                  alt={avatarFile ? 'Your picture' : `Sample avatar: ${sample.name}`}
                  className="aspect-square w-full object-cover"
                />
              )}
              {isGenerating && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-white/90 px-6 text-center backdrop-blur-sm">
                  <Loader2 className="h-8 w-8 animate-spin text-indigo-600" aria-hidden="true" />
                  <p className="text-sm font-semibold text-slate-900">{stageTitle}</p>
                  {stageDetail && <p className="text-xs text-slate-600">{stageDetail}</p>}
                  <p className="text-xs tabular-nums text-slate-500">{elapsed} s</p>
                  <button
                    type="button"
                    onClick={() => abort.current?.abort()}
                    className="mt-1 text-xs font-medium text-slate-600 underline hover:text-slate-900"
                  >
                    Cancel
                  </button>
                </div>
              )}
            </div>

            {error && (
              <div role="alert" className="mt-4 flex gap-2.5 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <span className="break-words">{error}</span>
              </div>
            )}

            {notice && (
              <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">{notice}</div>
            )}

            {failed && failure && (
              <div role="alert" className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-900">
                <p className="flex gap-2 font-semibold">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                  {failed.title}
                </p>
                {failed.body && <p className="mt-1 pl-6">{failed.body}</p>}
                {failureDetail && <p className="mt-1 break-words pl-6 text-xs text-red-800/80">{failureDetail}</p>}
                <div className="mt-3 flex flex-wrap gap-2 pl-6">
                  {(failure.kind === 'auth' || (failure.kind === 'quota' && !failure.signedIn)) && auth.canSignIn && (
                    <button type="button" onClick={signInAndCreate} className="btn-primary px-3 py-1.5">
                      <HfMark /> Sign in and try again
                    </button>
                  )}
                  {(failure.kind === 'busy' || failure.kind === 'too_long' || failure.kind === 'failed' || failure.kind === 'space_down') && (
                    <button type="button" onClick={generate} className="btn-secondary px-3 py-1.5">
                      <RefreshCw className="h-4 w-4" /> Try again
                    </button>
                  )}
                  {failure.kind === 'space_down' && (
                    <a href={HF_SPACE_PAGE} target="_blank" rel="noreferrer" className="btn-secondary px-3 py-1.5">
                      Space status <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  )}
                </div>
              </div>
            )}

            {videoUrl ? (
              <>
                <div className="mt-4 grid grid-cols-2 gap-3">
                  <a href={videoUrl} target="_blank" rel="noreferrer" download className="btn-primary">
                    <Download className="h-4 w-4" /> Download
                  </a>
                  <button type="button" onClick={() => setVideoUrl(null)} className="btn-secondary">
                    <RefreshCw className="h-4 w-4" /> New video
                  </button>
                </div>
                <p className="mt-3 text-center text-xs text-slate-500">
                  {renderedAs === 'account'
                    ? 'Rendered on your free Hugging Face GPU time.'
                    : 'Rendered as a guest. Sign in to use your own free daily GPU time.'}
                </p>
              </>
            ) : offerSignIn ? (
              <>
                <button
                  type="button"
                  onClick={signInAndCreate}
                  disabled={isGenerating || Boolean(missing)}
                  className="btn-primary mt-4 w-full py-3 text-base"
                >
                  <HfMark /> Sign in with Hugging Face &amp; create
                </button>
                <button
                  type="button"
                  onClick={generate}
                  disabled={isGenerating || Boolean(missing)}
                  className="btn-secondary mt-2 w-full"
                >
                  {isGenerating ? <Loader2 className="h-4 w-4 animate-spin" /> : <Wand2 className="h-4 w-4" />}
                  {isGenerating ? 'Generating…' : 'Create as a guest'}
                </button>
                <p className="mt-3 text-center text-xs text-slate-500">
                  {missing ?? 'Free either way. Signed in, the video uses your own daily GPU time; guests share a small allowance.'}
                </p>
              </>
            ) : (
              <>
                <button
                  type="button"
                  onClick={generate}
                  disabled={isGenerating || Boolean(missing)}
                  className="btn-primary mt-4 w-full py-3 text-base"
                >
                  {isGenerating ? <Loader2 className="h-4 w-4 animate-spin" /> : <Wand2 className="h-4 w-4" />}
                  {isGenerating ? 'Generating…' : 'Generate video'}
                </button>
                <p className="mt-3 text-center text-xs text-slate-500">
                  {missing ??
                    `${avatarFile ? 'Your picture' : sample.name} · ${
                      useText ? VOICES.find(([id]) => id === voice)?.[1] ?? voice : audioFile?.name
                    }`}
                </p>
              </>
            )}
          </aside>
        </div>
      </div>
    </section>
  );
}
