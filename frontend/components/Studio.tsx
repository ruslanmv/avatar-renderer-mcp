'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, Download, Loader2, RefreshCw, Upload, Wand2 } from 'lucide-react';

import HfTokenConnect from './HfTokenConnect';
import { generateAvatar } from '../lib/gradioClient';
import { getHfToken } from '../lib/hfToken';
import { AVATARS, ENHANCEMENTS, QUALITY_MODES, SAMPLE_SCRIPT, VOICES } from '../lib/content';

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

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

export default function Studio({
  selectedAvatar,
  onSelectAvatar,
}: {
  selectedAvatar: string;
  onSelectAvatar: (id: string) => void;
}) {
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
  const [elapsed, setElapsed] = useState(0);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const preview = useRef<HTMLDivElement>(null);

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

  const useText = audioSource === 'tts';
  const missing = useText
    ? script.trim()
      ? null
      : 'Write the text the avatar should say.'
    : audioFile
      ? null
      : 'Choose an audio file.';

  const chooseSample = (id: string) => {
    onSelectAvatar(id);
    setAvatarFile(null);
  };

  const chooseUpload = (file: File | null) => {
    setError(null);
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

  const generate = async () => {
    if (isGenerating || missing) return;
    setIsGenerating(true);
    setError(null);
    setVideoUrl(null);
    preview.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    try {
      // Rendering happens on the Hugging Face Space. With a connected token it
      // runs on the visitor's own ZeroGPU quota.
      const url = await generateAvatar({
        image: avatarFile ?? (await loadSample()),
        audio: useText ? null : audioFile,
        text: useText ? script.trim() : '',
        voice,
        speed,
        quality: qualityMode,
        enhancements,
        hfToken: getHfToken() ?? undefined,
      });
      setVideoUrl(url);
    } catch (err) {
      setError(err instanceof Error && err.message ? err.message : 'The video could not be generated.');
    } finally {
      setIsGenerating(false);
    }
  };

  const toggleEnhancement = (id: string) =>
    setEnhancements((prev) => (prev.includes(id) ? prev.filter((e) => e !== id) : [...prev, id]));

  return (
    <section id="studio" className="border-y border-slate-200 bg-slate-50 py-20 sm:py-24">
      <div className="container-page">
        <p className="eyebrow">Create</p>
        <h2 className="section-title">Make your own video</h2>
        <p className="section-lead">
          Three steps. The video is rendered on a Hugging Face GPU Space and comes back as an MP4 you can download.
        </p>

        <div className="mt-12 grid items-start gap-8 lg:grid-cols-[1fr_24rem]">
          <div className="space-y-6">
            <Step n={1} title="Choose a face">
              <div className="grid grid-cols-3 gap-3 sm:grid-cols-5">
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
                      <span className="block truncate px-2 py-2 text-xs font-medium text-slate-900 sm:px-3 sm:text-sm" title={avatar.desc}>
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
                  <span className="block truncate px-2 py-2 text-xs font-medium text-slate-900 sm:px-3 sm:text-sm">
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
                    />
                    <p className="mt-1.5 text-xs text-slate-500">{script.trim().length} characters</p>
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
                    onChange={(e) => setAudioFile(e.target.files?.[0] ?? null)}
                    className="block w-full text-sm text-slate-600 file:mr-4 file:cursor-pointer file:rounded-lg file:border-0 file:bg-slate-900 file:px-4 file:py-2 file:text-sm file:font-semibold file:text-white hover:file:bg-slate-700"
                  />
                  <p className="mt-2 text-xs text-slate-500">
                    {audioFile ? `Selected: ${audioFile.name}` : 'WAV or MP3. The avatar will lip-sync to it.'}
                  </p>
                </div>
              )}
            </Step>

            <Step n={3} title="Options">
              <div className="grid gap-5 sm:grid-cols-2">
                <div>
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
                </div>
                <div>
                  <span className="label">Hugging Face quota</span>
                  <HfTokenConnect />
                </div>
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
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-white/85 text-center backdrop-blur-sm">
                  <Loader2 className="h-8 w-8 animate-spin text-indigo-600" aria-hidden="true" />
                  <p className="text-sm font-semibold text-slate-900">Rendering on the GPU…</p>
                  <p className="px-6 text-xs text-slate-600">
                    {elapsed} s. A first run can take a minute or two while the Space wakes up.
                  </p>
                </div>
              )}
            </div>

            {error && (
              <div role="alert" className="mt-4 flex gap-2.5 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <span className="break-words">{error}</span>
              </div>
            )}

            {videoUrl ? (
              <div className="mt-4 grid grid-cols-2 gap-3">
                <a href={videoUrl} target="_blank" rel="noreferrer" download className="btn-primary">
                  <Download className="h-4 w-4" /> Download
                </a>
                <button type="button" onClick={() => setVideoUrl(null)} className="btn-secondary">
                  <RefreshCw className="h-4 w-4" /> New video
                </button>
              </div>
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
