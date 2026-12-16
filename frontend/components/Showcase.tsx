'use client';

import { useRef, useState } from 'react';
import { Play } from 'lucide-react';
import { AVATARS, SHOWCASE, type ShowcaseClip } from '../lib/content';

function describe(clips: ShowcaseClip[]): string {
  const c = clips[0];
  if (!c) return '';
  const where = c.device === 'cuda' ? 'a GPU' : 'a CPU';
  const restore = clips.every((x) => x.restore === 'gfpgan') ? ' with GFPGAN mouth restoration' : '';
  return `Rendered by this repository’s ${c.engine} engine${restore} on ${where}.`;
}

export default function Showcase({ onUseAvatar }: { onUseAvatar: (id: string) => void }) {
  const videos = useRef<Record<string, HTMLVideoElement | null>>({});
  const [started, setStarted] = useState<Record<string, boolean>>({});

  const play = (id: string) => {
    // One voice at a time: this stops the other examples and the clip at the top of the page.
    document.querySelectorAll('video').forEach((v) => {
      if (v !== videos.current[id]) v.pause();
    });
    setStarted((s) => ({ ...s, [id]: true }));
    videos.current[id]?.play().catch(() => undefined);
  };

  return (
    <section id="showcase" className="py-20 sm:py-24">
      <div className="container-page">
        <p className="eyebrow">Examples</p>
        <h2 className="section-title">See it speak</h2>
        <p className="section-lead">
          Each clip is one still portrait and a short script. The voice, the lip movement, the blinks and the gestures
          are generated.
        </p>

        <div className="mt-12 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
          {SHOWCASE.map((clip) => {
            const canUse = AVATARS.some((a) => a.id === clip.avatar);
            return (
              <article key={clip.id} className="card flex flex-col overflow-hidden">
                <div className="relative bg-slate-100">
                  <video
                    ref={(el) => {
                      videos.current[clip.id] = el;
                    }}
                    className="aspect-square w-full object-cover"
                    src={clip.video}
                    poster={clip.poster}
                    preload="none"
                    playsInline
                    controls={Boolean(started[clip.id])}
                    onPlay={() => play(clip.id)}
                  />
                  {!started[clip.id] && (
                    <button
                      type="button"
                      onClick={() => play(clip.id)}
                      className="group absolute inset-0 flex items-center justify-center focus-visible:ring-inset"
                      aria-label={`Play “${clip.title}” (${Math.round(clip.seconds)} seconds, with sound)`}
                    >
                      <span className="flex h-14 w-14 items-center justify-center rounded-full bg-white/95 text-slate-900 shadow-lg transition-transform group-hover:scale-105">
                        <Play className="ml-0.5 h-6 w-6 fill-current" />
                      </span>
                      <span className="absolute bottom-3 right-3 rounded-md bg-slate-900/75 px-2 py-0.5 text-xs font-medium text-white">
                        0:{String(Math.round(clip.seconds)).padStart(2, '0')}
                      </span>
                    </button>
                  )}
                </div>

                <div className="flex flex-1 flex-col p-5">
                  <h3 className="text-base font-semibold text-slate-900">{clip.title}</h3>
                  <p className="mt-0.5 text-sm text-slate-500">{clip.language}</p>
                  <p className="mt-3 flex-1 text-sm leading-relaxed text-slate-600">“{clip.script}”</p>
                  {canUse && (
                    <button
                      type="button"
                      onClick={() => onUseAvatar(clip.avatar)}
                      className="mt-4 self-start text-sm font-semibold text-indigo-600 hover:text-indigo-800"
                    >
                      Use this avatar →
                    </button>
                  )}
                </div>
              </article>
            );
          })}
        </div>

        <p className="mt-8 text-sm text-slate-500">
          {describe(SHOWCASE)} The portraits are generated images, not photographs of real people.
        </p>
      </div>
    </section>
  );
}
