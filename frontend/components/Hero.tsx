'use client';

import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Check, Volume2, VolumeX } from 'lucide-react';
import { SHOWCASE, VOICES } from '../lib/content';

const LANGUAGES = new Set(VOICES.map(([id]) => id.slice(0, 2))).size;

const FACTS = [
  'Open source, Apache-2.0',
  `${VOICES.length} voices in ${LANGUAGES} languages`,
  'No GPU needed on your side',
];

export default function Hero() {
  const clip = SHOWCASE[0];
  const video = useRef<HTMLVideoElement>(null);
  const [muted, setMuted] = useState(true);

  // Plays silently on its own, unless the visitor asked for less motion.
  useEffect(() => {
    const v = video.current;
    if (!v || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    v.play().catch(() => undefined);
  }, []);

  const toggleSound = () => {
    const v = video.current;
    if (!v) return;
    v.muted = !v.muted;
    setMuted(v.muted);
    if (!v.muted) {
      v.currentTime = 0;
      v.play().catch(() => undefined);
    }
  };

  return (
    <section id="top" className="border-b border-slate-200 bg-gradient-to-b from-slate-50 to-white">
      <div className="container-page grid items-center gap-12 py-16 lg:grid-cols-[1.1fr_0.9fr] lg:gap-16 lg:py-24">
        <div>
          <p className="eyebrow">Talking avatars</p>
          <h1 className="mt-3 text-4xl font-semibold leading-[1.1] tracking-tight text-slate-900 sm:text-5xl lg:text-6xl">
            Turn one picture into a presenter that speaks your script
          </h1>
          <p className="mt-6 max-w-xl text-lg leading-relaxed text-slate-600">
            Choose a face, type what it should say and pick a voice. Avatar Renderer MCP animates the portrait with
            lip-sync, blinks and natural movement, and gives you an MP4.
          </p>

          <div className="mt-8 flex flex-wrap gap-3">
            <a href="#studio" className="btn-primary px-5 py-3 text-base">
              Create a video <ArrowRight className="h-4 w-4" />
            </a>
            <a href="#showcase" className="btn-secondary px-5 py-3 text-base">
              Watch examples
            </a>
          </div>

          <ul className="mt-10 flex flex-wrap gap-x-6 gap-y-2 text-sm text-slate-600">
            {FACTS.map((fact) => (
              <li key={fact} className="flex items-center gap-2">
                <Check className="h-4 w-4 text-indigo-600" aria-hidden="true" />
                {fact}
              </li>
            ))}
          </ul>
        </div>

        {clip && (
          <figure className="mx-auto w-full max-w-md lg:max-w-none">
            <div className="relative overflow-hidden rounded-3xl border border-slate-200 bg-slate-100 shadow-xl shadow-slate-900/10">
              <video
                ref={video}
                className="aspect-square w-full object-cover"
                src={clip.video}
                poster={clip.poster}
                muted
                loop
                playsInline
                preload="metadata"
                aria-label={`Example: ${clip.title}`}
              />
              <button
                type="button"
                onClick={toggleSound}
                className="absolute bottom-4 right-4 inline-flex items-center gap-2 rounded-full bg-white/95 px-3.5 py-2 text-sm font-medium text-slate-900 shadow-md transition-colors hover:bg-white"
                aria-pressed={!muted}
              >
                {muted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
                {muted ? 'Play with sound' : 'Mute'}
              </button>
            </div>
            <figcaption className="mt-3 text-center text-sm text-slate-500">
              Made from one generated portrait and three sentences. Nothing was filmed.
            </figcaption>
          </figure>
        )}
      </div>
    </section>
  );
}
