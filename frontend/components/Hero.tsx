'use client';

import { useRef, useState } from 'react';
import { ArrowRight, Check, Play } from 'lucide-react';
import HfMark from './HfMark';
import { useAuth } from '../lib/auth';
import { SHOWCASE, VOICES } from '../lib/content';

const LANGUAGES = new Set(VOICES.map(([id]) => id.slice(0, 2))).size;

const FACTS = [
  'Free, on Hugging Face GPUs',
  `${VOICES.length} voices in ${LANGUAGES} languages`,
  'Open source, Apache-2.0',
];

export default function Hero() {
  const clip = SHOWCASE[0];
  const { ready, isSignedIn, canSignIn, user, signIn } = useAuth();
  const video = useRef<HTMLVideoElement>(null);
  const [playing, setPlaying] = useState(false);

  // The clip is a still picture until the visitor asks for it; it plays once, with sound.
  const play = () => {
    document.querySelectorAll('video').forEach((v) => {
      if (v !== video.current) v.pause();
    });
    setPlaying(true);
    video.current?.play().catch(() => setPlaying(false));
  };

  // Back to the still picture when it is over.
  const finished = () => {
    setPlaying(false);
    video.current?.load();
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
              Create a video — free <ArrowRight className="h-4 w-4" />
            </a>
            {ready && !isSignedIn && canSignIn ? (
              <button type="button" onClick={() => signIn()} className="btn-secondary px-5 py-3 text-base">
                <HfMark /> Sign in with Hugging Face
              </button>
            ) : (
              <a href="#showcase" className="btn-secondary px-5 py-3 text-base">
                Watch examples
              </a>
            )}
          </div>
          <p className="mt-3 text-sm text-slate-500">
            {ready && isSignedIn
              ? `Signed in${user ? ` as @${user.username}` : ''}: your videos render on your own free daily GPU time.`
              : 'Sign in with your Hugging Face account to render on your own free daily GPU time, or try it as a guest.'}
          </p>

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
                playsInline
                preload="none"
                controls={playing}
                onPlay={() => setPlaying(true)}
                onEnded={finished}
                aria-label={`Example: ${clip.title}`}
              />
              {!playing && (
                <button
                  type="button"
                  onClick={play}
                  className="absolute bottom-4 right-4 inline-flex items-center gap-2 rounded-full bg-white/95 px-4 py-2 text-sm font-medium text-slate-900 shadow-md transition-colors hover:bg-white"
                >
                  <Play className="h-4 w-4 fill-current" aria-hidden="true" />
                  Play example ({Math.round(clip.seconds)} s)
                </button>
              )}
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
