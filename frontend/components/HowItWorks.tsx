import { ArrowRight, AudioLines, Clapperboard, Github, ImageIcon } from 'lucide-react';
import { HF_SPACE } from '../lib/gradioClient';
import { REPO_URL } from '../lib/content';

const STEPS = [
  {
    icon: ImageIcon,
    title: 'One picture',
    text: 'Pick a sample avatar or upload a portrait. A clear, front-facing face is all the renderer needs.',
  },
  {
    icon: AudioLines,
    title: 'A voice',
    text: 'Your script is spoken by a neural voice in the language you pick, or you upload a recording of your own.',
  },
  {
    icon: Clapperboard,
    title: 'The video',
    text: 'Lip movement is generated from the audio and blended into the portrait. You get an MP4 to download.',
  },
];

const spaceUrl = /^https?:\/\//.test(HF_SPACE) ? HF_SPACE : `https://huggingface.co/spaces/${HF_SPACE}`;

export default function HowItWorks() {
  return (
    <section id="how-it-works" className="border-t border-slate-200 bg-slate-50 py-20 sm:py-24">
      <div className="container-page">
        <p className="eyebrow">How it works</p>
        <h2 className="section-title">From a still picture to a video</h2>

        <ol className="mt-12 grid gap-6 md:grid-cols-3">
          {STEPS.map(({ icon: Icon, title, text }, i) => (
            <li key={title} className="card p-6">
              <div className="flex items-center gap-3">
                <span className="flex h-10 w-10 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600">
                  <Icon className="h-5 w-5" aria-hidden="true" />
                </span>
                <span className="text-sm font-medium text-slate-500">Step {i + 1}</span>
              </div>
              <h3 className="mt-4 text-lg font-semibold text-slate-900">{title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">{text}</p>
            </li>
          ))}
        </ol>

        <div className="mt-10 flex flex-col items-start justify-between gap-6 rounded-2xl bg-slate-900 p-8 sm:p-10 lg:flex-row lg:items-center">
          <div>
            <h3 className="text-2xl font-semibold tracking-tight text-white">Open source, yours to run</h3>
            <p className="mt-2 max-w-2xl text-base leading-relaxed text-slate-300">
              Avatar Renderer is an MCP server and a REST API that also runs in Docker. This page is only a front end: the
              rendering happens on a Hugging Face Space, or on your own GPU.
            </p>
          </div>
          <div className="flex shrink-0 flex-wrap gap-3">
            <a
              href={REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="btn bg-white text-slate-900 hover:bg-slate-100 focus-visible:ring-offset-slate-900"
            >
              <Github className="h-4 w-4" aria-hidden="true" /> View on GitHub
            </a>
            <a
              href={spaceUrl}
              target="_blank"
              rel="noreferrer"
              className="btn border border-slate-600 text-white hover:bg-slate-800 focus-visible:ring-offset-slate-900"
            >
              Open the Space <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </a>
          </div>
        </div>
      </div>
    </section>
  );
}
