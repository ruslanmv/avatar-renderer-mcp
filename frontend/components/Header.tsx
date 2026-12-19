import { Github } from 'lucide-react';
import HuggingFaceLogin from './HuggingFaceLogin';
import Logo from './Logo';
import { REPO_URL } from '../lib/content';

const LINKS = [
  ['#showcase', 'Examples'],
  ['#studio', 'Create'],
  ['#use-cases', 'Use cases'],
  ['#how-it-works', 'How it works'],
];

export default function Header() {
  return (
    <header className="sticky top-0 z-50 border-b border-slate-200 bg-white/90 backdrop-blur">
      <div className="container-page flex h-16 items-center justify-between gap-3 sm:gap-6">
        <a href="#top" aria-label="Avatar Renderer MCP, top of page">
          <Logo />
        </a>

        <nav aria-label="Sections" className="hidden items-center gap-7 md:flex">
          {LINKS.map(([href, label]) => (
            <a key={href} href={href} className="text-sm font-medium text-slate-600 transition-colors hover:text-slate-900">
              {label}
            </a>
          ))}
        </nav>

        <div className="flex items-center gap-2 sm:gap-3">
          <HuggingFaceLogin />
          <a
            href={REPO_URL}
            target="_blank"
            rel="noreferrer"
            className="hidden rounded-lg p-2 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900 sm:block"
            aria-label="Source code on GitHub"
          >
            <Github className="h-5 w-5" />
          </a>
          <a href="#studio" className="btn-primary whitespace-nowrap px-3 sm:px-4">
            <span className="sm:hidden">Create</span>
            <span className="hidden sm:inline">Create a video</span>
          </a>
        </div>
      </div>
    </header>
  );
}
