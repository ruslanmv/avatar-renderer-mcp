import Logo from './Logo';
import { PHOTOS, REPO_URL } from '../lib/content';

export default function Footer() {
  const photos = Object.values(PHOTOS);
  return (
    <footer className="border-t border-slate-200 bg-white py-10">
      <div className="container-page">
        <div className="flex flex-col justify-between gap-6 sm:flex-row sm:items-center">
          <Logo />
          <nav aria-label="Project links" className="flex flex-wrap gap-x-6 gap-y-2 text-sm font-medium text-slate-600">
            <a href={REPO_URL} target="_blank" rel="noreferrer" className="hover:text-slate-900">
              GitHub
            </a>
            <a href={`${REPO_URL}#readme`} target="_blank" rel="noreferrer" className="hover:text-slate-900">
              Documentation
            </a>
            <a href={`${REPO_URL}/blob/master/LICENSE`} target="_blank" rel="noreferrer" className="hover:text-slate-900">
              Apache-2.0 licence
            </a>
          </nav>
        </div>

        <p className="mt-8 text-xs leading-relaxed text-slate-500">
          Sample avatars are generated images and do not show real people. Photographs are in the public domain (CC0):{' '}
          {photos.map((photo, i) => (
            <span key={photo.src}>
              <a href={photo.source} target="_blank" rel="noreferrer" className="underline hover:text-slate-700">
                {photo.author}
              </a>
              {i < photos.length - 1 ? ', ' : '.'}
            </span>
          ))}
        </p>
        <p className="mt-2 text-xs text-slate-500">© {new Date().getFullYear()} Avatar Renderer MCP</p>
      </div>
    </footer>
  );
}
