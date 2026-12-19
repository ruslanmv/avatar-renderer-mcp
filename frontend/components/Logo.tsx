export default function Logo() {
  return (
    <span className="flex items-center gap-2.5">
      <svg viewBox="0 0 32 32" className="h-7 w-7" aria-hidden="true">
        <rect width="32" height="32" rx="8" fill="#0f172a" />
        <circle cx="16" cy="12.5" r="5" fill="#fff" />
        <path d="M6.5 26c1.2-5 5-7.5 9.5-7.5s8.3 2.5 9.5 7.5z" fill="#818cf8" />
      </svg>
      <span className="whitespace-nowrap text-base font-semibold tracking-tight text-slate-900">Avatar Renderer</span>
    </span>
  );
}
