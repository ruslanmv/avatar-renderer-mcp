// components/HfMark.tsx — the Hugging Face emoji used on sign-in buttons.
export default function HfMark({ className = '' }: { className?: string }) {
  return (
    <span aria-hidden="true" className={`leading-none ${className}`}>
      🤗
    </span>
  );
}
