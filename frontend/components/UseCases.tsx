import { PHOTOS, type Photo } from '../lib/content';

const CASES: { photo: Photo; title: string; text: string }[] = [
  {
    photo: PHOTOS.support,
    title: 'Customer support',
    text: 'Answer the questions you hear every day with a short video: onboarding, how-tos and product walkthroughs.',
  },
  {
    photo: PHOTOS.education,
    title: 'Training and education',
    text: 'Give a course a presenter. Change a sentence and render the lesson again instead of booking a studio.',
  },
  {
    photo: PHOTOS.marketing,
    title: 'Marketing',
    text: 'Announce a launch or an offer with a spokesperson, and produce the same message in several languages.',
  },
  {
    photo: PHOTOS.creators,
    title: 'Creators and social',
    text: 'Turn a script into a talking clip for your feed when being on camera is not an option.',
  },
];

export default function UseCases() {
  return (
    <section id="use-cases" className="py-20 sm:py-24">
      <div className="container-page">
        <p className="eyebrow">Use cases</p>
        <h2 className="section-title">Where a talking avatar helps</h2>
        <p className="section-lead">Anywhere a person explaining something works better than text on a page.</p>

        <div className="mt-12 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {CASES.map(({ photo, title, text }) => (
            <article key={title} className="card overflow-hidden">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={photo.src}
                alt={photo.alt}
                width={960}
                height={640}
                loading="lazy"
                className="aspect-[3/2] w-full object-cover"
              />
              <div className="p-5">
                <h3 className="text-base font-semibold text-slate-900">{title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-600">{text}</p>
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
