'use client';

import { useState } from 'react';

import Footer from '../components/Footer';
import Header from '../components/Header';
import Hero from '../components/Hero';
import HowItWorks from '../components/HowItWorks';
import Showcase from '../components/Showcase';
import Studio from '../components/Studio';
import UseCases from '../components/UseCases';
import { AVATARS } from '../lib/content';

export default function Page() {
  const [selectedAvatar, setSelectedAvatar] = useState(AVATARS[0].id);

  // "Use this avatar" under an example selects it in the studio and goes there.
  const useAvatar = (id: string) => {
    setSelectedAvatar(id);
    document.getElementById('studio')?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <>
      <Header />
      <main>
        <Hero />
        <Showcase onUseAvatar={useAvatar} />
        <Studio selectedAvatar={selectedAvatar} onSelectAvatar={setSelectedAvatar} />
        <UseCases />
        <HowItWorks />
      </main>
      <Footer />
    </>
  );
}
