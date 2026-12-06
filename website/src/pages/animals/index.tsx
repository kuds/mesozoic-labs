import React from 'react';
import Link from '@docusaurus/Link';
import {useLocation} from '@docusaurus/router';
import useIsBrowser from '@docusaurus/useIsBrowser';
import Layout from '@theme/Layout';
import {RotationButton, Turntable, useTurntableMotion} from '@site/src/components/AnimalPage/Turntable';
import {ANIMALS} from '@site/src/data/animals';
import styles from './index.module.css';

const filters = [
  {habitat: 'all', label: 'All animals', to: '/animals'},
  {habitat: 'marine', label: 'Marine', to: '/animals?habitat=marine'},
  {habitat: 'terrestrial', label: 'Terrestrial', to: '/animals?habitat=terrestrial'},
];

export default function Animals(): React.JSX.Element {
  const motion = useTurntableMotion();
  const {search} = useLocation();
  const isBrowser = useIsBrowser();
  const query = isBrowser ? new URLSearchParams(search).get('habitat') : null;
  const habitat = filters.find(filter => filter.habitat === query)?.habitat ?? 'all';
  const animals = ANIMALS.filter(animal => habitat === 'all' || animal.habitat === habitat);
  return (
    <Layout
      title="Animals"
      description="Explore Mesozoic Labs’ marine and terrestrial animals, their anatomy, robot designs and movement in simulation."
    >
      <main className={styles.page}>
        <header className={styles.intro}>
          <h1>Animals</h1>
          <div className={styles.introTools}>
            <p>Drag, swipe or use the left and right arrow keys to turn a preview. Open an animal and select <strong>Explore in 3D</strong> to zoom in or compare its size with a person.</p>
            <RotationButton motion={motion} plural />
          </div>
        </header>
        <nav className={styles.habitats} aria-label="Filter animals by habitat">
          <span>Habitat</span>
          {filters.map(filter => (
            <Link key={filter.habitat} to={filter.to} aria-current={habitat === filter.habitat ? 'page' : undefined}>
              {filter.label}
            </Link>
          ))}
        </nav>
        <ul className={styles.catalog}>
          {animals.map(animal => (
            <li key={animal.slug}>
              <article>
                <Turntable image={animal.image} alt="" className={styles.specimen} motion={motion}
                  catalogLink={{to: `/animals/${animal.slug}`, className: styles.entry}}>
                  <div className={styles.label}>
                    <h2>{animal.name}{animal.models.length === 1 && animal.models[0].embodiment === 'robot' && ' training robot'}</h2>
                    <i>{animal.scientificName}</i>
                  </div>
                </Turntable>
                <p>{animal.summary}</p>
              </article>
            </li>
          ))}
        </ul>
      </main>
    </Layout>
  );
}
