import React from 'react';
import Link from '@docusaurus/Link';
import {useHistory, useLocation} from '@docusaurus/router';
import useIsBrowser from '@docusaurus/useIsBrowser';
import Layout from '@theme/Layout';
import {RotationButton, Turntable, useTurntableMotion} from '@site/src/components/AnimalPage/Turntable';
import {ANIMAL_COLLECTION} from '@site/src/data/animals';
import styles from './index.module.css';

const filters = [
  {habitat: 'all', label: 'All animals'},
  {habitat: 'marine', label: 'Marine'},
  {habitat: 'terrestrial', label: 'Terrestrial'},
];

function collectionSearch(habitat: string, sort: string) {
  const params = new URLSearchParams();
  if (habitat !== 'all') params.set('habitat', habitat);
  if (sort === 'za') params.set('sort', sort);
  return params.size ? '?' + params.toString() : '';
}

export default function Animals(): React.JSX.Element {
  const motion = useTurntableMotion();
  const history = useHistory();
  const {pathname, search} = useLocation();
  const isBrowser = useIsBrowser();
  const query = new URLSearchParams(isBrowser ? search : '');
  const habitat = filters.find(filter => filter.habitat === query.get('habitat'))?.habitat ?? 'all';
  const sort = query.get('sort') === 'za' ? 'za' : 'az';
  const animals = ANIMAL_COLLECTION.filter(animal => habitat === 'all' || animal.habitat === habitat);
  if (sort === 'za') animals.reverse();
  return (
    <Layout
      title="Animals"
      description="Explore Mesozoic Labs’ marine and terrestrial animals, their anatomy, robot designs and movement in simulation."
    >
      <main className={styles.page}>
        <header className={styles.intro}>
          <h1>Animals</h1>
          <div className={styles.introTools}>
            <p>Turn a preview with the arrow buttons, left and right arrow keys, or by dragging. Open an animal and select <strong>Explore in 3D</strong> to zoom in or compare its size with a person.</p>
            <RotationButton motion={motion} plural />
          </div>
        </header>
        <div className={styles.controls}>
          <nav className={styles.habitats} aria-label="Filter animals by habitat">
            <span>Habitat</span>
            {filters.map(filter => (
              <Link key={filter.habitat} to={'/animals' + collectionSearch(filter.habitat, sort)}
                aria-current={habitat === filter.habitat ? 'page' : undefined}>
                {filter.label}
              </Link>
            ))}
          </nav>
          <label className={styles.sort}>
            Sort by name
            <select value={sort} onChange={event => history.push({pathname, search: collectionSearch(habitat, event.target.value)})}>
              <option value="az">A–Z</option>
              <option value="za">Z–A</option>
            </select>
          </label>
        </div>
        <p className="sr-only" role="status">
          {animals.length} {habitat === 'all' ? '' : habitat + ' '}animals, sorted by name {sort === 'az' ? 'A to Z' : 'Z to A'}.
        </p>
        <ul className={styles.catalog} role="list">
          {animals.map(animal => (
            <li key={animal.slug}>
              <article>
                <Turntable name={animal.name} image={animal.image} alt="" className={styles.specimen} motion={motion}
                  catalogLink={{to: `/animals/${animal.slug}`, className: styles.entry}}>
                  <div className={styles.label}>
                    <h2>{animal.name}</h2>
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
