import React from 'react';
import Link from '@docusaurus/Link';
import SpecimenExplorer from '@site/src/components/SpecimenExplorer';
import {RotationButton, Turntable, useTurntableMotion} from './Turntable';
import styles from './styles.module.css';

interface AnimalHeaderProps {
  name: string;
  scientificName: string;
  researchSlug: string;
  classification: string;
  collection: string;
  collectionTo?: string;
  modelLabel: string;
  title: string;
  description: string;
  image: string;
  alt: string;
  caption: string;
  source: string;
  sourceLabel?: string;
  compact?: boolean;
}

export function AnimalHeader({
  name, scientificName, researchSlug, classification, collection, collectionTo, modelLabel, title, description,
  image, alt, caption, source, sourceLabel = 'Model source', compact = false,
}: AnimalHeaderProps) {
  const motion = useTurntableMotion();
  const modelId = image.slice(image.lastIndexOf('/') + 1).replace(/\.webp$/, '');
  return (
    <>
      <div className={styles.breadcrumb}>
        <Link to="/animals">Animal collection</Link>
        <span aria-hidden="true"> / </span>
        {collectionTo ? <Link to={collectionTo}>{collection}</Link> : collection}
      </div>
      <div className={styles.titleRow}>
        <div>
          <h1>{name}</h1>
          <p className={styles.scientificName}><i>{scientificName}</i></p>
        </div>
        <p className={styles.classification}>{classification}</p>
      </div>
      <figure className={compact ? styles.compactSpecimen : styles.specimen}>
        <div className={styles.plate}>
          <Turntable key={image} name={name} className={styles.specimenImage} image={image} alt={alt} motion={motion} />
          <div className={styles.plateText}>
            <p className={styles.meta}>{modelLabel}</p>
            <h2>{title}</h2>
            <p>{description}</p>
            <div className={styles.explorerAction}>
              <SpecimenExplorer key={modelId} modelId={modelId} name={name} poster={image}
                alt={alt} modelLabel={modelLabel} source={source} />
              <Link to={'/docs/fossil-record/' + researchSlug}>Fossil record and references</Link>
            </div>
          </div>
        </div>
        <figcaption className={styles.caption}>
          <span className={styles.captionControls}>
            {caption} · Rotate with the arrow buttons, left and right arrow keys, or by dragging
            <RotationButton motion={motion} />
          </span>
          <a href={source}>{sourceLabel}</a>
        </figcaption>
      </figure>
    </>
  );
}
