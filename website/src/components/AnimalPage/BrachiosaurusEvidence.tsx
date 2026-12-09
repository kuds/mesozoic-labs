import React from 'react';
import Link from '@docusaurus/Link';
import useBaseUrl from '@docusaurus/useBaseUrl';
import Heading from '@theme/Heading';
import styles from './brachiosaurusEvidence.module.css';

export default function BrachiosaurusEvidence({image}: {image: string}) {
  return (
    <section className={styles.section} aria-labelledby="fossil-evidence">
      <Heading as="h2" id="fossil-evidence">Which details come from fossils?</Heading>
      <figure className={styles.figure}>
        <div className={styles.plate}>
          <img src={useBaseUrl(image)} width={1600} height={800} loading="lazy"
            alt="Side view of the model. Label 1 marks the upper arm and thigh, 2 the lower forelimb, and 3 the head." />
          <svg className={styles.lines} viewBox="0 0 800 400" aria-hidden="true" focusable="false">
            <path d="M309 270 L337 291 H404 L432 270 M431 341 H511 M655 32 L695 66 H724" />
          </svg>
          <span className={styles.upperLimbs} aria-hidden="true">1</span>
          <span className={styles.forelimb} aria-hidden="true">2</span>
          <span className={styles.head} aria-hidden="true">3</span>
        </div>
        <figcaption>
          <ol className={styles.key}>
            <li>
              <strong>Upper arm and thigh</strong>
              <p>The Field Museum’s type specimen has a 2.04 m upper arm as preserved and a roughly
                2.03 m thigh. Taylor estimated the complete upper arm at 2.16 m. The model uses 0.540 m and
                0.535 m, respectively. <a href="https://doi.org/10.1671/039.029.0309">Taylor (2009)</a></p>
            </li>
            <li>
              <strong>The tall forelimb</strong>
              <p>The model’s lower forelimb proportions draw on the radius and first metacarpal
                from Potter Creek. Researchers tentatively assign this specimen to <i>B. altithorax</i>. <a href="https://doi.org/10.1002/ar.24198">D’Emic and Carrano (2020)</a></p>
            </li>
            <li>
              <strong>Head shape and browsing posture</strong>
              <p>The type specimen lacks a skull and neck. The Felch Quarry skull, tentatively
                referred to this species, offers a comparison. The raised neck is one possible pose. <a href="https://doi.org/10.1002/ar.24198">D’Emic and Carrano (2020)</a></p>
            </li>
          </ol>
        </figcaption>
      </figure>
      <details className={styles.prediction}>
        <summary>What do we know about the skin?</summary>
        <p>Skin from the forelimb of another sauropod, <i>Haestasaurus</i>, preserves rounded and
          polygonal scales. It provides a comparison for the model’s surface. The colors and markings are
          artistic choices. <a href="https://doi.org/10.1038/s42003-022-03062-z">Pittman et al. (2022)</a></p>
      </details>
      <details className={styles.prediction}>
        <summary>Does the simulation train the model to reach for food?</summary>
        <p>Not any more. The model trains to stand and then to walk on command. A food-reach task, which
          counted a reach when the head tip came within 0.8 m of a target, was removed in November 2026,
          along with the target itself.{' '}
          <Link to="/docs/models/brachiosaurus_altithorax/anatomical">Read the model notes</Link></p>
      </details>
      <p className={styles.feedback}>
        Which label would you change to make the evidence clearer to visitors?{' '}
        <Link to="/collaborate">Share feedback with the lab</Link>
      </p>
    </section>
  );
}
