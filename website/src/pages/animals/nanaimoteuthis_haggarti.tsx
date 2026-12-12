import React from 'react';
import Link from '@docusaurus/Link';
import Heading from '@theme/Heading';
import Layout from '@theme/Layout';
import {AnimalHeader} from '@site/src/components/AnimalPage/AnimalHeader';
import {AnatomyDetail} from '@site/src/components/AnimalPage/AnatomyDetail';
import {ScriptedReplay} from '@site/src/components/AnimalPage/ScriptedReplay';
import styles from '@site/src/components/AnimalPage/styles.module.css';
import {NANAIMOTEUTHIS} from '@site/src/data/animals';
import trial from '../../../../examples/nanaimoteuthis_haggarti/validation.json';

const replay = require('../../../../examples/nanaimoteuthis_haggarti/swim.gif').default;
const study = 'https://github.com/kuds/mesozoic-labs/blob/main/examples/nanaimoteuthis_haggarti/';
const trials = [
  {label: 'Fins held still', result: trial.metrics.locked},
  {label: 'Straight', result: trial.metrics.straight},
  {label: 'Left', result: trial.metrics.left},
  {label: 'Right', result: trial.metrics.right},
];

function signed(value: number, digits: number) {
  const magnitude = Math.abs(value).toFixed(digits);
  if (Number(magnitude) === 0) return magnitude;
  return (value < 0 ? '−' : '+') + magnitude;
}

export default function NanaimoteuthisPage() {
  return (
    <Layout title={NANAIMOTEUTHIS.scientificName} description={NANAIMOTEUTHIS.summary}>
      <main className={styles.page}>
        <AnimalHeader
          name={NANAIMOTEUTHIS.name}
          scientificName={NANAIMOTEUTHIS.scientificName}
          researchSlug={NANAIMOTEUTHIS.slug}
          classification="Late Cretaceous · Marine finned octopus"
          collection="Marine animals"
          collectionTo="/animals?habitat=marine"
          modelLabel="Anatomical reconstruction · Open-water simulation"
          title="Steering with two fins"
          description="The paired fins flap and twist as eight arms trail behind the mantle. Fossil jaws give clues to the animal’s size. The 8 m length, fin shape and arm proportions are choices for this reconstruction."
          image={NANAIMOTEUTHIS.image}
          alt="A long mantle with paired lateral fins ahead of eight trailing arms"
          caption="MuJoCo · Neutral swimming pose"
          source={study + 'model.xml'}
        />
        <section aria-labelledby="replay">
          <div className={styles.sectionHead}>
            <Heading as="h2" id="replay">Straight swimming and turns</Heading>
            <a href={study + 'validation.json'}>Recorded measurements</a>
          </div>
          <p>Each trial starts at rest in still seawater. With equal strokes, the model swims mantle-first.
            Reducing the twist of the left fin to one quarter turns it left. The same change to the right fin
            turns it right. Four fin hinges drive the motion and all eight arms bend passively.</p>
          <table className={styles.trialTable}>
            <caption>Motion over {trial.duration_s} seconds, relative to the starting heading. Sideways distance and turn angle are positive to the left.</caption>
            <thead>
              <tr>
                <th scope="col">Fin script</th><th scope="col">Forward (m)</th>
                <th scope="col">Sideways (m)</th><th scope="col">Turn (°)</th>
              </tr>
            </thead>
            <tbody>
              {trials.map(({label, result}) => (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  <td>{result.forward_m.toFixed(3)}</td>
                  <td>{signed(result.lateral_m, 3)}</td>
                  <td>{signed(result.yaw_deg, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <ScriptedReplay src={replay} label="Watch the four fin trials" width={736} height={413}
            alt="Four synchronized swim trials and a map show straight progress, mirrored turns and a trial with the fins held still."
            caption="The cameras follow each animal. The fixed map shows its center of mass as a dot and its heading as a short line." />
          <p>The swimmer accelerates some of the surrounding water with each stroke. Buoyancy offsets
            99.95% of its weight, so with still fins it sinks about 17 cm in 12 seconds.
            The measured speeds describe the scripted fin strokes under those conditions.</p>
          <Link to="/docs/aquatic-models">Reproduce the trial and explore the marine models</Link>
        </section>
        <AnatomyDetail title="Inside the arm crown" image="/img/animals/nanaimoteuthis_haggarti-detail.webp"
          alt="Arms frame the central mouth. A row of suckers runs along each arm, flanked by pairs of slender cirri.">
          <p>The slender projections beside the suckers are called cirri. Their arrangement and the web between the
            arms are reconstructed from living finned octopuses. Lower jaws are the fossil evidence for this species.
            Comparing them with modern relatives gave researchers a total length estimate of 6.6–18.6 m for a large individual. <a href="https://doi.org/10.1126/science.aea6285">Fossil study</a></p>
        </AnatomyDetail>
      </main>
    </Layout>
  );
}
