import Link from '@docusaurus/Link';
import Heading from '@theme/Heading';
import Layout from '@theme/Layout';
import {AnimalHeader} from '@site/src/components/AnimalPage/AnimalHeader';
import {AnatomyDetail} from '@site/src/components/AnimalPage/AnatomyDetail';
import {ScriptedReplay} from '@site/src/components/AnimalPage/ScriptedReplay';
import styles from '@site/src/components/AnimalPage/styles.module.css';
import {NANAIMOTEUTHIS} from '@site/src/data/animals';
import trial from '@site/src/data/studies/nanaimoteuthis_haggarti/validation.json';

const replay = require('@site/src/data/studies/nanaimoteuthis_haggarti/swim.gif').default;
const study = 'https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/nanaimoteuthis_haggarti/';
const trials = [
  {label: 'Fins held still', result: trial.metrics.locked},
  {label: 'Straight', result: trial.metrics.straight},
  {label: 'Left', result: trial.metrics.left},
  {label: 'Right', result: trial.metrics.right},
];

function signed(value: number, digits: number, plus = '+') {
  const magnitude = Math.abs(value).toFixed(digits);
  if (Number(magnitude) === 0) return magnitude;
  return (value < 0 ? '−' : plus) + magnitude;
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
          description="The paired fins flap and twist as eight arms trail behind the head, wrapped in their web. Only lower jaws of this animal have been found, so the body follows living finned octopuses. The 8 m length is a choice within the published estimate."
          image={NANAIMOTEUTHIS.image}
          alt="A long, smooth body with a fin on each side, a dark eye and eight trailing arms joined by a folded web"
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
                  <td>{signed(result.forward_m, 3, '')}</td>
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
            99.95% of its weight, so with still fins it sinks about 17 cm in 12 seconds. The web between the
            arms is drawn without mass or drag. Each stroke takes two seconds, probably much less than a living
            animal of this size would have needed. The measured speeds describe the scripted fin strokes under
            those conditions.</p>
          <Link to="/docs/aquatic-models">Reproduce the trial and explore the marine models</Link>
        </section>
        <AnatomyDetail title="Inside the arm crown" image="/img/animals/nanaimoteuthis_haggarti-detail.webp"
          alt="View from behind into the arm crown. The arms and the web between them close around a dark center. A row of small suckers runs along each arm, flanked by pairs of slender cirri.">
          <p>The camera stands between the arm tips, so the closed crown looks open. The slender projections beside
            the suckers are called cirri. Each arm of the model has 73 suckers in one row and 59 pairs of cirri. They
            follow <i>Cirrothauma magna</i>, a living finned octopus whose web reaches almost to the arm tips. Lower
            jaws are the only fossils of this animal, and they leave room for a more muscular build with a shorter
            web and larger suckers. Comparing the jaws with modern relatives gave researchers a total length estimate
            of 6.6–18.6 m for a large individual.{' '}
            <a href="https://doi.org/10.1126/science.aea6285">Fossil study</a> ·{' '}
            <a href="https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md">Proportions review</a></p>
        </AnatomyDetail>
      </main>
    </Layout>
  );
}
