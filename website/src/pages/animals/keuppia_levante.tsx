import React from 'react';
import Link from '@docusaurus/Link';
import Heading from '@theme/Heading';
import Layout from '@theme/Layout';
import {AnimalHeader} from '@site/src/components/AnimalPage/AnimalHeader';
import {AnatomyDetail} from '@site/src/components/AnimalPage/AnatomyDetail';
import {ScriptedReplay} from '@site/src/components/AnimalPage/ScriptedReplay';
import styles from '@site/src/components/AnimalPage/styles.module.css';
import {KEUPPIA} from '@site/src/data/animals';
import measurements from '../../../../examples/keuppia_levante/validation.json';

const replay = require('../../../../examples/keuppia_levante/arm.gif').default;
const study = 'https://github.com/kuds/mesozoic-labs/blob/main/examples/keuppia_levante/';

export default function KeuppiaPage() {
  return (
    <Layout title={KEUPPIA.scientificName} description={KEUPPIA.summary}>
      <main className={styles.page}>
        <AnimalHeader
          name={KEUPPIA.name}
          scientificName={KEUPPIA.scientificName}
          researchSlug={KEUPPIA.slug}
          classification="Late Cretaceous · Marine octopus"
          collection="Marine animals"
          collectionTo="/animals?habitat=marine"
          modelLabel="Robot concept · Dry tabletop simulation"
          title="Three tendons inside one arm"
          description="This life-size model spans 31.6 cm from the back of the mantle to the forward arm tip. Three lines run through guides spaced around that arm. Pulling one bends it toward the tensioned side. The other seven arms flex passively."
          image={KEUPPIA.image}
          alt="Eight tapered arms radiating from the mantle and head of the tabletop octopus model"
          caption="MuJoCo · Neutral arm pose"
          source={study + 'model.xml'}
        />
        <section aria-labelledby="replay">
          <div className={styles.sectionHead}>
            <Heading as="h2" id="replay">Curling and releasing the arm</Heading>
            <a href={study + 'validation.json'}>Recorded measurements</a>
          </div>
          <p>The animal lived in the sea. This six-second engineering trial fixes the model’s body to a dry deck.
            One line pulls with 0.32 N of tension. The other two pull the tip back before all three lines relax.</p>
          <dl className={styles.specs}>
            <div><dt>Tip travel from rest</dt><dd>{(measurements.tip_displacement_m * 1000).toFixed(1)} mm</dd></div>
            <div><dt>Shortening of the first line</dt><dd>{(measurements.line_A_shortening_m * 1000).toFixed(2)} mm</dd></div>
            <div><dt>Tip offset after release</dt><dd>{(measurements.tip_return_error_m * 1000).toFixed(2)} mm</dd></div>
          </dl>
          <ScriptedReplay src={replay} label="Watch the tabletop arm trial" width={832} height={365}
            alt="Two synchronized tabletop views show the marked arm tip curling sideways and returning after release."
            caption="The ring follows the tip. The readout shows tension in each line and distance from the resting position." />
          <Link to="/docs/aquatic-models">Reproduce the trial and explore the marine models</Link>
        </section>
        <AnatomyDetail title="The underside of a Keuppia arm" image="/img/animals/keuppia_levante-detail.webp"
          alt="Low oblique view showing a horizontal pupil, mottled mantle and two rows of pale suckers under each arm">
          <p>The fossil preserves an 11.2 cm mantle and arms about 20.2 cm long. In the model, two rows of suckers
            line the underside of each arm as surface detail. The tendons anchor roughly 16 cm along the driven
            arm, leaving its tip free to bend. The skin color and soft-tissue contours are reconstructed.{' '}
            <a href="https://doi.org/10.1111/j.1475-4983.2008.00828.x">Fossil description</a></p>
        </AnatomyDetail>
      </main>
    </Layout>
  );
}
