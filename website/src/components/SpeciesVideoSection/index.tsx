import React from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';
import { backendLabel, posterFor, type SpeciesStage } from '@site/src/data/species';
import { trainingVideoDescription } from './descriptions';
import styles from './styles.module.css';

interface SpeciesVideoSectionProps {
  species: string;
  stages: SpeciesStage[];
}

function VideoCard({ species, stage }: { species: string; stage: SpeciesStage }) {
  const videoSrc = useBaseUrl(stage.video?.path ?? '');
  const videoPoster = useBaseUrl(stage.video ? posterFor(stage.video.path) : '');
  const description = stage.video && trainingVideoDescription(stage.video.path);
  const descriptionId = React.useId();

  return (
    <div className={styles.card}>
      <div className={styles.cardBorder} aria-hidden="true" />
      <div className={styles.stageLabel}>STAGE {stage.label.toUpperCase()}</div>
      {stage.recipe !== null && (
        <span className={styles.recipeBadge}>
          {stage.recipe}{stage.deliverable ? ' · deliverable' : ''}
        </span>
      )}
      <h3 className={styles.stageTitle}>{stage.title}</h3>
      <p className={styles.stageDescription}>{stage.description}</p>
      {stage.video && (
        <p className={styles.videoProvenance}>
          {stage.video.algorithm} · {backendLabel(stage.video.backend)} artifact ·{' '}
          {stage.video.modelRevisionStatus} model · {stage.video.verificationStatus} ·{' '}
          {stage.video.backendVersion === null
            ? 'backend version not recorded'
            : `version ${stage.video.backendVersion}`}. It is not evidence for the current model or stage config.
        </p>
      )}
      {stage.video && (
        <figure className={styles.recording}>
          <video
            src={videoSrc}
            controls
            playsInline
            preload="none"
            poster={videoPoster}
            className={styles.videoPlayer}
            aria-label={`${species} stage ${stage.label}: ${stage.title}`}
            aria-describedby={description ? descriptionId : undefined}
          />
          {description && <figcaption id={descriptionId}>Silent video. {description}</figcaption>}
        </figure>
      )}
    </div>
  );
}

export default function SpeciesVideoSection({
  species,
  stages,
}: SpeciesVideoSectionProps): React.JSX.Element {
  return (
    <div className={styles.section}>
      <p className={styles.subtitle}>
        Published videos for {species}, where available. Artifact provenance is shown on each stage.
      </p>
      <div className={styles.grid}>
        {stages.map((stage) => (
          <VideoCard key={stage.id} species={species} stage={stage} />
        ))}
      </div>
    </div>
  );
}
