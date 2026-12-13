import React, {useId, useState} from 'react';
import Link from '@docusaurus/Link';
import useBaseUrl from '@docusaurus/useBaseUrl';
import styles from './movement.module.css';

type Recording = {
  src: string;
  poster: string;
  label: string;
  caption: string;
  source: string;
};

export type MovementStudyProps = {
  label: string;
  title: string;
  description: string;
  href: string;
  linkLabel: string;
  video?: Recording;
};

export function StudyRecording({recording, descriptionId}: {recording: Recording; descriptionId?: string}) {
  const [failed, setFailed] = useState(false);
  const captionId = useId();
  const src = useBaseUrl(recording.src);
  const poster = useBaseUrl(recording.poster);

  return (
    <figure className={styles.recording}>
      {!failed && (
        <video
          controls
          playsInline
          preload="none"
          src={src}
          poster={poster}
          aria-label={recording.label}
          aria-describedby={descriptionId ? `${descriptionId} ${captionId}` : captionId}
          onPlay={(event) => {
            const active = event.currentTarget;
            active.closest('main')?.querySelectorAll<HTMLVideoElement>('video[controls]').forEach((player) => {
              if (player !== active && !player.paused) player.pause();
            });
          }}
          onError={() => setFailed(true)}
        />
      )}
      <figcaption>
        <div id={captionId}>{recording.caption}</div>
        <span role="status">{failed && 'Playback failed. '}</span>
        <a href={recording.source}>
          {failed ? 'Open recording at source' : 'Original recording'}
          <span className="sr-only"> for {recording.label}</span>
        </a>
      </figcaption>
    </figure>
  );
}

export default function MovementStudy({label, title, description, href, linkLabel, video}: MovementStudyProps) {
  const descriptionId = useId();
  return (
    <article className={styles.study}>
      <p className={styles.label}>{label}</p>
      <h3>{title}</h3>
      <p id={descriptionId}>{description}</p>
      {video && <StudyRecording key={video.src} recording={video} descriptionId={descriptionId} />}
      <Link to={href}>{linkLabel}<span className="sr-only"> for {title}</span></Link>
    </article>
  );
}
