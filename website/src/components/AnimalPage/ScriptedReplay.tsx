import React from 'react';
import styles from './scriptedReplay.module.css';

interface ScriptedReplayProps {
  src: string;
  label: string;
  alt: string;
  caption: string;
  width: number;
  height: number;
}

export function ScriptedReplay({src, label, alt, caption, width, height}: ScriptedReplayProps) {
  return (
    <details className={styles.replay}>
      <summary>{label}</summary>
      <figure>
        <img src={src} alt={alt} width={width} height={height} loading="lazy" />
        <figcaption>{caption} <a href={src}>Open full-size replay</a></figcaption>
      </figure>
    </details>
  );
}
