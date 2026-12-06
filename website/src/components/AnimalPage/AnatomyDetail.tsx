import React from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';
import styles from './styles.module.css';

interface AnatomyDetailProps {
  image: string;
  alt: string;
  title: string;
  children: React.ReactNode;
}

export function AnatomyDetail({image, alt, title, children}: AnatomyDetailProps) {
  const src = useBaseUrl(image);
  return (
    <figure className={styles.detail}>
      <img src={src} alt={alt} width={1400} height={730} loading="lazy" />
      <figcaption>
        <h2>{title}</h2>
        {children}
        <a href={src}>Open full-size anatomical detail</a>
      </figcaption>
    </figure>
  );
}
