import React, {createContext, useContext, useEffect, useState} from 'react';
import Link from '@docusaurus/Link';
import styles from './styles.module.css';
import {acceptAnalytics, declineAnalytics, isAnalyticsEnabled, readStoredConsent} from './consent';

const DismissBanner = createContext<(() => void) | null>(null);

// Keep dismissal across route changes even when browser storage is blocked.
// The head script still handles the initial consent state before React loads.
export function CookieConsentProvider({children}: {children: React.ReactNode}) {
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    setVisible(isAnalyticsEnabled() && readStoredConsent() === null);
  }, []);

  return (
    <DismissBanner.Provider value={visible ? () => setVisible(false) : null}>
      {children}
    </DismissBanner.Provider>
  );
}

export default function CookieConsent() {
  const dismiss = useContext(DismissBanner);
  if (!dismiss) return null;

  function choose(accept: boolean) {
    if (accept) acceptAnalytics();
    else declineAnalytics();
    dismiss?.();
    document.querySelector<HTMLAnchorElement>('.skip-link')?.focus({preventScroll: true});
  }

  return (
    <section className={styles.cookieBanner} aria-labelledby="cookie-preferences">
      <div className={styles.bannerContent}>
        <p>
          <strong id="cookie-preferences">Cookie preferences</strong>{' '}
          May we use analytics cookies to learn how people use the site?{' '}
          <Link to="/docs/privacy">Privacy policy</Link>
        </p>
        <div className={styles.buttonContainer}>
          <button type="button" onClick={() => choose(false)} aria-label="Decline cookies">Decline</button>
          <button type="button" onClick={() => choose(true)} aria-label="Accept cookies">Accept</button>
        </div>
      </div>
    </section>
  );
}
