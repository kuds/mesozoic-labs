import React, {useState} from 'react';
import {resetConsent} from '../CookieConsent/consent';

export default function CookieResetButton() {
  const [isReset, setIsReset] = useState(false);

  function handleReset() {
    resetConsent();
    setIsReset(true);
    // Unload analytics and return to the in-flow consent banner.
    window.setTimeout(() => {
      window.history.scrollRestoration = 'manual';
      window.history.replaceState(window.history.state, '', window.location.pathname + window.location.search);
      window.location.reload();
    }, 1000);
  }

  return (
    <>
      <button type="button" onClick={handleReset} className="button button--secondary" disabled={isReset}>
        Reset Cookie Preferences
      </button>
      <span role="status">{isReset && ' Preferences reset. Reloading the page…'}</span>
    </>
  );
}
