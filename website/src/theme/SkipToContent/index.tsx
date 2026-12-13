import React from 'react';
import {SkipToContentFallbackId} from '@docusaurus/theme-common';
import CookieConsent from '@site/src/components/CookieConsent';

// The stock skip link resets focus on every history push, including a filter
// or sort change. The accessibility client module handles page changes only.
export default function SkipToContent() {
  return (
    <>
      <div role="region" aria-label="Skip navigation">
        <a className="skip-link" href={`#${SkipToContentFallbackId}`} onClick={event => {
          const main = document.querySelector('main');
          if (!main) return;
          event.preventDefault();
          main.tabIndex = -1;
          main.focus({preventScroll: true});
          main.scrollIntoView({block: 'start'});
        }}>
          Skip to main content
        </a>
      </div>
      <CookieConsent />
    </>
  );
}
