import React from 'react';
import {CookieConsentProvider} from '@site/src/components/CookieConsent';

export default function Root({children}: {children: React.ReactNode}) {
  return <CookieConsentProvider>{children}</CookieConsentProvider>;
}
