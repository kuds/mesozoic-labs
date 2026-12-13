import React from 'react';
import TOCItems from '@theme-original/TOCItems';
import type {Props} from '@theme/TOCItems';

export default function PageNavigation(props: Props) {
  return (
    <nav aria-label="On this page">
      <TOCItems {...props} />
    </nav>
  );
}
