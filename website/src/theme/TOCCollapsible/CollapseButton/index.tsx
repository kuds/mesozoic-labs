import React from 'react';
import CollapseButton from '@theme-original/TOCCollapsible/CollapseButton';
import type {Props} from '@theme/TOCCollapsible/CollapseButton';

export default function PageNavigationToggle(props: Props) {
  return <CollapseButton {...props} aria-expanded={!props.collapsed} />;
}
