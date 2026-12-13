import React from 'react';
import {useCodeBlockContext} from '@docusaurus/theme-common/internal';
import Button from '@theme/CodeBlock/Buttons/Button';
import IconWordWrap from '@theme/Icon/WordWrap';
import type {Props} from '@theme/CodeBlock/Buttons/WordWrapButton';

export default function WordWrapButton({className}: Props) {
  const {wordWrap} = useCodeBlockContext();
  if (!wordWrap.isEnabled && !wordWrap.isCodeScrollable) return null;

  return (
    <Button className={className} onClick={() => wordWrap.toggle()}
      title="Toggle word wrap" aria-label="Toggle word wrap" aria-pressed={wordWrap.isEnabled}>
      <IconWordWrap width="1.2rem" height="1.2rem" aria-hidden="true" />
    </Button>
  );
}
