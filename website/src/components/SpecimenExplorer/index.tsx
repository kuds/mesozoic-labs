import React, {useEffect, useId, useRef, useState} from 'react';
import {createPortal} from 'react-dom';
import useBaseUrl from '@docusaurus/useBaseUrl';
import dimensions from '@site/src/data/modelDimensions.generated.json';
import {LIFE_SIZE} from '@site/src/data/lifeSize';
import type {ArrowMode, Direction, SceneHandle} from './viewport';
import styles from './styles.module.css';

type Props = {
  modelId: string;
  name: string;
  modelLabel?: string;
  poster: string;
  alt: string;
  source?: string;
};

type IconName = 'model' | 'person' | 'close' | Direction | 'minus' | 'plus' | 'reset';
const iconPaths: Record<IconName, string> = {
  model: 'M12 2.5 21 7.4v9.2l-9 4.9-9-4.9V7.4L12 2.5Zm0 9.6 9-4.7M3 7.4l9 4.7v9.4',
  person: 'M14.5 4.5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0ZM5 9l7 1 7-1m-7 1v5m0 0-3.5 7m3.5-7 3.5 7',
  close: 'm6 6 12 12M18 6 6 18',
  left: 'm14 6-6 6 6 6',
  right: 'm10 6 6 6-6 6',
  up: 'm6 15 6-6 6 6',
  down: 'm6 9 6 6 6-6',
  minus: 'M5 12h14',
  plus: 'M5 12h14m-7-7v14',
  reset: 'M4 10a8 8 0 1 1 1 7M4 5v5h5',
};

function Icon({name}: {name: IconName}) {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true" fill="none"
      stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round">
      <path d={iconPaths[name]} />
    </svg>
  );
}

function Tool({icon, label, action}: {icon: IconName; label: string; action: () => void}) {
  return <button type="button" onClick={action} aria-label={label} title={label}><Icon name={icon} /></button>;
}

function measure(metres: number) {
  const useCm = metres < 1;
  const value = Number((useCm ? metres * 100 : metres).toPrecision(3));
  return `${value} ${useCm ? 'cm' : 'm'}`;
}

function Reference({icon, name, size, checked, toggle}: {
  icon: 'person' | 'model'; name: string; size: string; checked: boolean; toggle: () => void;
}) {
  return (
    <label className={styles.reference}>
      <Icon name={icon} /><span>{name}<small>{size}</small></span>
      <input type="checkbox" checked={checked} onChange={toggle} />
    </label>
  );
}

function ExplorerDialog({modelId, name, modelLabel, poster, alt, source, onClose}: Props & {onClose: () => void}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const scene = useRef<SceneHandle>(null);
  const titleId = useId();
  const instructionsId = useId();
  const src = useBaseUrl('/models/' + modelId + '.glb');
  const posterSrc = useBaseUrl(poster);
  const [Scene, setScene] = useState<typeof import('./Scene').default>();
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [attempt, setAttempt] = useState(0);
  const [mode, setMode] = useState<ArrowMode>('Rotate');
  const [person, setPerson] = useState(false);
  const [cube, setCube] = useState(false);
  const [lifeSize, setLifeSize] = useState(false);
  const bounds = dimensions[modelId as keyof typeof dimensions];
  const reference = LIFE_SIZE[modelId];
  const scale = lifeSize && reference && bounds ? reference.length / bounds.length : 1;

  useEffect(() => {
    dialog.current?.showModal();
  }, []);

  // The catalog and the unexpanded profiles never download the WebGL renderer.
  useEffect(() => {
    let current = true;
    import('./Scene').then(module => {
      if (current) setScene(() => module.default);
    }, () => {
      if (current) setStatus('error');
    });
    return () => { current = false; };
  }, [attempt]);

  return createPortal(
    <dialog ref={dialog} aria-labelledby={titleId} onClose={onClose} className={styles.dialog}
      onClick={event => { if (event.target === dialog.current) dialog.current.close(); }}>
      <div className={styles.sheet}>
        <header className={styles.heading}>
          <div id={titleId}>
            <p className={styles.kicker}>3D explorer{modelLabel && <> / {modelLabel}</>}</p>
            <h2>{name}</h2>
          </div>
          <button ref={closeButton} type="button" className={styles.close} aria-label="Close 3D explorer"
            title="Close" autoFocus onClick={() => dialog.current?.close()}><Icon name="close" /></button>
        </header>
        <div className={styles.workspace}>
          <div className={styles.stage}>
            {Scene && status !== 'error' && (
              <Scene key={attempt} ref={scene} src={src} label={alt} instructionsId={instructionsId} mode={mode}
                person={person} cube={cube} scale={scale} onStatus={setStatus} className={styles.canvas} />
            )}
            {status !== 'ready' && <img className={styles.placeholder} src={posterSrc} alt={alt} />}
            <div className={status === 'ready' ? 'sr-only' : styles.notice}>
              <span role="status">
                {status === 'ready' ? '3D model ready.' : status === 'error' ? 'The 3D view couldn’t load.' : 'Loading model…'}
              </span>
              {status === 'error' && (
                <button type="button" onClick={() => {
                  closeButton.current?.focus();
                  setStatus('loading');
                  setAttempt(n => n + 1);
                }}>Try again</button>
              )}
            </div>
            {status === 'ready' && (
              <div className={styles.camera} role="group" aria-label="Camera controls">
                <select aria-label="Arrow button and key action" value={mode}
                  onChange={event => setMode(event.target.value as ArrowMode)}>
                  <option>Rotate</option>
                  <option>Pan</option>
                </select>
                <div>
                  {(['left', 'right', 'up', 'down'] as const).map(direction => (
                    <Tool key={direction} icon={direction} label={`${mode} ${direction}`}
                      action={() => scene.current?.move(direction, mode)} />
                  ))}
                </div>
                <div>
                  <Tool icon="minus" label="Zoom out" action={() => scene.current?.zoom(1 / 1.25)} />
                  <Tool icon="plus" label="Zoom in" action={() => scene.current?.zoom(1.25)} />
                  <Tool icon="reset" label="Reset view" action={() => scene.current?.reset()} />
                </div>
              </div>
            )}
          </div>
          <aside className={styles.inspector} aria-label="Scale and measurements">
            {reference && bounds && (
              <fieldset className={styles.group}>
                <legend>Display scale</legend>
                <div className={styles.scaleChoices}>
                  <label><input type="radio" name={titleId + '-scale'} checked={!lifeSize} onChange={() => setLifeSize(false)} />Simulation model</label>
                  <label><input type="radio" name={titleId + '-scale'} checked={lifeSize} onChange={() => setLifeSize(true)} />Estimated life size</label>
                </div>
                {lifeSize && <p className={styles.note}>Scaled to a reference length of {measure(reference.length)}. <a href={reference.source}>{reference.label}</a></p>}
              </fieldset>
            )}
            <fieldset className={styles.group} disabled={status !== 'ready'}>
              <legend>Compare at scale</legend>
              <Reference name="Person" size="1.7 m tall" icon="person" checked={person} toggle={() => setPerson(p => !p)} />
              <Reference name="Cube" size="1 m per side" icon="model" checked={cube} toggle={() => setCube(c => !c)} />
            </fieldset>
            {bounds && (
              <div className={styles.group} aria-live="polite" aria-atomic="true">
                <h3>{lifeSize ? 'Estimated dimensions' : 'Model dimensions'}</h3>
                <dl className={styles.dimensions}>
                  {(['length', 'height', 'width'] as const).map(axis => (
                    <div key={axis}><dt>{axis}</dt><dd>{measure(bounds[axis] * scale)}</dd></div>
                  ))}
                </dl>
                <p className={styles.note}>{modelId === 'keuppia_levante-robot'
                  ? 'The full span includes all eight outstretched arms.'
                  : 'Full extent of the displayed pose.'}</p>
              </div>
            )}
          </aside>
        </div>
        <footer className={styles.footer}>
          {status === 'ready' && (
            <span id={instructionsId}>
              Drag to rotate. Use the arrow buttons or keys to {mode.toLowerCase()}. Scroll, pinch or use + and − to zoom. Press Home to reset.
            </span>
          )}
          {source && <a href={source}>Model source</a>}
        </footer>
      </div>
    </dialog>,
    document.body,
  );
}

export default function SpecimenExplorer(props: Props) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className={styles.launch} aria-haspopup="dialog"
        aria-label={`Explore in 3D: ${props.name}${props.modelLabel ? ', ' + props.modelLabel : ''}`}
        onClick={() => setOpen(true)}><Icon name="model" />Explore in 3D</button>
      {open && <ExplorerDialog {...props} onClose={() => setOpen(false)} />}
    </>
  );
}
