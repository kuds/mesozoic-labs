import React, {forwardRef, useEffect, useImperativeHandle, useRef} from 'react';
import {createViewport, type ArrowMode, type SceneHandle, type SceneStatus} from './viewport';

export type {SceneHandle, SceneStatus} from './viewport';

interface Props {
  src: string;
  label: string;
  instructionsId: string;
  mode: ArrowMode;
  person: boolean;
  cube: boolean;
  scale?: number;
  onStatus?: (status: SceneStatus) => void;
  className?: string;
}

const Scene = forwardRef<SceneHandle, Props>(function Scene({
  src, label, instructionsId, mode, person, cube, scale = 1, onStatus, className,
}, ref) {
  const host = useRef<HTMLDivElement>(null);
  const viewport = useRef<ReturnType<typeof createViewport> | undefined>(undefined);
  const notify = useRef(onStatus);
  useEffect(() => { notify.current = onStatus; }, [onStatus]);

  useImperativeHandle(ref, () => ({
    move: (direction, mode) => viewport.current?.move(direction, mode),
    zoom: factor => viewport.current?.zoom(factor),
    reset: () => viewport.current?.reset(),
  }), []);

  useEffect(() => {
    if (!host.current) return;
    notify.current?.('loading');
    try {
      viewport.current = createViewport(host.current, src, status => notify.current?.(status));
    } catch {
      notify.current?.('error'); // WebGL2 can be unavailable or disabled by the browser.
    }
    return () => {
      viewport.current?.dispose();
      viewport.current = undefined;
    };
  }, [src]);

  useEffect(() => {
    viewport.current?.canvas.setAttribute('aria-label', label);
    viewport.current?.canvas.setAttribute('aria-describedby', instructionsId);
  }, [src, label, instructionsId]);

  useEffect(() => {
    viewport.current?.configure({person, cube, scale});
  }, [src, person, cube, scale]);

  function handleKey(event: React.KeyboardEvent) {
    const view = viewport.current;
    if (!view || event.altKey || event.ctrlKey || event.metaKey) return;
    switch (event.key) {
      case 'ArrowLeft': view.move('left', mode); break;
      case 'ArrowRight': view.move('right', mode); break;
      case 'ArrowUp': view.move('up', mode); break;
      case 'ArrowDown': view.move('down', mode); break;
      case '+': case '=': view.zoom(1.25); break;
      case '-': view.zoom(1 / 1.25); break;
      case 'Home': view.reset(); break;
      default: return;
    }
    event.preventDefault();
  }

  return <div ref={host} className={className} onKeyDown={handleKey} />;
});

export default Scene;
