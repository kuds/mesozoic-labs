import React, {forwardRef, useEffect, useImperativeHandle, useRef} from 'react';
import {createViewport, type SceneHandle, type SceneStatus} from './viewport';

export type {SceneHandle, SceneStatus} from './viewport';

interface Props {
  src: string;
  label: string;
  person: boolean;
  cube: boolean;
  scale?: number;
  onStatus?: (status: SceneStatus) => void;
  className?: string;
}

const Scene = forwardRef<SceneHandle, Props>(function Scene({
  src, label, person, cube, scale = 1, onStatus, className,
}, ref) {
  const host = useRef<HTMLDivElement>(null);
  const viewport = useRef<ReturnType<typeof createViewport> | undefined>(undefined);
  const notify = useRef(onStatus);
  useEffect(() => { notify.current = onStatus; }, [onStatus]);

  useImperativeHandle(ref, () => ({
    orbit: (horizontal, vertical) => viewport.current?.orbit(horizontal, vertical),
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
    viewport.current?.canvas.setAttribute('aria-label',
      `${label}. Use arrow keys to rotate, plus and minus to zoom, and Home to reset.`);
  }, [src, label]);

  useEffect(() => {
    viewport.current?.configure({person, cube, scale});
  }, [src, person, cube, scale]);

  function handleKey(event: React.KeyboardEvent) {
    const view = viewport.current;
    if (!view || event.altKey || event.ctrlKey || event.metaKey) return;
    switch (event.key) {
      case 'ArrowLeft': view.orbit(-15); break;
      case 'ArrowRight': view.orbit(15); break;
      case 'ArrowUp': view.orbit(0, 12); break;
      case 'ArrowDown': view.orbit(0, -12); break;
      case '+': case '=': view.zoom(1.25); break;
      case '-': view.zoom(1 / 1.25); break;
      case 'Home': view.reset(); break;
      default: return;
    }
    event.preventDefault();
  }

  return <div ref={host} className={className} style={{width: '100%', height: '100%'}} onKeyDown={handleKey} />;
});

export default Scene;
