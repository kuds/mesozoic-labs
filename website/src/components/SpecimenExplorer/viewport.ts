import * as THREE from 'three';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {makeMetreCube, makePerson} from './references';

export type SceneStatus = 'loading' | 'ready' | 'error';
export type ArrowMode = 'Rotate' | 'Pan';
export type Direction = 'left' | 'right' | 'up' | 'down';
export interface SceneHandle {
  move(direction: Direction, mode: ArrowMode): void;
  zoom(factor: number): void;
  reset(): void;
}

interface Display {
  person: boolean;
  cube: boolean;
  scale: number;
}

function release(root: THREE.Object3D) {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();
  root.traverse(object => {
    if (!(object instanceof THREE.Mesh || object instanceof THREE.Line)) return;
    geometries.add(object.geometry);
    for (const material of [object.material].flat()) {
      materials.add(material);
      for (const value of Object.values(material)) {
        if (value instanceof THREE.Texture) textures.add(value);
      }
    }
  });
  textures.forEach(texture => {
    texture.dispose();
    // GLTFLoader uses ImageBitmaps where available. Disposing the GPU texture doesn't close them.
    if (typeof ImageBitmap !== 'undefined' && texture.image instanceof ImageBitmap) texture.image.close();
  });
  materials.forEach(material => material.dispose());
  geometries.forEach(geometry => geometry.dispose());
}

export function createViewport(host: HTMLDivElement, src: string, onStatus: (status: SceneStatus) => void) {
  const renderer = new THREE.WebGLRenderer({alpha: true, antialias: true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;
  const canvas = renderer.domElement;
  canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;outline-offset:-3px';
  canvas.hidden = true;
  canvas.setAttribute('role', 'group');
  canvas.setAttribute('aria-roledescription', '3D viewer');
  host.append(canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera();
  const homeDirection = new THREE.Vector3(0.35, 0.24, 1).normalize();
  camera.position.copy(homeDirection);
  const controls = new OrbitControls(camera, canvas);
  controls.cursorStyle = 'grab';
  controls.minZoom = 0.4;
  controls.maxZoom = 12;
  controls.maxPolarAngle = Math.PI * 0.5;

  const light = new THREE.DirectionalLight(0xfff5e6, 2.1);
  light.castShadow = true;
  light.shadow.mapSize.set(1024, 1024);
  light.shadow.bias = -0.0003;
  const rim = new THREE.DirectionalLight(0xffecce, 1.2);
  rim.position.set(-0.7, 0.8, -1);
  scene.add(light, light.target, rim, new THREE.HemisphereLight(0xfffcf0, 0xb7c6bb, 2.0));
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({opacity: 0.13}));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  const grid = new THREE.GridHelper(1, 48, '#728c7e', '#8a9e92');
  grid.material.transparent = true;
  grid.material.opacity = 0.19;
  grid.material.depthWrite = false;
  const specimen = new THREE.Group();
  const figure = makePerson();
  const cube = makeMetreCube();
  scene.add(specimen, figure, cube, floor, grid);

  const aborter = new AbortController();
  const bounds = new THREE.Box3();
  let modelSize: THREE.Vector3 | undefined;
  let display: Display = {person: false, cube: false, scale: 1};
  let framedWidth = 1;
  let framedHeight = 1;
  let failed = false;

  function render() {
    if (!failed && modelSize) renderer.render(scene, camera);
  }

  function resize() {
    const {clientWidth: width, clientHeight: height} = host;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    const aspect = width / height;
    const halfHeight = Math.max(framedHeight, framedWidth / aspect) * 0.57;
    camera.top = halfHeight;
    camera.bottom = -halfHeight;
    camera.right = halfHeight * aspect;
    camera.left = -camera.right;
    camera.updateProjectionMatrix();
    render();
  }

  function frame(direction: THREE.Vector3) {
    if (bounds.isEmpty()) return;
    const size = bounds.getSize(new THREE.Vector3());
    const span = size.length();
    bounds.getCenter(controls.target);
    camera.position.copy(controls.target).addScaledVector(direction, 2 * span);
    camera.lookAt(controls.target);
    camera.updateMatrixWorld();
    // Project the bounding box onto the camera's horizontal and vertical axes.
    function projectedSpan(column: number) {
      const axis = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, column);
      return Math.abs(axis.x) * size.x + Math.abs(axis.y) * size.y + Math.abs(axis.z) * size.z;
    }
    framedWidth = projectedSpan(0);
    framedHeight = projectedSpan(1);
    camera.near = span * 0.001;
    camera.far = span * 20;
    camera.zoom = 1;
    controls.update();
    resize();
  }

  function configure(next: Display) {
    display = next;
    if (!modelSize) return;
    const direction = camera.position.clone().sub(controls.target).normalize();
    const size = modelSize.clone().multiplyScalar(display.scale);
    specimen.scale.setScalar(display.scale);
    bounds.min.set(-size.x / 2, 0, -size.z / 2);
    bounds.max.set(size.x / 2, size.y, size.z / 2);
    figure.visible = display.person;
    cube.visible = display.cube;
    const gap = Math.max(size.x * 0.05, 0.12);
    // Put both references beside the specimen on the same ground plane.
    for (const reference of [figure, cube]) {
      if (!reference.visible) continue;
      reference.position.x = 0;
      const box = new THREE.Box3().setFromObject(reference);
      reference.position.x = bounds.max.x + gap - box.min.x;
      box.translate(reference.position);
      bounds.union(box);
    }
    const center = bounds.getCenter(new THREE.Vector3());
    const span = bounds.getSize(new THREE.Vector3()).length();
    grid.scale.setScalar(span * 4);
    grid.position.set(center.x, -span * 0.001, 0);
    floor.scale.setScalar(span * 8);
    floor.position.set(center.x, -span * 0.0012, 0);
    light.position.copy(center).addScaledVector(new THREE.Vector3(0.4, 1.7, 0.9), span);
    light.target.position.copy(center);
    const shadow = light.shadow.camera;
    shadow.left = shadow.bottom = -span * 0.7;
    shadow.right = shadow.top = span * 0.7;
    shadow.near = span * 0.01;
    shadow.far = span * 4;
    shadow.updateProjectionMatrix();
    renderer.shadowMap.needsUpdate = true;
    frame(direction);
  }

  function fail() {
    if (aborter.signal.aborted || failed) return;
    failed = true;
    controls.enabled = false;
    onStatus('error');
  }

  function contextLost(event: Event) {
    event.preventDefault();
    fail();
  }

  async function load() {
    // The plate assets are self-contained GLBs. Abort the download if the visitor closes the viewer.
    const response = await fetch(src, {signal: aborter.signal});
    if (!response.ok) throw new Error(`Model request returned ${response.status}`);
    const data = await response.arrayBuffer();
    const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
    const {scene: model} = await loader.parseAsync(data, '');
    if (aborter.signal.aborted || failed) {
      release(model);
      return;
    }
    specimen.add(model);
    const box = new THREE.Box3().setFromObject(model, true);
    if (box.isEmpty()) throw new Error('Model has no geometry');
    modelSize = box.getSize(new THREE.Vector3());
    // A low side view hides the arms of flat, outstretched specimens such as Keuppia.
    if (modelSize.y < Math.min(modelSize.x, modelSize.z) * 0.35) {
      homeDirection.set(0.4, 1.3, 1).normalize();
      camera.position.copy(homeDirection);
    }
    const center = box.getCenter(new THREE.Vector3());
    model.position.sub(new THREE.Vector3(center.x, box.min.y, center.z));
    for (const group of [specimen, figure, cube]) {
      group.traverse(node => { if (node instanceof THREE.Mesh) node.castShadow = true; });
    }
    configure(display);
    canvas.hidden = false;
    canvas.tabIndex = 0;
    onStatus('ready');
  }

  controls.addEventListener('change', render);
  canvas.addEventListener('webglcontextlost', contextLost);
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  void load().catch(fail);

  return {
    canvas,
    configure,
    move(direction: Direction, mode: ArrowMode) {
      const x = direction === 'left' ? -1 : direction === 'right' ? 1 : 0;
      const y = direction === 'up' ? -1 : direction === 'down' ? 1 : 0;
      if (mode === 'Pan') controls.pan(x * 40, y * 40);
      else if (x) controls.rotateLeft(THREE.MathUtils.degToRad(x * 15));
      else controls.rotateUp(THREE.MathUtils.degToRad(-y * 12));
    },
    zoom(factor: number) {
      if (Number.isFinite(factor) && factor > 0) controls.dollyIn(1 / factor);
    },
    reset() { frame(homeDirection); },
    dispose() {
      aborter.abort();
      observer.disconnect();
      canvas.removeEventListener('webglcontextlost', contextLost);
      controls.removeEventListener('change', render);
      controls.dispose();
      release(scene);
      light.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}
