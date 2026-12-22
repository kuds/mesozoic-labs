import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {Box3, MeshBasicMaterial, Vector3} from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';

const dataDir = new URL('../src/data/', import.meta.url);
const modelsDir = new URL('../static/models/', import.meta.url);
const catalog = JSON.parse(readFileSync(new URL('species.generated.json', dataDir), 'utf8'));
const dimensions = JSON.parse(readFileSync(new URL('modelDimensions.generated.json', dataDir), 'utf8'));
const specimenKeys = new Set([
  ...catalog.models.map(model => model.species === 'triceratops_horridus' && model.embodiment === 'anatomical'
    ? 'triceratops-anatomical'
    : `${model.species}-${model.embodiment}`),
  'keuppia_levante-robot',
  'nanaimoteuthis_haggarti-anatomical',
  'stegosaurus_stenops-anatomical',
  'triceratops-60cm-capsule',
  'triceratops-concept',
]);

test('every catalog embodiment and standalone specimen has measurements', () => {
  for (const key of specimenKeys) assert.ok(Object.hasOwn(dimensions, key), key);
});

// Check the decoded vertices with the same loader as the viewer. A stale manifest,
// swapped axes or a model exported in centimetres would distort the comparisons.
for (const [key, measures] of Object.entries(dimensions)) {
  test(`${key} loads at its stated dimensions on the comparison floor`, async () => {
    const bytes = readFileSync(new URL(key + '.glb', modelsDir));
    const glb = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    // A plain material avoids the browser image decoder in this geometry-only check.
    const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).register(() => ({
      name: 'geometry-only',
      loadMaterial: async () => new MeshBasicMaterial(),
    }));
    const {scene} = await loader.parseAsync(glb, '');
    const bounds = new Box3().setFromObject(scene, true);
    const size = bounds.getSize(new Vector3());

    for (const [axis, measured] of [['length', size.x], ['height', size.y], ['width', size.z]]) {
      assert.ok(Number.isFinite(measured) && measured > 0, `${key} has invalid ${axis}`);
      assert.ok(Math.abs(measures[axis] - measured) < 0.001,
        `${key} ${axis}: displayed ${measures[axis]} m, measured ${measured} m`);
    }
    assert.ok(Math.abs(bounds.min.y) < 0.001, `${key} must rest at y=0 for the comparisons`);
  });
}

test('models retain the physical scales documented by the source studies', () => {
  // Representative reference-pose measurements (m). A 10% tolerance allows
  // small changes in surface tessellation, landmark placement and pose.
  const referenceLengths = {
    'allosaurus_fragilis-anatomical': 7.27,
    'compsognathus_longipes-anatomical': 1.138,
    'compsognathus_longipes-robot': 0.471,
    'dibothrosuchus_elaphros-anatomical': 1.296,
    'nanaimoteuthis_haggarti-anatomical': 8,
    'stegosaurus_stenops-anatomical': 5.79,
    'triceratops-anatomical': 7.19,
    'triceratops-60cm-capsule': 1.2,
    'triceratops-concept': 1.5,
    'triceratops_horridus-robot': 1.2,
    'tyrannosaurus_rex-anatomical': 2.557,
    'velociraptor_mongoliensis-anatomical': 1.736,
  };
  for (const [key, length] of Object.entries(referenceLengths)) {
    assert.ok(Math.abs(dimensions[key].length / length - 1) < 0.1, `${key} should span about ${length} m`);
  }
  // The Brachiosaurus review measures the scaled model at 2.977 m at the snout.
  const brachiosaurus = dimensions['brachiosaurus_altithorax-anatomical'];
  assert.ok(brachiosaurus.height > 2.9 && brachiosaurus.height < 3.3);
  // Keuppia measures 0.316 m from mantle to forward arm. The full envelope
  // includes backward-reaching arms (each arm is about 0.202 m long).
  const keuppia = dimensions['keuppia_levante-robot'];
  assert.ok(keuppia.length >= 0.316 && keuppia.length < 0.43);
});
