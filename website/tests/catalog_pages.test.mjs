// Compare the hand-written pages with the generated catalog. A model that joins the catalog, leaves it or
// changes its name fails here until its pages follow.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {existsSync, readdirSync, readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {CATALOG} from './catalog.mjs';

const SITE = new URL('../', import.meta.url);
const read = path => readFileSync(new URL(path, SITE), 'utf8');
const models = CATALOG.models.map(({species, embodiment}) => `${species}/${embodiment}`);
const speciesIds = [...new Set(CATALOG.models.map(model => model.species))];
const pascal = id => id.split('_').map(word => word[0].toUpperCase() + word.slice(1)).join('');

for (const {species, embodiment} of CATALOG.models) {
  test(`the ${species} ${embodiment} page shows its catalog entry`, () => {
    const page = read(`docs/models/${species}/${embodiment}.mdx`);
    assert.ok(page.includes("import SpeciesCatalog from '@site/src/components/SpeciesCatalog';"));
    assert.ok(page.includes(`requireModel('${species}', '${embodiment}')`));
    assert.ok(page.includes('<SpeciesCatalog species={'));
    // The README and the catalog page of mesozoic-labs link to /docs/models/<species>/<embodiment>.
    assert.doesNotMatch(page.split('---', 2)[1], /slug:/);
  });
}

test('Git tracks every model page', t => {
  // An ignore rule once hid new pages: they built here and were missing from the checkout that publishes the site.
  const {status, stdout} = spawnSync('git', ['ls-files', 'docs/models'], {cwd: fileURLToPath(SITE), encoding: 'utf8'});
  if (status !== 0) return t.skip('this is not a Git checkout');
  const tracked = new Set(stdout.split('\n'));
  for (const model of models) assert.ok(tracked.has(`docs/models/${model}.mdx`), `git add docs/models/${model}.mdx`);
});

test('each species folder has the name, position and pages of its catalog entries', () => {
  // The catalog lists the species in display order.
  for (const [index, species] of speciesIds.entries()) {
    const entries = CATALOG.models.filter(model => model.species === species);
    const {label, position} = JSON.parse(read(`docs/models/${species}/_category_.json`));
    assert.deepEqual({label, position}, {label: entries[0].species_display_name, position: index + 1}, species);
    const pages = readdirSync(new URL(`docs/models/${species}/`, SITE)).filter(name => name.endsWith('.mdx'));
    assert.deepEqual(pages.sort(), entries.map(model => model.embodiment + '.mdx').sort(), species);
  }
});

test('the introduction links exactly the model pages', () => {
  const linked = [...read('docs/intro.md').matchAll(/\(\/docs\/models\/([a-z_]+\/[a-z_]+)\)/g)].map(match => match[1]);
  assert.deepEqual([...new Set(linked)].sort(), [...models].sort());
});

test('the API overview lists exactly the Gymnasium IDs, in catalog order', () => {
  const listed = [...read('docs/api/overview.md').matchAll(/^- `(MesozoicLabs\/[^`]+)` - /gm)].map(match => match[1]);
  assert.deepEqual(listed, CATALOG.models.map(({species, embodiment}) =>
    `MesozoicLabs/${pascal(species)}-${pascal(embodiment)}-v0`));
});

test('the docs and blog name only notebooks of the catalog', () => {
  const known = new Set(CATALOG.notebooks.map(notebook => notebook.path));
  const named = new Set();
  for (const folder of ['docs/', 'blog/']) {
    for (const path of readdirSync(new URL(folder, SITE), {recursive: true})) {
      if (!/\.mdx?$/.test(path)) continue;
      for (const [notebook] of read(folder + path).matchAll(/notebooks\/[\w./-]+\.ipynb/g)) {
        named.add(notebook);
        assert.ok(known.has(notebook), `${folder}${path} names ${notebook}, which the catalog doesn't list`);
      }
    }
  }
  assert.ok(named.size, 'no page names a notebook');
});

test('the recipes page links the guide to the Drive folders on GitHub', () => {
  assert.ok(read('docs/training/recipes.md').includes('](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/DRIVE_LAYOUT.md)'));
});

test('every video of the catalog is here with its poster', () => {
  const videos = CATALOG.models.flatMap(model => model.stages).flatMap(stage => stage.video ? [stage.video.path] : []);
  assert.ok(videos.length);
  for (const path of videos) {
    for (const file of [path, path.replace('/videos/', '/img/posters/').replace('.mp4', '.jpg')]) {
      assert.ok(existsSync(new URL('static' + file, SITE)), `static${file} is missing: run scripts/pull-labs-data.mjs`);
    }
  }
});
