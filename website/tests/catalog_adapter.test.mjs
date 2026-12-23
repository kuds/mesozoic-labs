// Check that the site's code reads every field of the generated catalog and shows the stages and results with
// the right names. The catalog may hold no published result, so fixtures/published_results.json has two that
// mesozoic-labs built in its own tests: a complete run and one with a failed stage.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import * as react from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import ts from 'typescript';
import {CATALOG} from './catalog.mjs';
import {load, readSource} from './load-typescript.mjs';

const {createElement} = react;
const jsx = createRequire(import.meta.url)('react/jsx-runtime');
const RESULTS = JSON.parse(readFileSync(new URL('fixtures/published_results.json', import.meta.url), 'utf8'));
const ADAPTER = readSource('data/species.ts');
const PAGE = readSource('components/AnimalPage/index.tsx');

/** The adapter over a copy of the catalog that `edit` has changed. */
function adapt(edit = () => {}) {
  const catalog = structuredClone(CATALOG);
  edit(catalog, (species, embodiment = 'anatomical') =>
    catalog.models.find(model => model.species === species && model.embodiment === embodiment));
  return load('data/species.ts', {'./species.generated.json': {default: catalog}});
}

const catalogTables = data => load('components/SpeciesCatalog/index.tsx',
  {react, 'react/jsx-runtime': jsx, '@site/src/data/species': data});

function animalPage(data, slug) {
  const styles = {default: new Proxy({}, {get: (_, name) => name})};
  const tag = name => ({default: ({to, children}) => createElement(name, {href: to}, children)});
  const shared = {
    react,
    'react/jsx-runtime': jsx,
    '@docusaurus/Link': tag('a'),
    './styles.module.css': styles,
    './movement.module.css': styles,
  };
  const nothing = {default: () => null};
  const Page = load('components/AnimalPage/index.tsx', {
    ...shared,
    '@docusaurus/router': {useLocation: () => ({search: ''})},
    '@docusaurus/useIsBrowser': {default: () => false},
    '@theme/Layout': tag('div'),
    '@site/src/components/SharePreview': nothing,
    '@site/src/components/SpeciesVideoSection/descriptions': load('components/SpeciesVideoSection/descriptions.ts'),
    '@site/src/data/animals': load('data/animals.ts', {'./species': data}),
    '@site/src/data/species': data,
    './AnimalHeader': {AnimalHeader: () => null},
    './BrachiosaurusEvidence': nothing,
    './interpretation': load('components/AnimalPage/interpretation.ts'),
    './MovementStudy': load('components/AnimalPage/MovementStudy.tsx', {
      ...shared, '@docusaurus/useBaseUrl': {default: path => path},
    }),
  }).default;
  return renderToStaticMarkup(createElement(Page, {slug}));
}

test('the adapter refuses a catalog of another schema version', () => {
  assert.throws(() => adapt(catalog => { catalog.schema_version += 1; }), /schema_version must be/);
  assert.throws(() => adapt(catalog => { catalog.schema_version -= 1; }), /schema_version must be/);
});

test('each Raw type of the adapter declares exactly the fields the catalog has', () => {
  const file = ts.createSourceFile('species.ts', ADAPTER, ts.ScriptTarget.ES2022, true);
  const fields = members => Object.fromEntries(members.map(member => [member.name.text, member.type]));
  const types = Object.fromEntries(file.statements.filter(ts.isInterfaceDeclaration)
    .map(declaration => [declaration.name.text, fields(declaration.members)]));
  // The type written inside another one, such as the video of a stage, which is an object or null.
  const inner = type => fields((ts.isUnionTypeNode(type) ? type.types.find(ts.isTypeLiteralNode) : type).members);

  const {models} = CATALOG;
  const stages = models.flatMap(model => model.stages);
  const results = [...RESULTS, ...models.flatMap(model => model.historical_results)];
  const deliverables = results.flatMap(result => result.deliverables);
  const videos = stages.map(stage => stage.video).filter(Boolean);
  assert.ok(videos.length, 'at least one published video is needed to check the video fields');
  for (const [name, declared, rows] of [
    ['RawCatalog', types.RawCatalog, [CATALOG]],
    ['RawSpecies', types.RawSpecies, models],
    ['RawStage', types.RawStage, stages],
    ['RawStage.video', inner(types.RawStage.video), videos],
    ['RawResult', types.RawResult, results],
    ['RawResult.provenance', inner(types.RawResult.provenance), results.map(result => result.provenance)],
    ['RawResultStage', types.RawResultStage, results.flatMap(result => result.stages)],
    ['RawResultDeliverable', types.RawResultDeliverable, deliverables],
    ['RawHeadlineMetric', types.RawHeadlineMetric, deliverables.flatMap(row => row.headline)],
    ['RawSuccessMetric', types.RawSuccessMetric, models.flatMap(model => model.success_metrics)],
    ['RawDeliverableMetric', types.RawDeliverableMetric, models.flatMap(model => model.deliverable_metrics)],
  ]) {
    assert.deepEqual(Object.keys(declared).sort(), [...new Set(rows.flatMap(Object.keys))].sort(), name);
  }
});

test('a model page shows the pass criteria of its stages as the catalog words them', () => {
  const data = adapt((_, find) => { find('triceratops_horridus', 'robot').stages[0].pass_criteria = 'Published gate description'; });
  const {SpeciesStages} = catalogTables(data);
  const html = renderToStaticMarkup(createElement(SpeciesStages, {species: data.requireModel('triceratops_horridus', 'robot')}));
  assert.ok(html.includes('<td>Published gate description</td>'));
  // The adapter refuses a catalog with an empty criterion.
  assert.throws(() => adapt(catalog => { catalog.models[0].stages[0].pass_criteria = ' '; }), /missing pass criteria/);
});

test('the Runs column counts runs and seeds in the words of the mesozoic-labs catalog', () => {
  // _format_replication in environments/shared/species_catalog.py gives the same four strings.
  for (const [runs, seeds, provisional, text] of [
    [1, 1, false, '1 run of 1 seed'],
    [2, 2, false, '2 runs of 2 seeds'],
    [1, 2, true, '1 run of 2 seeds; provisional'],
    [2, 3, true, '2 runs of 3 seeds; provisional'],
  ]) {
    const data = adapt((_, find) => {
      const result = structuredClone(RESULTS[1]);
      Object.assign(result.deliverables[0], {replication_count: runs, certification_seeds: seeds, provisional});
      find('tyrannosaurus_rex').historical_results = [result];
    });
    const {PublishedResults} = catalogTables(data);
    const html = renderToStaticMarkup(createElement(PublishedResults, {species: data.requireModel('tyrannosaurus_rex', 'anatomical')}));
    assert.ok(html.includes(`<td>${text}</td>`), text);
  }
});

test('an animal page names stages and results by the catalog’s own identity', () => {
  const data = adapt((_, find) => {
    const rex = find('tyrannosaurus_rex');
    // Recover has an ID and a label but no stage number.
    const recover = rex.stages.find(stage => stage.id === 'recover');
    assert.equal(recover.number, null);
    recover.video = {...rex.stages.find(stage => stage.id === 'hold').video, model_revision_status: 'current', verification_status: 'verified'};
    // The primary deliverable is the second one, so a page that takes the first is caught.
    const result = structuredClone(RESULTS[1]);
    result.deliverables.reverse();
    result.deliverables[1].headline[0].value = 0.9;
    Object.assign(result.provenance, {model_revision_status: 'current', verification_status: 'verified'});
    rex.historical_results = [result];
  });
  const html = animalPage(data, 'tyrannosaurus_rex');
  const name = 'Tyrannosaurus rex (Anatomical)';
  assert.ok(html.includes(`aria-label="${name} simulation, stage recover: Recover (silent video)"`));
  assert.ok(html.includes(`aria-label="${name} simulation, stage 1: Hold (silent video)"`));
  assert.ok(html.includes('PPO simulation · current model · verified recording'));
  assert.ok(html.includes('PPO simulation · historical model · unverified recording'));
  assert.ok(html.includes('<p class="label">Recover</p>'));
  assert.ok(html.includes('PPO · 2026-03-15 · current model · verified</p>'));
  assert.ok(html.includes('<strong>0.90 (provisional, 1 of 2 seeds)</strong> Seeds clean at all six headings LCB95'));
  assert.ok(html.includes('/blob/main/' + RESULTS[1].summary_path));
  assert.ok(!animalPage(adapt(), 'tyrannosaurus_rex').includes('Published run'));
  // The rows are keyed by the stage ID, and nothing on the page uses the old numbers or the old headline.
  assert.match(PAGE, /key=\{stage\.id\}/);
  assert.doesNotMatch(PAGE, /stage\.number/);
  assert.doesNotMatch(ADAPTER, /maxAverageForwardVelocity/);
});
