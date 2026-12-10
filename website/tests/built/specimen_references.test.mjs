// Follow the same collection → specimen → fossil record links a visitor sees.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

const build = new URL('../../build/', import.meta.url);

function mainContent(route) {
  const html = readFileSync(new URL(route.slice(1) + '.html', build), 'utf8');
  const main = html.match(/<main\b[^>]*>([\s\S]*?)<\/main>/);
  assert.ok(main, `Missing main content on ${route}`);
  return main[1];
}

test('every collection card opens a 3D explorer and its species fossil record', () => {
  const cards = [...mainContent('/animals').matchAll(/<article\b[^>]*>([\s\S]*?)<\/article>/g)];
  assert.ok(cards.length > 0, 'Animal collection has no specimen cards');
  const names = cards.map(([, card]) => card.match(/<h2>([^<]+)<\/h2>/)[1]);
  assert.deepEqual(names, [...names].sort((a, b) => a.localeCompare(b, 'en')), 'Collection should open in A–Z order');
  const speciesRoutes = new Map();
  for (const [, card] of cards) {
    const route = card.match(/href="(\/animals\/[a-z_]+)"/)?.[1];
    const species = card.match(/<i>([^<]+)<\/i>/)?.[1];
    assert.ok(route && species, 'Each card needs a specimen route and scientific name');
    assert.ok(!speciesRoutes.has(species), `Duplicate collection entry for ${species}`);
    speciesRoutes.set(species, route);
    const profile = mainContent(route);
    assert.match(profile, /<button\b[^>]*aria-label="Explore in 3D\b/i, `Missing explorer on ${route}`);

    const referenceRoute = '/docs/fossil-record/' + species.toLowerCase().replaceAll(' ', '_');
    assert.ok(profile.includes(`href="${referenceRoute}"`), `Missing ${referenceRoute} link on ${route}`);
    const record = mainContent(referenceRoute);
    assert.ok(record.includes(`<h1>${species}</h1>`), `Incorrect species heading on ${referenceRoute}`);
    assert.match(record, /<h2\b[^>]*id="reconstructing-the-model"/, `Missing reconstruction notes on ${referenceRoute}`);
    const references = record.match(/<h2\b[^>]*id="references"[^>]*>[\s\S]*?<\/h2>([\s\S]*?)<\/ul>/)?.[1];
    assert.match(references ?? '', /href="https?:\/\//, `Missing published source links on ${referenceRoute}`);
  }

  const triceratops = speciesRoutes.get('Triceratops horridus');
  assert.equal(triceratops, '/animals/triceratops');
  const robotRoute = '/animals/triceratops_horridus';
  assert.ok(mainContent(triceratops).includes(`href="${robotRoute}"`), 'Triceratops must link to its training robot');
  const robot = mainContent(robotRoute);
  assert.match(robot, /<button\b[^>]*aria-label="Explore in 3D: Triceratops, Robot model"/);
  assert.ok(robot.includes('href="/docs/fossil-record/triceratops_horridus"'));
  assert.ok(robot.includes('href="/animals/triceratops_horridus?version=anatomical"'));
  assert.ok(mainContent(triceratops).includes('href="/docs/models/triceratops_horridus/anatomical"'));
});
