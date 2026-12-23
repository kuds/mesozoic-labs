// Run after Docusaurus builds the site. Follow the public links and read the files a
// visitor receives, including the replay asset with its webpack-generated name.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {existsSync, readFileSync} from 'node:fs';

const build = new URL('../../build/', import.meta.url);
const studies = new URL('../../src/data/studies/', import.meta.url);

function page(path) {
  const html = readFileSync(new URL(path + '.html', build), 'utf8');
  const main = html.match(/<main\b[^>]*>[\s\S]*?<\/main>/);
  assert.ok(main, `${path} has no main content`);
  return main[0];
}

for (const [slug, recording, reportedDistance] of [
  ['keuppia_levante', 'arm.gif', result => (1000 * result.tip_displacement_m).toFixed(1)],
  ['nanaimoteuthis_haggarti', 'swim.gif', result => result.metrics.straight.forward_m.toFixed(3)],
]) {
  test(`the collection and guide lead to the verified ${slug} replay`, () => {
    const route = '/animals/' + slug;
    assert.ok(page('animals').includes(`href="${route}"`), `missing collection entry for ${slug}`);
    const guide = page('docs/aquatic-models');
    assert.ok(guide.includes(`href="${route}#replay"`), `missing guide link for ${slug}`);

    const profile = page('animals/' + slug);
    const result = JSON.parse(readFileSync(new URL(`${slug}/validation.json`, studies), 'utf8'));
    const distance = reportedDistance(result);
    assert.ok(profile.includes(distance) && guide.includes(distance), `missing measured distance ${distance} for ${slug}`);
    const detail = `img/animals/${slug}-detail.webp`;
    assert.ok(profile.includes(`src="/${detail}"`), `no anatomical close-up on ${slug}`);
    assert.ok(existsSync(new URL(detail, build)), `unpublished close-up: ${detail}`);
    assert.ok(profile.includes('id="replay"'), `no replay section for ${slug}`);
    assert.ok(profile.includes('href="/docs/aquatic-models"'), `no experiment guide on ${slug}`);

    const media = [...profile.matchAll(/(?:href|src)="(\/[^"]+\.gif)"/g)].map(match => match[1]);
    const assets = [...new Set(media)];
    assert.equal(assets.length, 1, `expected one locally bundled GIF in ${slug}, found ${assets.join(', ')}`);
    const replay = readFileSync(new URL(assets[0].slice(1), build));
    const original = readFileSync(new URL(`${slug}/${recording}`, studies));
    assert.ok(replay.equals(original), `served replay differs from src/data/studies/${slug}/${recording}`);
    const image = [...profile.matchAll(/<img\b[^>]*>/g)].map(match => match[0])
      .find(tag => tag.includes(`src="${assets[0]}"`));
    assert.ok(image, `no embedded replay image for ${slug}`);
    // A GIF logical screen descriptor stores its width and height directly after its six-byte signature.
    for (const [attribute, offset] of [['width', 6], ['height', 8]]) {
      assert.ok(image.includes(`${attribute}="${replay.readUInt16LE(offset)}"`), `incorrect replay ${attribute} for ${slug}`);
    }
  });
}
