import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

test('the six-heading hold pages preserve the distinct Triceratops displacement limits', () => {
  for (const [embodiment, limit] of [['anatomical', 0.025], ['robot', 0.0008]]) {
    const page = new URL(`../../build/docs/models/triceratops_horridus/${embodiment}.html`, import.meta.url);
    const html = readFileSync(page, 'utf8');
    assert.ok(html.includes('seeds clean at all six headings'), embodiment);
    // The default locale formatter incorrectly rounded the robot's 0.8 mm limit to 1 mm.
    assert.ok(html.includes(`max_window_displacement_m ≤ ${limit},`), `${embodiment} should display ${limit} m`);
  }
});
