// Run on the production build. See ACCESSIBILITY.md for setup and manual checks.
import {readdirSync} from 'node:fs';
import {createRequire} from 'node:module';
import {test, expect} from '@playwright/test';

const axePath = createRequire(import.meta.url).resolve('axe-core/axe.min.js');
const pages = readdirSync(new URL('../../build/', import.meta.url), {recursive: true})
  .filter(path => path.endsWith('.html'))
  .map(path => path === 'index.html' ? '/' : '/' + path.slice(0, -5).replaceAll('\\', '/'));

async function visit(page, path) {
  const response = await page.goto(path);
  expect(response.ok()).toBe(true);
  await expect(page.locator('html')).toHaveAttribute('data-has-hydrated', 'true', {timeout: 15_000});
}

async function audit(page) {
  await page.addScriptTag({path: axePath});
  // While the dark colors still fade in, axe would compare the light theme's text with the dark background.
  await page.waitForFunction(() => !document.getAnimations().some(animation => animation instanceof CSSTransition));
  const findings = await page.evaluate(async () => {
    const {violations} = await window.axe.run({
      runOnly: {type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice']},
      resultTypes: ['violations'],
    });
    return violations.flatMap(rule => rule.nodes.map(node => ({
      rule: rule.id, element: node.target, problem: node.failureSummary,
    })));
  });
  expect(findings).toEqual([]);
}

for (const path of [...pages, '/animals?habitat=marine&sort=za', '/animals/triceratops?version=75-cm',
  '/animals/triceratops_horridus?version=anatomical', '/animals/compsognathus_longipes?version=robot']) {
  test(`scan ${path}`, {tag: '@scan'}, async ({page, colorScheme}) => {
    await visit(page, path);
    await expect(page.locator('html')).toHaveAttribute('data-theme', colorScheme);
    await expect(page.getByRole('main')).toHaveCount(1);
    await expect(page.getByRole('heading', {level: 1})).toHaveCount(1);
    await audit(page);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
  });
}

test('skip link bypasses navigation and preferences', async ({page}) => {
  await visit(page, '/');
  await page.keyboard.press('Tab');
  const skip = page.getByRole('link', {name: 'Skip to main content'});
  await expect(skip).toBeFocused();
  await expect(skip).toBeInViewport();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('main')).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', {name: 'Follow the Triceratops build'})).toBeFocused();
});

test('filters keep focus and announce results, manual turns pause rotation', async ({page, reducedMotion}) => {
  await visit(page, '/animals');
  const action = reducedMotion === 'reduce' ? 'Play rotations' : 'Pause rotations';
  await expect(page.getByRole('button', {name: action})).toBeVisible();
  const marine = page.getByRole('link', {name: 'Marine', exact: true});
  await marine.press('Enter');
  await expect(marine).toHaveAttribute('aria-current', 'page');
  await expect(marine).toBeFocused();
  const sort = page.getByRole('combobox', {name: 'Sort by name'});
  await sort.press('ArrowDown');
  await expect(page.getByRole('status').filter({hasText: 'marine animals'})).toContainText('Z to A');
  await expect(sort).toBeFocused();
  const card = page.getByRole('article').filter({hasText: 'Keuppia'});
  await card.getByRole('button', {name: 'Turn Keuppia left'}).press('Enter');
  await expect(page.getByRole('button', {name: 'Play rotations'})).toBeVisible();
  await expect(card.getByRole('status')).toContainText('Keuppia');
  await expect(card.locator('video')).toHaveJSProperty('paused', true);
});

test('mobile menu and table of contents expose their state', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await visit(page, '/docs');
  const toggle = page.getByRole('button', {name: 'Toggle navigation bar'});
  await toggle.press('Enter');
  const menu = page.getByRole('dialog', {name: 'Navigation'});
  await expect(menu).toBeVisible();
  await expect(menu.getByRole('button', {name: 'Close navigation bar'})).toBeFocused();
  const training = menu.getByRole('listitem').filter({
    has: page.getByRole('button', {name: 'Training', exact: true}),
  });
  const category = training.getByRole('button');
  await category.press('Space');
  await expect(category).toHaveAttribute('aria-expanded', 'true');
  // Docusaurus sets aria-expanded before animating the submenu height.
  // Audit the links once the transition has stopped clipping their targets.
  await expect(training.getByRole('list')).toHaveCSS('overflow', 'visible');
  await audit(page);
  await page.keyboard.press('Escape');
  await expect(toggle).toBeFocused();
  await expect(toggle).toHaveAttribute('aria-expanded', 'false');
  const toc = page.getByRole('button', {name: 'On this page'});
  await toc.press('Enter');
  await expect(toc).toHaveAttribute('aria-expanded', 'true');
  await page.getByRole('navigation', {name: 'On this page'}).getByRole('link', {name: 'Key Features'}).press('Enter');
  await expect(page.locator('#key-features')).toBeFocused();
});

test('wide tables scroll by keyboard', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await visit(page, '/docs/models/triceratops_horridus/robot');
  const table = page.getByRole('table', {name: 'Current curriculum configuration'});
  await expect(table).toHaveAttribute('tabindex', '0');
  await table.press('ArrowRight');
  await expect.poll(() => table.evaluate(el => el.scrollLeft)).toBeGreaterThan(0);
});

test('3D explorer has single-pointer controls and restores focus', async ({page}) => {
  // Software WebGL and the axe scan share CPU on hosted runners.
  test.setTimeout(120_000);
  await visit(page, '/animals/brachiosaurus_altithorax');
  const open = page.getByRole('button', {name: /Explore in 3D/});
  await open.press('Enter');
  const dialog = page.getByRole('dialog', {name: /3D explorer.*Brachiosaurus/});
  await expect(dialog.getByRole('button', {name: 'Close 3D explorer'})).toBeFocused();
  await dialog.getByRole('button', {name: 'Rotate up'}).click();
  await dialog.getByRole('combobox').selectOption({label: 'Pan'});
  await dialog.getByRole('button', {name: 'Pan right'}).click();
  await dialog.getByRole('button', {name: 'Reset view'}).click();
  await dialog.getByLabel('Estimated life size').check();
  await expect(dialog.getByText('Estimated dimensions')).toBeVisible();
  await audit(page);
  await page.keyboard.press('Escape');
  await expect(open).toBeFocused();
});

test('cookie preferences dismiss and reopen by keyboard', async ({page}) => {
  await visit(page, '/docs/privacy');
  const measurementId = await page.evaluate(() => window.mzAnalytics?.id);
  if (process.env.CI) expect(measurementId).toBe('G-A11YTEST');
  else test.skip(!measurementId, 'Analytics are disabled in this build');
  const decline = page.getByRole('button', {name: 'Decline cookies'});
  await decline.press('Enter');
  await expect(page.getByRole('link', {name: 'Skip to main content'})).toBeFocused();
  await expect(decline).toHaveCount(0);
  await page.getByRole('button', {name: 'Reset Cookie Preferences'}).press('Enter');
  await expect(decline).toBeInViewport({timeout: 15000});
});

test('word wrapping reports whether it is active', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await visit(page, '/docs/getting-started/quick-start');
  const wrap = page.getByRole('button', {name: 'Toggle word wrap'}).first();
  await expect(wrap).toHaveAttribute('aria-pressed', 'false');
  await wrap.press('Space');
  await expect(wrap).toHaveAttribute('aria-pressed', 'true');
});
