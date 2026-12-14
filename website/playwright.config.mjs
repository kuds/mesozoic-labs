import {defineConfig} from '@playwright/test';

const baseURL = 'http://127.0.0.1:4173';

export default defineConfig({
  testDir: './tests/a11y',
  fullyParallel: true,
  workers: process.env.CI ? 2 : 3,
  use: {
    baseURL,
    launchOptions: {executablePath: process.env.CHROMIUM_PATH},
  },
  projects: [
    {name: 'desktop', use: {viewport: {width: 1280, height: 800}, colorScheme: 'light'}},
    {name: 'narrow', use: {viewport: {width: 320, height: 640}, colorScheme: 'dark', reducedMotion: 'reduce'}},
  ],
  webServer: {
    command: 'npm run serve -- --host 127.0.0.1 --port 4173 --no-open',
    url: baseURL,
  },
});
