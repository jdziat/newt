import { defineConfig } from '@playwright/test';

/**
 * Playwright config for running e2e tests against a live llama-server.
 *
 * Usage:
 *   TEST_SERVER_URL=http://127.0.0.1:8081 \
 *     npx playwright test tests/e2e/ --config=playwright-e2e.config.ts
 *
 * Unlike the default playwright.config.ts, this does NOT start its own server.
 * You must start llama-server manually before running tests.
 */
export default defineConfig({
	testDir: 'tests/e2e',
	timeout: 180000,
	use: {
		baseURL: process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081',
		headless: true,
		// A Chrome binary can provide H.264 playback absent from some Chromium builds.
		launchOptions: process.env.TEST_BROWSER_EXECUTABLE
			? { executablePath: process.env.TEST_BROWSER_EXECUTABLE }
			: undefined,
	},
});
