import { expect, test } from '@playwright/test';

const server = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';
const description = 'A red balloon drifts over a quiet city at dawn, then lands in a park.';

test('video pipeline: create, plan fallback, storyboard renders', async ({ page }, testInfo) => {
	test.setTimeout(180000);
	await page.setViewportSize({ width: 1440, height: 1000 });
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	await page.goto(`${server}/#/video-pipeline`);
	await expect(page.locator('#pipeline-description')).toBeVisible();
	await page.locator('#pipeline-description').fill(description);
	await page.locator('#pipeline-duration').fill('6');
	await page.getByRole('button', { name: 'Create pipeline' }).click();
	await expect(page.getByRole('heading', { name: 'Storyboard' })).toBeVisible();
	const storyboard = page.locator('section').filter({ has: page.getByRole('heading', { name: 'Storyboard' }) });
	await page.screenshot({ path: testInfo.outputPath('pipeline-created.png'), fullPage: true });

	// The local UI test server intentionally has no resident chat model. The
	// deterministic fallback is the usable route in that state and must still
	// produce a full-duration, renderable shot.
	await storyboard.getByRole('button', { name: 'Use one-shot plan' }).click();
	await expect(storyboard.locator('article').first()).toBeVisible();
	const shots = storyboard.locator('article');
	expect(await shots.count()).toBeGreaterThan(0);
	await expect(shots.last()).toContainText(/0.0s → 6.0s/);
	await page.screenshot({ path: testInfo.outputPath('pipeline-planned.png'), fullPage: true });
	expect(errors, errors.join('; ')).toHaveLength(0);
});
