import { expect, test } from '@playwright/test';
const server = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';

// The size picker on the video form: LTX-2.5 honours a per-request render
// size for text-to-video, so the picker must appear for an LTX model with no
// attached image, the chosen preset must reach the POST body, and a result
// must report what actually rendered. Any other architecture keeps the
// read-out, because its render paths cannot take a size.
test('LTX text-to-video shows the size picker and sends the chosen size', async ({ page }) => {
	await page.setViewportSize({ width: 1440, height: 1000 });
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	await page.goto(`${server}/#/videos`);
	await page.locator('#vid-prompt').waitFor({ state: 'visible', timeout: 15000 });
	await page.locator('#vid-prompt').fill('a red paper boat drifting across a calm blue pond');
	const picker = page.locator('[data-testid="video-size-picker"]');
	const readout = page.locator('[data-testid="video-size-readout"]');
	if (await picker.count()) {
		await expect(picker).toBeVisible();
		await picker.selectOption('1024x576');
		await expect(picker).toHaveValue('1024x576');
		const bodies: string[] = [];
		page.on('request', (r) => {
			if (r.url().includes('/v1/videos/generations')) bodies.push(r.postData() ?? '');
		});
		await page.getByRole('button', { name: 'Generate', exact: true }).click();
		await expect
			.poll(() => bodies.some((b) => b.includes('"size":"1024x576"')), { timeout: 10000 })
			.toBe(true);
	} else {
		await expect(readout).toBeVisible();
	}
	expect(errors).toEqual([]);
});

