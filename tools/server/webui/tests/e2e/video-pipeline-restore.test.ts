import { expect, test } from '@playwright/test';

const server = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';

test('video pipeline restores after navigation and reload', async ({ page }) => {
	test.setTimeout(60000);
	await page.setViewportSize({ width: 1440, height: 900 });
	await page.goto(server + '/#/video-pipeline');
	await expect(page.getByText('Saved pipelines', { exact: true })).toBeVisible({ timeout: 15000 });

	const resume = page.locator('header').getByRole('button').first();
	await resume.click();
	await expect(page.getByTestId('pipeline-stages')).toBeVisible();
	await expect(page.getByText('Reference images (optional)')).toBeVisible();
	await expect(page.getByText('Paste an image directly into the description box.')).toBeVisible();
	await expect(page.getByRole('textbox', { name: 'Search saved video pipelines' })).toBeVisible();

	await page.goto(server + '/#/images');
	await page.goto(server + '/#/video-pipeline');
	await expect(page.getByTestId('pipeline-stages')).toBeVisible();
	await expect(page.getByText('Saved pipelines', { exact: true })).toBeVisible();
	await expect(page.getByText('Paste an image directly into the description box.')).toBeVisible();
	await expect(page.getByRole('textbox', { name: 'Search saved video pipelines' })).toBeVisible();
});
