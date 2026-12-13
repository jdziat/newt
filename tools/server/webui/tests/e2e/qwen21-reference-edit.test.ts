import { expect, test } from '@playwright/test';
import { writeFile } from 'node:fs/promises';

// Isolated live server with Qwen-Image-2.1 loaded; no mocked generation.
const reference = process.env.TEST_QWEN21_REFERENCE;
const server = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';
test('Qwen 2.1 reference attachment produces a rendered edit', async ({ page }, info) => {
	test.skip(!reference, 'Set TEST_QWEN21_REFERENCE to a local reference PNG');
	test.setTimeout(600000);
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	await page.goto(`${server}/#/images`);
	await expect(page.getByTestId('img-reference-button')).toBeVisible();
	await page.locator('input[type=file][accept*="image/png"]').setInputFiles(reference!);
	await expect(page.getByTestId('img-reference-slots')).toBeVisible();
	const prompt = 'Change the background to a snowy mountain landscape. Keep the subject unchanged.';
	await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill(prompt);
	await page.getByRole('spinbutton', { name: 'Denoising steps', exact: true }).fill('40');
	await page.screenshot({ path: info.outputPath('reference-attached.png'), fullPage: true });
	const responsePromise = page.waitForResponse(
		(r) => r.url().endsWith('/v1/images/edits') && r.request().method() === 'POST',
		{ timeout: 540000 }
	);
	await page.getByRole('button', { name: 'Generate from ref', exact: true }).click();
	await expect(page.getByText(/^Step [1-9]\d*\/40$/).first()).toBeVisible({ timeout: 240000 });
	await page.screenshot({ path: info.outputPath('edit-progress.png'), fullPage: true });
	const response = await responsePromise;
	expect(response.status()).toBe(200);
	expect(response.request().postDataJSON().images).toHaveLength(1);
	expect(response.request().postDataJSON().size).toBe('1024x1024');
	const result = page.getByRole('img', { name: `${prompt} #1`, exact: true });
	await expect(result).toBeVisible({ timeout: 30000 });
	await expect
		.poll(() => result.evaluate((el: HTMLImageElement) => el.complete && el.naturalWidth === 1024))
		.toBe(true);
	await page.screenshot({ path: info.outputPath('edit-result.png'), fullPage: true });
	await result.screenshot({ path: info.outputPath('rendered-edit.png') });
	const body = await response.json();
	await writeFile(
		info.outputPath('original-edit.png'),
		Buffer.from(body.data[0].b64_json, 'base64')
	);
	expect(errors).toEqual([]);
});
