import { expect, test } from '@playwright/test';

const SERVER_URL = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';

test.describe('Image Generation E2E', () => {
	test('web UI loads', async ({ page }) => {
		await page.goto(SERVER_URL);
		await expect(page.getByText('Images', { exact: true }).first()).toBeVisible();
	});

	test('can navigate to images page via hash route', async ({ page }, testInfo) => {
		await page.goto(`${SERVER_URL}/#/images`);
		await expect(
			page.getByRole('heading', { name: 'Image Generation', exact: true })
		).toBeVisible();
		await expect(page.getByRole('textbox', { name: 'Prompt', exact: true })).toBeVisible();
		await page.screenshot({ path: testInfo.outputPath('images-page.png'), fullPage: true });
	});

	test('image generation form is functional', async ({ page }, testInfo) => {
		await page.goto(`${SERVER_URL}/#/images`);
		const prompt = page.getByRole('textbox', { name: 'Prompt', exact: true });
		await prompt.fill('a red cat on a green couch');
		await expect(prompt).toHaveValue('a red cat on a green couch');
		await page.screenshot({ path: testInfo.outputPath('form-filled.png'), fullPage: true });
	});

	test('generates an image and shows progress', async ({ page }, testInfo) => {
		test.setTimeout(300000);
		const prompt = 'a red cat on a green couch';
		const steps = 8;
		const pageErrors: string[] = [];
		page.on('pageerror', (error) => pageErrors.push(error.message));

		await page.goto(`${SERVER_URL}/#/images`);
		await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill(prompt);
		await page
			.getByRole('spinbutton', { name: 'Denoising steps', exact: true })
			.fill(String(steps));
		if (process.env.TEST_KREA2_SAMPLER === 'euler_ancestral') {
			await page.getByRole('button', { name: 'Show advanced settings', exact: true }).click();
			await page
				.getByRole('combobox', { name: 'Sampler', exact: true })
				.selectOption('euler_ancestral');
			await page
				.getByLabel('Ancestral noise (eta)', { exact: true })
				.fill(process.env.TEST_KREA2_ETA ?? '1');
			await page.getByRole('spinbutton', { name: 'Seed, -1 for random', exact: true }).fill('0');
		}
		await page.screenshot({ path: testInfo.outputPath('before-generate.png'), fullPage: true });

		const responsePromise = page.waitForResponse(
			(response) =>
				new URL(response.url()).pathname.endsWith('/v1/images/generations') &&
				response.request().method() === 'POST'
		);
		await page.getByRole('button', { name: 'Generate', exact: true }).click();
		const response = await responsePromise;
		expect(response.status()).toBe(200);
		if (process.env.TEST_KREA2_SAMPLER === 'euler_ancestral') {
			expect(response.request().postDataJSON()).toMatchObject({
				sampler: 'euler_ancestral',
				eta: Number(process.env.TEST_KREA2_ETA ?? '1'),
				seed: 0
			});
		}
		expect(response.headers()['content-type']).toContain('text/event-stream');

		// Require the activity bar's actual step counter, not unrelated numeric text.
		await expect(page.getByText(new RegExp(`^Step [1-9]\\d*/${steps}$`)).first()).toBeVisible({
			timeout: 180000
		});
		await page.screenshot({ path: testInfo.outputPath('progress.png'), fullPage: true });

		// A preview thumbnail or a completed HTTP response is not a rendered result.
		const result = page.getByRole('img', { name: `${prompt} #1`, exact: true });
		await expect(result).toBeVisible({ timeout: 180000 });
		await expect
			.poll(() =>
				result.evaluate(
					(image: HTMLImageElement) =>
						image.complete && image.naturalWidth > 0 && image.naturalHeight > 0
				)
			)
			.toBe(true);
		await page.screenshot({ path: testInfo.outputPath('after-generate.png'), fullPage: true });
		// The gallery scrolls inside the app shell, so a page screenshot can clip
		// the result even with fullPage enabled. Preserve the actual image too.
		await result.screenshot({ path: testInfo.outputPath('generated-image.png') });

		const events = (await response.text())
			.split(/\r?\n/)
			.filter((line) => line.startsWith('data:'))
			.map((line) => line.slice(5).trim())
			.filter((data) => data && data !== '[DONE]')
			.map((data) => JSON.parse(data));
		const progress = events.filter((event) => typeof event.step === 'number');
		if (process.env.TEST_KREA2_SAMPLER === 'euler_ancestral') {
			expect(events.find((event) => Array.isArray(event.data))).toMatchObject({
				sampler: 'euler_ancestral',
				eta: Number(process.env.TEST_KREA2_ETA ?? '1'),
				seed: 0
			});
		}
		expect(progress.length).toBeGreaterThan(0);
		expect(progress.some((event) => event.step > 0 && event.total_steps === steps)).toBe(true);
		expect(events.some((event) => event.error)).toBe(false);
		expect(pageErrors).toEqual([]);
		await testInfo.attach('progress-events', {
			body: JSON.stringify(
				progress.map(({ step, total_steps, progress }) => ({ step, total_steps, progress }))
			),
			contentType: 'application/json'
		});
	});
});
