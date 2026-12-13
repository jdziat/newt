import { expect, test } from '@playwright/test';

const SERVER_URL = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8080';

test.describe('Stable Diffusion 3.5 Large E2E', () => {
	test.beforeEach(async ({ page }) => {
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(2000);
	});

	test('sd35 model loads via API', async ({ page }) => {
		test.setTimeout(300000);

		const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
		const models = await modelsResp.json();
		console.log('Available models:', JSON.stringify(models.data?.map((m: any) => m.id) ?? []));

		const sd35Model = models.data?.find((m: any) =>
			m.id.toLowerCase().includes('sd3.5') || m.id.toLowerCase().includes('sd35')
		);
		if (!sd35Model) {
			test.skip(true, 'SD 3.5 model not available');
			return;
		}
		console.log(`Found SD 3.5 model: ${sd35Model.id}, path: ${sd35Model.path}`);

		// Unload current model first to avoid conflicts
		await page.request.post(`${SERVER_URL}/v1/diffusion/models/unload`);
		// Wait for unload to fully complete
		for (let i = 0; i < 10; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (!s.model_loaded && !s.is_loading) break;
			await page.waitForTimeout(1000);
		}

		const loadResp = await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
			data: { model: sd35Model.path }
		});
		expect(loadResp.ok()).toBeTruthy();

		for (let i = 0; i < 120; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (s.model_loaded) {
				console.log(`SD 3.5 model loaded after ${i * 2}s`);
				break;
			}
			await page.waitForTimeout(2000);
		}

		const status = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
		expect(status.model_loaded).toBeTruthy();
		console.log('Model status:', JSON.stringify(status));
	});

	test('sd35 generates 512x512 via API', async ({ page }) => {
		test.setTimeout(600000);

		// Ensure SD 3.5 is loaded
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path?.includes('sd3.5')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const sd35Model = models.data?.find((m: any) =>
				m.id.toLowerCase().includes('sd3.5')
			);
			if (!sd35Model) {
				test.skip(true, 'SD 3.5 model not available');
				return;
			}
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: sd35Model.path }
			});
			for (let i = 0; i < 120; i++) {
				const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
				if (s.model_loaded) break;
				await page.waitForTimeout(2000);
			}
		}

		const genResp = await page.request.post(`${SERVER_URL}/v1/images/generations`, {
			data: {
				prompt: 'a majestic eagle soaring over snow-capped mountains, photorealistic',
				size: '512x512',
				n: 1,
				steps: 20,
				cfg_scale: 4.5,
				seed: 42,
				response_format: 'b64_json'
			},
			timeout: 600000
		});

		expect(genResp.ok()).toBeTruthy();
		const result = await genResp.json();
		console.log('API response keys:', Object.keys(result));

		expect(result.data).toBeTruthy();
		expect(result.data.length).toBeGreaterThan(0);
		expect(result.data[0].b64_json).toBeTruthy();

		const b64 = result.data[0].b64_json;
		expect(b64.startsWith('iVBOR')).toBeTruthy();
		console.log(`Got image: ${b64.length} base64 chars`);
	});

	test('sd35 generates via web UI at 512x512', async ({ page }) => {
		test.setTimeout(600000);

		// Ensure SD 3.5 is loaded
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path?.includes('sd3.5')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const sd35Model = models.data?.find((m: any) =>
				m.id.toLowerCase().includes('sd3.5')
			);
			if (!sd35Model) {
				test.skip(true, 'SD 3.5 model not available');
				return;
			}
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: sd35Model.path }
			});
			for (let i = 0; i < 120; i++) {
				const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
				if (s.model_loaded) break;
				await page.waitForTimeout(2000);
			}
			await page.goto(`${SERVER_URL}/#/images`);
			await page.waitForTimeout(3000);
		}

		// Fill prompt
		const promptInput = page.locator('textarea').first();
		await expect(promptInput).toBeVisible({ timeout: 5000 });
		await promptInput.fill('a futuristic city at night with neon lights reflecting in rain');

		// Set steps to 20
		const stepsInput = page.locator('input[type="number"]').first();
		await stepsInput.fill('20');

		// Set CFG to 4.5 (SD 3.5 recommended)
		const cfgInput = page.locator('input[type="number"]').nth(1);
		await cfgInput.fill('4.5');

		await page.screenshot({ path: '/tmp/e2e-sd35-form.png', fullPage: true });

		// Click Generate
		const generateBtn = page.locator('button:has-text("Generate")').first();
		await generateBtn.click();
		console.log('Clicked Generate for SD 3.5 512x512');

		let sawImage = false;
		let sawCancel = false;

		for (let i = 0; i < 300; i++) {
			await page.waitForTimeout(1000);

			const cancelBtn = page.locator('button:has-text("Cancel")').first();
			if (await cancelBtn.isVisible({ timeout: 100 }).catch(() => false)) {
				if (!sawCancel) {
					sawCancel = true;
					console.log('Cancel button appeared - generation started');
				}
			}

			const imgs = page.locator('img');
			const imgCount = await imgs.count();
			for (let j = 0; j < imgCount; j++) {
				const src = await imgs.nth(j).getAttribute('src');
				if (src && (src.startsWith('data:image') || src.startsWith('blob:'))) {
					sawImage = true;
					break;
				}
			}

			if (sawImage) {
				console.log(`Image appeared after ${i + 1} seconds`);
				break;
			}
		}

		await page.screenshot({ path: '/tmp/e2e-sd35-result.png', fullPage: true });
		console.log(`Results: sawCancel=${sawCancel}, sawImage=${sawImage}`);
		expect(sawImage).toBeTruthy();
	});
});
