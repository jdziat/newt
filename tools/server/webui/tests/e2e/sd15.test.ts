import { expect, test } from '@playwright/test';

const SERVER_URL = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8080';

test.describe('Stable Diffusion 1.5 E2E', () => {
	test.beforeEach(async ({ page }) => {
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(2000);
	});

	test('sd15 model loads via API', async ({ page }) => {
		test.setTimeout(300000);

		const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
		const models = await modelsResp.json();
		console.log('Available models:', JSON.stringify(models.data?.map((m: any) => m.id) ?? []));

		const sd15Model = models.data?.find((m: any) =>
			m.id.toLowerCase().includes('stable-diffusion-v1-5') ||
			m.id.toLowerCase().includes('sd-v1-5') ||
			m.id.toLowerCase().includes('sd15')
		);
		if (!sd15Model) {
			test.skip(true, 'SD 1.5 model not available');
			return;
		}
		console.log(`Found SD 1.5 model: ${sd15Model.id}, path: ${sd15Model.path}`);

		// Unload current model first to avoid conflicts
		await page.request.post(`${SERVER_URL}/v1/diffusion/models/unload`);
		await page.waitForTimeout(2000);

		const loadResp = await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
			data: { model: sd15Model.path }
		});
		expect(loadResp.ok()).toBeTruthy();

		for (let i = 0; i < 60; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (s.model_loaded) {
				console.log(`SD 1.5 model loaded after ${i * 2}s`);
				break;
			}
			await page.waitForTimeout(2000);
		}

		const status = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
		expect(status.model_loaded).toBeTruthy();
		console.log('Model status:', JSON.stringify(status));
	});

	test('sd15 generates 512x512 via API', async ({ page }) => {
		test.setTimeout(300000);

		// Cancel any in-progress generation first
		await page.request.post(`${SERVER_URL}/v1/images/cancel`).catch(() => {});
		await page.waitForTimeout(2000);

		// Ensure SD 1.5 is loaded (match v1-5 specifically, not SDXL)
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path?.includes('v1-5')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const sd15Model = models.data?.find((m: any) =>
				m.id.toLowerCase().includes('stable-diffusion-v1-5')
			);
			if (!sd15Model) {
				test.skip(true, 'SD 1.5 model not available');
				return;
			}
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/unload`);
			await page.waitForTimeout(1000);
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: sd15Model.path }
			});
			for (let i = 0; i < 60; i++) {
				const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
				if (s.model_loaded) break;
				await page.waitForTimeout(2000);
			}
		}

		// Wait for any previous generation to complete
		for (let i = 0; i < 30; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (!s.is_generating) break;
			await page.waitForTimeout(1000);
		}

		const genResp = await page.request.post(`${SERVER_URL}/v1/images/generations`, {
			data: {
				prompt: 'a photo of a cat sitting on a windowsill, natural light, high quality',
				negative_prompt: 'blurry, low quality',
				size: '512x512',
				n: 1,
				steps: 20,
				cfg_scale: 7.0,
				seed: 42,
				response_format: 'b64_json'
			},
			timeout: 300000
		});

		if (!genResp.ok()) {
			const errBody = await genResp.text();
			console.log(`API error ${genResp.status()}: ${errBody}`);
		}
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

	test('sd15 generates via web UI at 512x512', async ({ page }) => {
		test.setTimeout(300000);

		// Cancel any in-progress generation first
		await page.request.post(`${SERVER_URL}/v1/images/cancel`).catch(() => {});
		await page.waitForTimeout(2000);

		// Ensure SD 1.5 is loaded
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path?.includes('v1-5')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const sd15Model = models.data?.find((m: any) =>
				m.id.toLowerCase().includes('stable-diffusion-v1-5')
			);
			if (!sd15Model) {
				test.skip(true, 'SD 1.5 model not available');
				return;
			}
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: sd15Model.path }
			});
			for (let i = 0; i < 60; i++) {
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
		await promptInput.fill('a beautiful sunset over the ocean with orange and purple clouds');

		// Set steps to 20 (SD 1.5 standard)
		const stepsInput = page.locator('input[type="number"]').first();
		await stepsInput.fill('20');

		// Set CFG to 7 (SD 1.5 standard)
		const cfgInput = page.locator('input[type="number"]').nth(1);
		await cfgInput.fill('7');

		await page.screenshot({ path: '/tmp/e2e-sd15-form.png', fullPage: true });

		// Click Generate
		const generateBtn = page.locator('button:has-text("Generate")').first();
		await generateBtn.click();
		console.log('Clicked Generate for SD 1.5 512x512');

		let sawImage = false;
		let sawCancel = false;

		for (let i = 0; i < 180; i++) {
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

		await page.screenshot({ path: '/tmp/e2e-sd15-result.png', fullPage: true });
		console.log(`Results: sawCancel=${sawCancel}, sawImage=${sawImage}`);
		expect(sawImage).toBeTruthy();
	});
});
