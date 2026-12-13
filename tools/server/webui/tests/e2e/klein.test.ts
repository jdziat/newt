import { expect, test } from '@playwright/test';

const SERVER_URL = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8080';

test.describe('FLUX2 Klein 9B E2E', () => {
	test.beforeEach(async ({ page }) => {
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(2000);
	});

	test('klein model loads via API', async ({ page }) => {
		// Check available models
		const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
		const models = await modelsResp.json();
		console.log('Available models:', JSON.stringify(models.data?.map((m: any) => m.id) ?? []));

		const kleinModel = models.data?.find((m: any) => m.id.toLowerCase().includes('klein'));
		expect(kleinModel).toBeTruthy();
		console.log(`Found Klein model: ${kleinModel.id}, path: ${kleinModel.path}`);

		// Load the Klein model
		const loadResp = await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
			data: { model: kleinModel.path }
		});
		expect(loadResp.ok()).toBeTruthy();

		// Wait for model to finish loading (Klein 9B Q8_0 takes a while)
		for (let i = 0; i < 120; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (s.model_loaded) {
				console.log(`Klein model loaded after ${i * 2}s`);
				break;
			}
			await page.waitForTimeout(2000);
		}

		const status = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
		expect(status.model_loaded).toBeTruthy();
		console.log('Model status:', JSON.stringify(status));
	});

	test('klein generates 256x256 via API', async ({ page }) => {
		test.setTimeout(300000);

		// Ensure Klein is loaded
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path?.includes('klein')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const kleinModel = models.data?.find((m: any) => m.id.toLowerCase().includes('klein'));
			if (!kleinModel) {
				test.skip(true, 'Klein model not available');
				return;
			}
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: kleinModel.path }
			});
			for (let i = 0; i < 120; i++) {
				const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
				if (s.model_loaded) break;
				await page.waitForTimeout(2000);
			}
		}

		// Generate via API
		const genResp = await page.request.post(`${SERVER_URL}/v1/images/generations`, {
			data: {
				prompt: 'a cat sitting on a windowsill, natural light',
				size: '256x256',
				n: 1,
				steps: 4,
				cfg_scale: 1.0,
				seed: 42,
				response_format: 'b64_json'
			},
			timeout: 300000
		});

		expect(genResp.ok()).toBeTruthy();
		const result = await genResp.json();
		console.log('API response keys:', Object.keys(result));

		// Check we got image data back
		expect(result.data).toBeTruthy();
		expect(result.data.length).toBeGreaterThan(0);
		expect(result.data[0].b64_json).toBeTruthy();

		// Verify it's a valid PNG (starts with iVBOR for PNG base64)
		const b64 = result.data[0].b64_json;
		expect(b64.startsWith('iVBOR')).toBeTruthy();
		console.log(`Got image: ${b64.length} base64 chars`);
	});

	test('klein generates via web UI at 256x256', async ({ page }) => {
		test.setTimeout(300000);

		// Ensure Klein is loaded
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path?.includes('klein')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const kleinModel = models.data?.find((m: any) => m.id.toLowerCase().includes('klein'));
			if (!kleinModel) {
				test.skip(true, 'Klein model not available');
				return;
			}
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: kleinModel.path }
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
		await promptInput.fill('a golden retriever puppy playing in autumn leaves');

		// Set steps to 4 (Klein distilled sweet spot)
		const stepsInput = page.locator('input[type="number"]').first();
		await stepsInput.fill('4');

		// Set CFG to 1.0 (Klein uses no CFG)
		const cfgInput = page.locator('input[type="number"]').nth(1);
		await cfgInput.fill('1');

		// Set size to 256x256
		const sizeTrigger = page.locator('button:has-text("512")').first();
		if (await sizeTrigger.isVisible({ timeout: 2000 }).catch(() => false)) {
			await sizeTrigger.click();
			await page.waitForTimeout(500);
			await page.locator('text=256 x 256').first().click();
		}

		await page.screenshot({ path: '/tmp/e2e-klein-form.png', fullPage: true });

		// Click Generate
		const generateBtn = page.locator('button:has-text("Generate")').first();
		await generateBtn.click();
		console.log('Clicked Generate for Klein 256x256');

		// Wait for progress and image
		let sawProgress = false;
		let sawImage = false;
		let sawCancel = false;

		for (let i = 0; i < 180; i++) {
			await page.waitForTimeout(1000);

			// Check cancel button (means generation started)
			const cancelBtn = page.locator('button:has-text("Cancel")').first();
			if (await cancelBtn.isVisible({ timeout: 100 }).catch(() => false)) {
				if (!sawCancel) {
					sawCancel = true;
					console.log('Cancel button appeared - generation started');
				}
			}

			const bodyText = await page.textContent('body') ?? '';

			// Check for step progress
			const stepMatch = bodyText.match(/(\d+)\s*\/\s*(\d+)/);
			if (stepMatch) {
				console.log(`Step progress: ${stepMatch[1]}/${stepMatch[2]}`);
				if (!sawProgress) {
					sawProgress = true;
					await page.screenshot({ path: '/tmp/e2e-klein-progress.png', fullPage: true });
				}
			}

			// Check for generated image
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

		await page.screenshot({ path: '/tmp/e2e-klein-result.png', fullPage: true });
		console.log(`Results: sawCancel=${sawCancel}, sawProgress=${sawProgress}, sawImage=${sawImage}`);

		expect(sawImage).toBeTruthy();
	});
});
