import { expect, test } from '@playwright/test';

const SERVER_URL = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8080';

function findModel(models: any, ...keywords: string[]) {
	return models.data?.find((m: any) => {
		const id = m.id.toLowerCase();
		return keywords.every(k => id.includes(k.toLowerCase()));
	});
}

async function ensureModelLoaded(page: any, modelKeywords: string[], modelPathKeyword: string, maxWaitSec = 180) {
	const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
	const status = await statusResp.json();
	if (status.model_loaded && status.model_path?.toLowerCase().includes(modelPathKeyword)) {
		return true;
	}

	const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
	const models = await modelsResp.json();
	const model = findModel(models, ...modelKeywords);
	if (!model) return false;

	await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
		data: { model: model.path }
	});

	for (let i = 0; i < maxWaitSec / 2; i++) {
		const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
		if (s.model_loaded) {
			console.log(`Model loaded after ${i * 2}s`);
			return true;
		}
		await page.waitForTimeout(2000);
	}
	return false;
}

test.describe('FLUX.1 Dev E2E', () => {
	test.beforeEach(async ({ page }) => {
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(2000);
	});

	test('flux1-dev model loads via API', async ({ page }) => {
		test.setTimeout(300000);
		const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
		const models = await modelsResp.json();
		console.log('Available models:', JSON.stringify(models.data?.map((m: any) => m.id) ?? []));

		// Match "flux1-dev" but not "flux-2-klein" or "schnell"
		const fluxModel = models.data?.find((m: any) => {
			const id = m.id.toLowerCase();
			return id.includes('flux1-dev') || (id.includes('flux') && id.includes('dev') && !id.includes('klein') && !id.includes('schnell'));
		});
		if (!fluxModel) {
			test.skip(true, 'FLUX.1 Dev model not available');
			return;
		}
		console.log(`Found FLUX.1 Dev model: ${fluxModel.id}, path: ${fluxModel.path}`);

		const loadResp = await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
			data: { model: fluxModel.path }
		});
		expect(loadResp.ok()).toBeTruthy();

		for (let i = 0; i < 180; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (s.model_loaded) {
				console.log(`FLUX.1 Dev model loaded after ${i * 2}s`);
				break;
			}
			await page.waitForTimeout(2000);
		}

		const status = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
		expect(status.model_loaded).toBeTruthy();
	});

	test('flux1-dev generates 256x256 via API', async ({ page }) => {
		test.setTimeout(600000);

		// Match flux1-dev specifically
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path?.toLowerCase().includes('flux1-dev')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const fluxModel = models.data?.find((m: any) => {
				const id = m.id.toLowerCase();
				return id.includes('flux1-dev') || (id.includes('flux') && id.includes('dev') && !id.includes('klein') && !id.includes('schnell'));
			});
			if (!fluxModel) {
				test.skip(true, 'FLUX.1 Dev model not available');
				return;
			}
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: fluxModel.path }
			});
			for (let i = 0; i < 180; i++) {
				const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
				if (s.model_loaded) break;
				await page.waitForTimeout(2000);
			}
		}

		const genResp = await page.request.post(`${SERVER_URL}/v1/images/generations`, {
			data: {
				prompt: 'a photorealistic portrait of a woman with flowing red hair, studio lighting',
				size: '256x256',
				n: 1,
				steps: 20,
				cfg_scale: 3.5,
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

	test('flux1-dev generates via web UI', async ({ page }) => {
		test.setTimeout(600000);

		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path?.toLowerCase().includes('flux1-dev')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const fluxModel = models.data?.find((m: any) => {
				const id = m.id.toLowerCase();
				return id.includes('flux1-dev') || (id.includes('flux') && id.includes('dev') && !id.includes('klein') && !id.includes('schnell'));
			});
			if (!fluxModel) {
				test.skip(true, 'FLUX.1 Dev model not available');
				return;
			}
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: fluxModel.path }
			});
			for (let i = 0; i < 180; i++) {
				const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
				if (s.model_loaded) break;
				await page.waitForTimeout(2000);
			}
			await page.goto(`${SERVER_URL}/#/images`);
			await page.waitForTimeout(3000);
		}

		const promptInput = page.locator('textarea').first();
		await expect(promptInput).toBeVisible({ timeout: 5000 });
		await promptInput.fill('a cozy cabin in the woods during winter, snow falling');

		const stepsInput = page.locator('input[type="number"]').first();
		await stepsInput.fill('20');

		const cfgInput = page.locator('input[type="number"]').nth(1);
		await cfgInput.fill('3.5');

		const generateBtn = page.locator('button:has-text("Generate")').first();
		await generateBtn.click();
		console.log('Clicked Generate for FLUX.1 Dev');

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

		console.log(`Results: sawCancel=${sawCancel}, sawImage=${sawImage}`);
		expect(sawImage).toBeTruthy();
	});
});
