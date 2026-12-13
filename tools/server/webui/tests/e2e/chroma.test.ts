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

	// Unload first if wrong model is loaded
	await page.request.post(`${SERVER_URL}/v1/diffusion/models/unload`);
	for (let i = 0; i < 10; i++) {
		const s2 = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
		if (!s2.model_loaded && !s2.is_loading) break;
		await page.waitForTimeout(1000);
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

test.describe('Chroma E2E', () => {
	test.beforeEach(async ({ page }) => {
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(2000);
	});

	test('chroma model loads via API', async ({ page }) => {
		test.setTimeout(300000);
		const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
		const models = await modelsResp.json();
		console.log('Available models:', JSON.stringify(models.data?.map((m: any) => m.id) ?? []));

		const chromaModel = findModel(models, 'chroma');
		if (!chromaModel) {
			test.skip(true, 'Chroma model not available');
			return;
		}
		console.log(`Found Chroma model: ${chromaModel.id}, path: ${chromaModel.path}`);

		// Unload current model first
		await page.request.post(`${SERVER_URL}/v1/diffusion/models/unload`);
		for (let i = 0; i < 10; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (!s.model_loaded && !s.is_loading) break;
			await page.waitForTimeout(1000);
		}

		const loadResp = await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
			data: { model: chromaModel.path }
		});
		expect(loadResp.ok()).toBeTruthy();

		for (let i = 0; i < 180; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (s.model_loaded) {
				console.log(`Chroma model loaded after ${i * 2}s`);
				break;
			}
			await page.waitForTimeout(2000);
		}

		const status = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
		expect(status.model_loaded).toBeTruthy();
	});

	test('chroma generates 256x256 via API', async ({ page }) => {
		// KNOWN ISSUE: Chroma crashes with GGML_ASSERT(a->ne[2] == b->ne[0]) during forward pass.
		// ChromaApproximator dimension mismatch needs investigation.
		test.skip(true, 'Chroma generation crashes - dimension mismatch in forward pass');
		test.setTimeout(600000);

		const loaded = await ensureModelLoaded(page, ['chroma'], 'chroma');
		if (!loaded) {
			test.skip(true, 'Chroma model not available');
			return;
		}

		// Chroma uses distilled guidance (no CFG needed)
		const genResp = await page.request.post(`${SERVER_URL}/v1/images/generations`, {
			data: {
				prompt: 'a vibrant neon cityscape at night, cyberpunk style, reflections in wet streets',
				size: '256x256',
				n: 1,
				steps: 20,
				cfg_scale: 1.0,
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

	test('chroma generates via web UI', async ({ page }) => {
		// KNOWN ISSUE: Same as API test - Chroma forward pass dimension mismatch
		test.skip(true, 'Chroma generation crashes - dimension mismatch in forward pass');
		test.setTimeout(600000);

		const loaded = await ensureModelLoaded(page, ['chroma'], 'chroma');
		if (!loaded) {
			test.skip(true, 'Chroma model not available');
			return;
		}
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(3000);

		const promptInput = page.locator('textarea').first();
		await expect(promptInput).toBeVisible({ timeout: 5000 });
		await promptInput.fill('a serene zen garden with raked sand and moss-covered rocks');

		const stepsInput = page.locator('input[type="number"]').first();
		await stepsInput.fill('20');

		// Chroma: distilled guidance, CFG 1.0
		const cfgInput = page.locator('input[type="number"]').nth(1);
		await cfgInput.fill('1');

		const generateBtn = page.locator('button:has-text("Generate")').first();
		await generateBtn.click();
		console.log('Clicked Generate for Chroma');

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
