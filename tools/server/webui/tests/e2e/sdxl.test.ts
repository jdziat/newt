import { expect, test } from '@playwright/test';

const SERVER_URL = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8080';

function findModel(models: any, ...keywords: string[]) {
	return models.data?.find((m: any) => {
		const id = m.id.toLowerCase();
		return keywords.every(k => id.includes(k.toLowerCase()));
	});
}

async function ensureModelLoaded(page: any, modelKeywords: string[], modelPathKeyword: string, maxWaitSec = 120) {
	const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
	const status = await statusResp.json();
	if (status.model_loaded && status.model_path?.toLowerCase().includes(modelPathKeyword)) {
		return true;
	}

	// Unload first if wrong model is loaded
	await page.request.post(`${SERVER_URL}/v1/diffusion/models/unload`);
	await page.waitForTimeout(2000);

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

test.describe('Stable Diffusion XL E2E', () => {
	test.beforeEach(async ({ page }) => {
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(2000);
	});

	test('sdxl model loads via API', async ({ page }) => {
		test.setTimeout(300000);
		const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
		const models = await modelsResp.json();
		console.log('Available models:', JSON.stringify(models.data?.map((m: any) => m.id) ?? []));

		const sdxlModel = findModel(models, 'stable-diffusion-xl');
		if (!sdxlModel) {
			test.skip(true, 'SDXL model not available');
			return;
		}
		console.log(`Found SDXL model: ${sdxlModel.id}, path: ${sdxlModel.path}`);

		// Unload current model first to avoid conflicts
		await page.request.post(`${SERVER_URL}/v1/diffusion/models/unload`);
		await page.waitForTimeout(2000);

		const loadResp = await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
			data: { model: sdxlModel.path }
		});
		expect(loadResp.ok()).toBeTruthy();

		for (let i = 0; i < 120; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (s.model_loaded) {
				console.log(`SDXL model loaded after ${i * 2}s`);
				break;
			}
			await page.waitForTimeout(2000);
		}

		const status = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
		expect(status.model_loaded).toBeTruthy();
	});

	test('sdxl generates 512x512 via API', async ({ page }) => {
		// KNOWN ISSUE: SDXL sd.cpp GGUF missing CLIP-G tensor mappings in sdcpp-compat.
		// Generation crashes with GGML_ASSERT(ggml_can_mul_mat) due to missing text_encoder_2.
		test.skip(true, 'SDXL generation crashes - sdcpp-compat missing CLIP-G tensor mappings');
		test.setTimeout(600000);

		// Cancel any in-progress generation
		await page.request.post(`${SERVER_URL}/v1/images/cancel`).catch(() => {});
		await page.waitForTimeout(2000);

		const loaded = await ensureModelLoaded(page, ['stable-diffusion-xl'], 'sdxl');
		if (!loaded) {
			test.skip(true, 'SDXL model not available');
			return;
		}

		// Wait for any previous generation to complete
		for (let i = 0; i < 30; i++) {
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (!s.is_generating) break;
			await page.waitForTimeout(1000);
		}

		const genResp = await page.request.post(`${SERVER_URL}/v1/images/generations`, {
			data: {
				prompt: 'a professional photo of a red sports car parked on a city street, golden hour lighting',
				negative_prompt: 'blurry, low quality, deformed',
				size: '512x512',
				n: 1,
				steps: 20,
				cfg_scale: 7.0,
				seed: 42,
				response_format: 'b64_json'
			},
			timeout: 600000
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

	test('sdxl generates via web UI', async ({ page }) => {
		// KNOWN ISSUE: Same as API test - SDXL missing CLIP-G tensor mappings
		test.skip(true, 'SDXL generation crashes - sdcpp-compat missing CLIP-G tensor mappings');
		test.setTimeout(600000);

		const loaded = await ensureModelLoaded(page, ['stable-diffusion-xl'], 'sdxl');
		if (!loaded) {
			test.skip(true, 'SDXL model not available');
			return;
		}
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(3000);

		const promptInput = page.locator('textarea').first();
		await expect(promptInput).toBeVisible({ timeout: 5000 });
		await promptInput.fill('a majestic mountain landscape with a crystal clear lake');

		const stepsInput = page.locator('input[type="number"]').first();
		await stepsInput.fill('20');

		const cfgInput = page.locator('input[type="number"]').nth(1);
		await cfgInput.fill('7');

		const generateBtn = page.locator('button:has-text("Generate")').first();
		await generateBtn.click();
		console.log('Clicked Generate for SDXL');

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
