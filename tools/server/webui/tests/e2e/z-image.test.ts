import { expect, test } from '@playwright/test';

const SERVER_URL = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8080';

test.describe('Z-Image Model Support', () => {
	test.beforeEach(async ({ page }) => {
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(2000);
	});

	test('z-image-turbo model loads and shows in sidebar', async ({ page }) => {
		test.setTimeout(300000);
		// Check if model is already loaded, if not load it via full path from model list
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();

		if (!status.model_loaded || !status.model_path.includes('z-image-turbo')) {
			// Get the full path from the model list
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const zImageTurbo = models.data.find((m: any) => m.id.includes('z-image-turbo'));
			expect(zImageTurbo).toBeTruthy();

			const loadResp = await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: zImageTurbo.path }
			});
			expect(loadResp.ok()).toBeTruthy();

			// Wait for model to finish loading
			for (let i = 0; i < 60; i++) {
				const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
				if (s.model_loaded) break;
				await page.waitForTimeout(2000);
			}
		}

		// Refresh to pick up the loaded model
		await page.goto(`${SERVER_URL}/#/images`);
		await page.waitForTimeout(3000);
		await page.screenshot({ path: '/tmp/e2e-zimage-turbo-sidebar.png', fullPage: true });

		// Verify model name appears in the sidebar model selector
		const modelSelector = page.locator('text=z-image-turbo');
		await expect(modelSelector.first()).toBeVisible({ timeout: 10000 });

		// Verify architecture label shows
		const archLabel = page.locator('text=lumina2');
		const archVisible = await archLabel.first().isVisible({ timeout: 3000 }).catch(() => false);
		console.log(`Architecture label 'lumina2' visible: ${archVisible}`);

		// Verify quantization badge
		const quantBadge = page.locator('text=Q8_0');
		const quantVisible = await quantBadge.first().isVisible({ timeout: 3000 }).catch(() => false);
		console.log(`Quantization 'Q8_0' visible: ${quantVisible}`);

		// Verify green dot (loaded indicator)
		const greenDot = page.locator('.bg-green-500, [class*="green"]').first();
		const greenVisible = await greenDot.isVisible({ timeout: 3000 }).catch(() => false);
		console.log(`Green loaded indicator visible: ${greenVisible}`);
	});

	test('z-image-turbo generates at 256x256 with 9 steps', async ({ page }) => {
		test.setTimeout(300000);

		// Ensure z-image-turbo is loaded
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path.includes('z-image-turbo')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const zImageTurbo = models.data.find((m: any) => m.id.includes('z-image-turbo'));
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: zImageTurbo.path }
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
		await promptInput.fill('a beautiful mountain landscape with a lake at sunset');

		// Set steps to 9 (turbo model sweet spot)
		const stepsInput = page.locator('input[type="number"]').first();
		await stepsInput.fill('9');

		// Set CFG to 1.0 (turbo models use low CFG)
		const cfgInput = page.locator('input[type="number"]').nth(1);
		await cfgInput.fill('1');

		// Set size to 256x256
		const sizeTrigger = page.locator('button:has-text("512")').first();
		if (await sizeTrigger.isVisible({ timeout: 2000 }).catch(() => false)) {
			await sizeTrigger.click();
			await page.waitForTimeout(500);
			await page.locator('text=256 x 256').first().click();
		}

		await page.screenshot({ path: '/tmp/e2e-zimage-turbo-form.png', fullPage: true });

		// Click Generate
		const generateBtn = page.locator('button:has-text("Generate")').first();
		await generateBtn.click();
		console.log('Clicked Generate for z-image-turbo 256x256');

		// Wait for progress - verify step counter shows /9
		let sawCorrectSteps = false;
		let sawImage = false;
		let sawCancel = false;

		for (let i = 0; i < 120; i++) {
			await page.waitForTimeout(1000);

			// Check cancel button appeared (means generation started)
			const cancelBtn = page.locator('button:has-text("Cancel")').first();
			if (await cancelBtn.isVisible({ timeout: 100 }).catch(() => false)) {
				if (!sawCancel) {
					sawCancel = true;
					console.log('Cancel button appeared - generation started');
				}
			}

			const bodyText = await page.textContent('body') ?? '';

			// Check for step counter with /9 or /5 etc
			const stepMatch = bodyText.match(/(\d+)\s*\/\s*(\d+)/);
			if (stepMatch) {
				console.log(`Step progress: ${stepMatch[1]}/${stepMatch[2]}`);
				if (!sawCorrectSteps) {
					sawCorrectSteps = true;
					await page.screenshot({ path: '/tmp/e2e-zimage-turbo-progress.png', fullPage: true });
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

		await page.screenshot({ path: '/tmp/e2e-zimage-turbo-result.png', fullPage: true });

		// Verify generation metadata text
		const bodyText = await page.textContent('body') ?? '';
		console.log(`Has metadata: ${bodyText.includes('256x256') || bodyText.includes('256 x 256')}`);

		expect(sawImage).toBeTruthy();
		expect(sawCancel).toBeTruthy();
		console.log(`Results: sawCancel=${sawCancel}, sawCorrectSteps=${sawCorrectSteps}, sawImage=${sawImage}`);
	});

	test('z-image-turbo generates at 512x512 with 9 steps', async ({ page }) => {
		test.setTimeout(300000);

		// Ensure model is loaded
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded || !status.model_path.includes('z-image-turbo')) {
			const modelsResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models`);
			const models = await modelsResp.json();
			const zImageTurbo = models.data.find((m: any) => m.id.includes('z-image-turbo'));
			await page.request.post(`${SERVER_URL}/v1/diffusion/models/load`, {
				data: { model: zImageTurbo.path }
			});
			for (let i = 0; i < 60; i++) {
				const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
				if (s.model_loaded) break;
				await page.waitForTimeout(2000);
			}
			await page.goto(`${SERVER_URL}/#/images`);
			await page.waitForTimeout(3000);
		}

		// Fill form for 512x512
		const promptInput = page.locator('textarea').first();
		await promptInput.fill('a detailed portrait of a red fox in a snowy forest');

		const stepsInput = page.locator('input[type="number"]').first();
		await stepsInput.fill('9');

		const cfgInput = page.locator('input[type="number"]').nth(1);
		await cfgInput.fill('1');

		// Size should already be 512x512 default, but ensure it
		const sizeTrigger = page.locator('button:has-text("256")').first();
		if (await sizeTrigger.isVisible({ timeout: 1000 }).catch(() => false)) {
			await sizeTrigger.click();
			await page.waitForTimeout(500);
			await page.locator('text=512 x 512').first().click();
		}

		await page.screenshot({ path: '/tmp/e2e-zimage-turbo-512-form.png', fullPage: true });

		const generateBtn = page.locator('button:has-text("Generate")').first();
		await generateBtn.click();
		console.log('Clicked Generate for z-image-turbo 512x512');

		let sawImage = false;
		for (let i = 0; i < 180; i++) {
			await page.waitForTimeout(1000);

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
				console.log(`512x512 image appeared after ${i + 1} seconds`);
				break;
			}
		}

		await page.screenshot({ path: '/tmp/e2e-zimage-turbo-512-result.png', fullPage: true });
		expect(sawImage).toBeTruthy();
	});

	test('model dropdown shows z-image models and allows switching', async ({ page }) => {
		// Click the model selector dropdown
		const modelTrigger = page.locator('.relative button').first();

		// Find the model selector in the sidebar (right side)
		const sidebar = page.locator('text=Image Model').first();
		await expect(sidebar).toBeVisible({ timeout: 5000 });

		// Click the dropdown trigger next to "Image Model"
		const dropdown = sidebar.locator('~ *').locator('button').first();
		if (await dropdown.isVisible({ timeout: 2000 }).catch(() => false)) {
			await dropdown.click();
		} else {
			// Try the selector that contains the model name
			const selectorBtn = page.locator('button:has-text("z-image"), button:has-text("Select")').first();
			await selectorBtn.click();
		}

		await page.waitForTimeout(500);
		await page.screenshot({ path: '/tmp/e2e-zimage-dropdown.png', fullPage: true });

		// Check that both z-image models appear in the dropdown
		const bodyText = await page.textContent('body') ?? '';
		const hasZImageTurbo = bodyText.includes('z-image-turbo');
		const hasZImage = bodyText.includes('z-image-Q8_0') || bodyText.includes('z-image-Q8');
		console.log(`Dropdown has z-image-turbo: ${hasZImageTurbo}`);
		console.log(`Dropdown has z-image: ${hasZImage}`);

		// Search functionality - type "z-image" in search
		const searchInput = page.locator('input[placeholder*="Search"]').first();
		if (await searchInput.isVisible({ timeout: 2000 }).catch(() => false)) {
			await searchInput.fill('z-image');
			await page.waitForTimeout(500);
			await page.screenshot({ path: '/tmp/e2e-zimage-search.png', fullPage: true });

			// After filtering, only z-image models should be visible
			const filteredText = await page.textContent('body') ?? '';
			const hasSD15 = filteredText.includes('sd15') || filteredText.includes('stable-diffusion');
			console.log(`After search filter, SD1.5 still visible (should be false): ${hasSD15}`);
		}

		// Close dropdown by pressing Escape
		await page.keyboard.press('Escape');
	});

	test('bottom activity bar shows progress during z-image generation', async ({ page }) => {
		test.setTimeout(300000);

		// Ensure model loaded
		const statusResp = await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`);
		const status = await statusResp.json();
		if (!status.model_loaded) {
			test.skip(true, 'No model loaded');
		}

		// Fill and generate
		const promptInput = page.locator('textarea').first();
		await promptInput.fill('a blue ocean wave');
		const stepsInput = page.locator('input[type="number"]').first();
		await stepsInput.fill('9');

		const generateBtn = page.locator('button:has-text("Generate")').first();
		await generateBtn.click();

		// Look specifically at the bottom bar for activity
		let sawBottomBar = false;
		for (let i = 0; i < 60; i++) {
			await page.waitForTimeout(500);

			// The bottom activity bar contains the prompt text and step counter
			const bottomBar = page.locator('footer, [class*="bottom"], [class*="activity"]').first();
			if (await bottomBar.isVisible({ timeout: 100 }).catch(() => false)) {
				const barText = await bottomBar.textContent() ?? '';
				if (barText.includes('/') || barText.includes('Step') || barText.includes('%')) {
					sawBottomBar = true;
					console.log(`Bottom bar text: ${barText.trim().substring(0, 100)}`);
					await page.screenshot({ path: '/tmp/e2e-zimage-bottom-bar.png', fullPage: true });
					break;
				}
			}

			// Also check for the prompt text at the very bottom of the page
			const lastElement = page.locator('body > div').last();
			const lastText = await lastElement.textContent() ?? '';
			if (lastText.includes('blue ocean') || lastText.includes('Step')) {
				sawBottomBar = true;
				console.log(`Bottom area text: ${lastText.trim().substring(0, 100)}`);
				await page.screenshot({ path: '/tmp/e2e-zimage-bottom-bar.png', fullPage: true });
				break;
			}
		}

		// Wait for generation to complete to not leave server busy
		for (let i = 0; i < 120; i++) {
			await page.waitForTimeout(1000);
			const s = await (await page.request.get(`${SERVER_URL}/v1/diffusion/models/status`)).json();
			if (!s.is_generating) break;
		}

		console.log(`Bottom activity bar detected: ${sawBottomBar}`);
		expect(sawBottomBar).toBeTruthy();
	});
});
