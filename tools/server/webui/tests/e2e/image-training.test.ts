import { test, expect, type Page } from '@playwright/test';

const sourceImage = process.env.TRAINING_TEST_IMAGE;
const gpuEnabled = process.env.TRAINING_GPU_E2E === '1';
const model = process.env.TRAINING_TEST_MODEL || 'krea2-base-q8_0.gguf';
const resumeJob = process.env.TRAINING_RESUME_JOB;
const caption = 'an anthropomorphic shiba inu in a dark suit, standing against a grey backdrop';

async function uploadDataset(page: Page, name: string) {
	await page.goto('/#/training/images');
	await expect(
		page.getByRole('heading', { name: 'Image LoRA training', exact: true })
	).toBeVisible();
	await page.getByText('Create dataset', { exact: true }).click();
	await page.getByLabel('Dataset name', { exact: true }).fill(name);
	await page.getByLabel('Training images', { exact: true }).setInputFiles(sourceImage!);
	await page.getByRole('textbox', { name: /Caption for/ }).fill(caption);
	const response = page.waitForResponse(
		(r) => r.url().endsWith('/items') && r.request().method() === 'POST'
	);
	await page.getByRole('button', { name: 'Save dataset (1 images)', exact: true }).click();
	expect((await response).ok()).toBe(true);
	await expect(
		page.getByRole('combobox', { name: 'Saved dataset', exact: true }).locator('option:checked')
	).toHaveText(`${name} · 1 images`);
}

test('Image LoRA upload workspace at desktop and mobile', async ({ page }, testInfo) => {
	test.skip(!sourceImage, 'Set TRAINING_TEST_IMAGE to a local PNG/JPEG/WebP/BMP.');
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	await page.setViewportSize({ width: 1440, height: 1000 });
	await uploadDataset(page, `browser-upload-${Date.now()}`);
	await page.screenshot({ path: testInfo.outputPath('training-desktop.png'), fullPage: true });
	await page.setViewportSize({ width: 390, height: 844 });
	await page.screenshot({ path: testInfo.outputPath('training-mobile.png'), fullPage: true });
	await page
		.getByRole('heading', { name: '2. Configure training', exact: true })
		.scrollIntoViewIfNeeded();
	await page.screenshot({
		path: testInfo.outputPath('training-mobile-configure.png'),
		fullPage: true
	});
	await page
		.getByRole('heading', { name: '3. Monitor your run', exact: true })
		.scrollIntoViewIfNeeded();
	await page.screenshot({
		path: testInfo.outputPath('training-mobile-monitor.png'),
		fullPage: true
	});
	expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
		true
	);
	expect(errors).toEqual([]);
});

test('Image LoRA dataset to trained adapter to evaluated image', async ({ page }, testInfo) => {
	test.skip(
		!sourceImage || !gpuEnabled,
		'Set TRAINING_TEST_IMAGE and TRAINING_GPU_E2E=1 on an idle GPU server.'
	);
	test.setTimeout(1200000);
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	let name = `browser-lora-${Date.now()}`;
	let job = '';
	if (resumeJob) {
		const saved = await (
			await page.request.get(`/v1/diffusion/training/jobs/${encodeURIComponent(resumeJob)}`)
		).json();
		name = saved.output_name;
		job = saved.id;
		await page.addInitScript(
			(id) => sessionStorage.setItem('llama:image-training-job', id),
			job
		);
		await page.goto('/#/training/images');
	} else {
		await uploadDataset(page, name);
		await page.getByRole('combobox', { name: 'Base model', exact: true }).selectOption(model);
		await page.getByLabel('Adapter name', { exact: true }).fill(name);
		await page.getByLabel('Training steps', { exact: true }).fill('2');
		await page.getByLabel('Resolution', { exact: true }).fill('256');
		await page.getByLabel('Rank', { exact: true }).fill('2');
		await page.getByText('Advanced recipe', { exact: true }).click();
		await page.getByLabel('Alpha', { exact: true }).fill('2');
		await page.getByLabel('Warmup steps', { exact: true }).fill('0');
		await page.getByRole('combobox', { name: 'Scope', exact: true }).selectOption('official');
		await page.getByRole('combobox', { name: 'Text cache', exact: true }).selectOption('fused');
		const preflight = page.waitForResponse(
			(r) => r.url().endsWith('/training/jobs') && r.request().postDataJSON()?.dry_run === true,
			{ timeout: 300000 }
		);
		await page.getByRole('button', { name: 'Preprocess dataset', exact: true }).click();
		const preflightResponse = await preflight;
		expect(preflightResponse.status()).toBe(200);
		expect((await preflightResponse.json()).latent_encoding).toBe('qwen-vae-mean-v2');
		await expect(page.getByText('Preprocessing result', { exact: true })).toBeVisible();
		await page.screenshot({
			path: testInfo.outputPath('training-preprocessed.png'),
			fullPage: true
		});
		const launched = page.waitForResponse(
			(r) =>
				r.url().endsWith('/training/jobs') &&
				r.request().method() === 'POST' &&
				!r.request().postDataJSON()?.dry_run,
			{ timeout: 300000 }
		);
		await page.getByRole('button', { name: 'Start training', exact: true }).click();
		const launchResponse = await launched;
		expect(launchResponse.status()).toBe(202);
		job = (await launchResponse.json()).id;
		await expect(page.getByRole('combobox', { name: 'Training run', exact: true })).toHaveValue(
			job
		);
		await page.reload();
		await expect(page.getByRole('combobox', { name: 'Training run', exact: true })).toHaveValue(
			job
		);
	}
	await expect(page.getByRole('combobox', { name: 'Training run', exact: true })).toHaveValue(job);
	await expect(page.getByText(`${name} · completed`, { exact: true })).toBeVisible({
		timeout: 600000
	});
	await expect(page.getByText('Step 2/2', { exact: false })).toBeVisible();
	await page
		.getByRole('heading', { name: '3. Monitor your run', exact: true })
		.scrollIntoViewIfNeeded();
	await page.screenshot({
		path: testInfo.outputPath('training-complete-reloaded.png'),
		fullPage: true
	});
	const adapters = page.getByRole('combobox', { name: 'Saved adapter', exact: true });
	const artifact = await adapters.locator('option').last().getAttribute('value');
	expect(artifact).toBeTruthy();
	await adapters.selectOption(artifact!);
	await page.getByLabel('Evaluation prompt', { exact: true }).fill(caption);
	await page.getByLabel('Evaluation seed', { exact: true }).fill('42');
	await page.getByLabel('Adapter strength', { exact: true }).fill('0.5');
	console.info('Training completed; evaluating job', job, 'artifact', artifact);
	await page.getByRole('button', { name: 'Evaluate in Images', exact: true }).click();
	await expect(page.getByText(/Evaluation settings loaded:/)).toBeVisible({ timeout: 300000 });
	await expect(page.getByRole('textbox', { name: 'Prompt', exact: true })).toHaveValue(caption);
	await page.getByRole('spinbutton', { name: 'Denoising steps', exact: true }).fill('2');
	const generated = page.waitForResponse(
		(r) => r.url().endsWith('/v1/images/generations') && r.request().method() === 'POST'
	);
	console.info('Evaluation settings loaded; generating image');
	await page.getByRole('button', { name: 'Generate', exact: true }).click();
	const response = await generated;
	expect(response.status()).toBe(200);
	const payload = response.request().postDataJSON();
	expect(payload.seed).toBe(42);
	expect(payload.lora.scale).toBe(0.5);
	await expect(page.getByText(/^Step [12]\/2$/).first()).toBeVisible({ timeout: 180000 });
	await page.screenshot({ path: testInfo.outputPath('evaluation-progress.png'), fullPage: true });
	const image = page.getByRole('img', { name: `${caption} #1`, exact: true });
	await expect(image).toBeVisible({ timeout: 180000 });
	expect(
		await image.evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth > 0)
	).toBe(true);
	const renderedSource = await image.getAttribute('src');
	if (renderedSource?.startsWith('data:image/png;base64,'))
		await testInfo.attach('evaluation-image.png', {
			body: Buffer.from(renderedSource.split(',')[1], 'base64'),
			contentType: 'image/png'
		});
	await page.setViewportSize({ width: 1440, height: 1200 });
	await image.scrollIntoViewIfNeeded();
	await image.screenshot({ path: testInfo.outputPath('evaluation-image.png') });
	await page.screenshot({ path: testInfo.outputPath('evaluation-rendered.png'), fullPage: true });
	if (process.env.TRAINING_EVALUATION_ONLY === '1') {
		expect(errors).toEqual([]);
		return;
	}
	console.info('Evaluation image rendered; starting same-base retraining');
	// A second training run on the same base exercises cleanup of weights merged by evaluation.
	await page.goto('/#/training/images');
	await page
		.getByRole('combobox', { name: 'Saved dataset', exact: true })
		.selectOption({ label: `${name} · 1 images` });
	await page.getByRole('combobox', { name: 'Base model', exact: true }).selectOption(model);
	await page.getByLabel('Adapter name', { exact: true }).fill(`${name}-again`);
	await page.getByLabel('Training steps', { exact: true }).fill('2');
	await page.getByLabel('Resolution', { exact: true }).fill('256');
	await page.getByLabel('Rank', { exact: true }).fill('2');
	await page.getByText('Advanced recipe', { exact: true }).click();
	await page.getByLabel('Alpha', { exact: true }).fill('2');
	await page.getByLabel('Warmup steps', { exact: true }).fill('0');
	const cleared = page.waitForResponse(
		(r) => r.url().endsWith('/diffusion/lora/unload') && r.request().method() === 'POST',
		{ timeout: 300000 }
	);
	const relaunched = page.waitForResponse(
		(r) => r.url().endsWith('/training/jobs') && r.request().method() === 'POST',
		{ timeout: 300000 }
	);
	await page.getByRole('button', { name: 'Start training', exact: true }).click();
	expect((await cleared).status()).toBe(200);
	const secondResponse = await relaunched;
	expect(secondResponse.status()).toBe(202);
	console.info('Second training accepted', (await secondResponse.json()).id);
	await expect(page.getByText(`${name}-again · completed`, { exact: true })).toBeVisible({
		timeout: 600000
	});
	await page.screenshot({
		path: testInfo.outputPath('training-after-evaluation.png'),
		fullPage: true
	});

	expect(errors).toEqual([]);
});

test('saved training monitor recovers while model registry is delayed', async ({ page }) => {
	test.skip(!resumeJob, 'Set TRAINING_RESUME_JOB to an existing job.');
	let release!: () => void;
	const delayed = new Promise<void>((resolve) => {
		release = resolve;
	});
	await page.route('**/v1/diffusion/models', async (route) => {
		await delayed;
		await route.abort().catch(() => {});
	});
	try {
		await page.addInitScript(
			(id) => sessionStorage.setItem('llama:image-training-job', id),
			resumeJob!
		);
		await page.goto('/#/training/images');
		await expect(page.getByRole('combobox', { name: 'Training run', exact: true })).toHaveValue(
			resumeJob!
		);
		await expect(page.getByText('Recorded effective configuration', { exact: true })).toBeVisible();
	} finally {
		release();
	}
});
