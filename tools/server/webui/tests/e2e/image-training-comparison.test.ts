import { test, expect } from '@playwright/test';
import { readFile, writeFile } from 'node:fs/promises';

// Explicit opt-in: this test renders TWO images. It never starts training or retries renders.
const enabled = process.env.TRAINING_COMPARISON_GPU_E2E === '1';
const cancelDuringLoad = process.env.TRAINING_COMPARISON_CANCEL_LOAD_E2E === '1';
const jobId = process.env.TRAINING_COMPARISON_JOB || 'job_ve7uo00KvEAoTXnLHoBQDTD6hBVH5syZ';
const checkpointName =
	process.env.TRAINING_COMPARISON_CHECKPOINT || 'krea2-fixed-mean-v2-arma-epoch-16.gguf';
const prompt =
	process.env.TRAINING_COMPARISON_PROMPT ||
	'cel_style, full body standing plate of subject character, standing at ease, front view, flat grey backdrop';

test('corrected checkpoint comparison renders matched arms and restores exact pixels and provenance', async ({
	page
}, testInfo) => {
	test.skip(!enabled, 'Set TRAINING_COMPARISON_GPU_E2E=1 only on the approved idle GPU runtime.');
	test.setTimeout(1200000);
	const errors: string[] = [];
	const requests: Record<string, any>[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	page.on('request', (request) => {
		if (
			request.method() === 'POST' &&
			new URL(request.url()).pathname.endsWith('/v1/images/generations')
		)
			requests.push(request.postDataJSON());
	});
	const response = await page.request.get(
		`/v1/diffusion/training/jobs/${encodeURIComponent(jobId)}`
	);
	expect(response.ok()).toBe(true);
	const job = await response.json();
	expect(job.status).toBe('completed');
	expect(job.config.effective.latent_encoding).toBe('qwen-vae-mean-v2');
	const checkpoint = job.checkpoints.find((path: string) => path.endsWith(`/${checkpointName}`));
	expect(checkpoint).toBeTruthy();
	await page.addInitScript(
		(id) => sessionStorage.setItem('llama:image-training-job', id),
		jobId
	);
	await page.setViewportSize({ width: 1440, height: 1200 });
	await page.goto('/#/training/images');
	await expect(page.getByRole('combobox', { name: 'Training run', exact: true })).toHaveValue(
		jobId
	);
	await page.getByRole('combobox', { name: 'Saved adapter', exact: true }).selectOption(checkpoint);
	await page.getByLabel('Evaluation prompt', { exact: true }).fill(prompt);
	await page.getByLabel('Evaluation seed', { exact: true }).fill('42');
	await page.getByLabel('Adapter strength', { exact: true }).fill('0.6');
	await page.getByLabel('Comparison size', { exact: true }).fill('384x640');
	await page.getByLabel('Comparison steps', { exact: true }).fill('28');
	await page.getByLabel('Comparison guidance', { exact: true }).fill('5.5');
	const comparison = page.getByRole('region', { name: 'Checkpoint comparison' });
	await comparison.scrollIntoViewIfNeeded();
	expect(requests).toHaveLength(0);
	if (cancelDuringLoad) {
		// Require an unloaded runtime; do not unload another user's resident model.
		const snapshots: Record<string, unknown>[] = [];
		const status = async () => {
			const response = await page.request.get('/v1/images/status', { timeout: 5000 });
			expect(response.ok()).toBe(true);
			const value = await response.json();
			snapshots.push({ at: new Date().toISOString(), ...value });
			return value;
		};
		const initial = await status();
		expect(
			initial.model_loaded,
			'Cancellation stage requires a freshly started unloaded runtime'
		).toBe(false);
		expect(initial.is_generating).toBe(false);
		await page.getByRole('button', { name: 'Compare base and checkpoint', exact: true }).click();
		await expect
			.poll(async () => (await status()).is_preparing, { timeout: 30000, intervals: [100, 200] })
			.toBe(true);
		expect(requests).toHaveLength(1);
		expect(snapshots.at(-1)?.is_generating).toBe(true);
		await page.screenshot({ path: testInfo.outputPath('comparison-cancel-loading.png') });
		const cancelled = page.waitForResponse(
			(response) =>
				new URL(response.url()).pathname.endsWith('/v1/images/cancel') &&
				response.request().method() === 'POST'
		);
		await page.getByRole('button', { name: 'Stop comparison', exact: true }).click();
		expect((await cancelled).ok()).toBe(true);
		await expect(comparison.getByText(/Status: interrupted/)).toBeVisible();
		await expect
			.poll(async () => (await status()).is_generating, { timeout: 300000, intervals: [250, 1000] })
			.toBe(false);
		expect(snapshots.every((snapshot) => snapshot.current_step === 0)).toBe(true);
		expect(requests).toHaveLength(1);
		await expect(comparison.getByRole('img')).toHaveCount(0);
		const downloadPending = page.waitForEvent('download');
		await page.getByRole('button', { name: 'Download comparison', exact: true }).click();
		const cancellationRecord = testInfo.outputPath('comparison-cancel-record.json');
		await (await downloadPending).saveAs(cancellationRecord);
		const stopped = JSON.parse(await readFile(cancellationRecord, 'utf8'));
		expect(stopped.status).toBe('interrupted');
		expect(stopped.base.response).toBeUndefined();
		expect(stopped.adapter.response).toBeUndefined();
		await writeFile(
			testInfo.outputPath('comparison-cancel-status.json'),
			JSON.stringify({ snapshots, request: requests[0] }, null, 2)
		);
		await comparison.screenshot({ path: testInfo.outputPath('comparison-cancel-idle.png') });
		// Same browser, explicit new run: verify Stop cannot poison the next request.
		requests.length = 0;
	}
	await page.getByRole('button', { name: 'Compare base and checkpoint', exact: true }).click();
	await expect(comparison.getByRole('status')).toContainText(/step \d+\/28/, { timeout: 300000 });
	await page.screenshot({ path: testInfo.outputPath('comparison-progress.png') });
	await expect(comparison.getByText(/Status: completed/)).toBeVisible({ timeout: 900000 });
	expect(requests).toHaveLength(2);
	expect(requests[0].model).toBe(job.base_model.split('/').pop());
	expect(requests[0].lora).toBeNull();
	expect(requests[1].lora).toEqual({ name: checkpointName, scale: 0.6 });
	expect({ ...requests[1], lora: null }).toEqual(requests[0]);
	const base = page.getByRole('img', { name: 'Base model comparison result 1', exact: true });
	const adapter = page.getByRole('img', {
		name: 'Selected checkpoint comparison result 1',
		exact: true
	});
	for (const image of [base, adapter]) {
		await expect(image).toBeVisible();
		expect(
			await image.evaluate(
				(img: HTMLImageElement) =>
					img.complete && img.naturalWidth === 384 && img.naturalHeight === 640
			)
		).toBe(true);
	}
	const pixels = [await base.getAttribute('src'), await adapter.getAttribute('src')];
	await base.screenshot({ path: testInfo.outputPath('comparison-base.png') });
	await adapter.screenshot({ path: testInfo.outputPath('comparison-checkpoint.png') });
	await comparison.screenshot({ path: testInfo.outputPath('comparison-completed.png') });
	const downloadPending = page.waitForEvent('download');
	await page.getByRole('button', { name: 'Download comparison', exact: true }).click();
	const download = await downloadPending;
	const downloaded = testInfo.outputPath('comparison-record.json');
	await download.saveAs(downloaded);
	const record = JSON.parse(await readFile(downloaded, 'utf8'));
	expect(record.jobId).toBe(jobId);
	expect(record.checkpointPath).toBe(checkpoint);
	expect(record.trainingConfig).toEqual(job.config);
	expect(record.base.request).toEqual(requests[0]);
	expect(record.adapter.request).toEqual(requests[1]);
	expect(`data:image/png;base64,${record.base.response.data[0].b64_json}`).toBe(pixels[0]);
	expect(`data:image/png;base64,${record.adapter.response.data[0].b64_json}`).toBe(pixels[1]);
	await page.reload();
	await expect(comparison.getByText(/Status: completed/)).toBeVisible();
	await expect(base).toHaveAttribute('src', pixels[0]!);
	await expect(adapter).toHaveAttribute('src', pixels[1]!);
	expect(requests).toHaveLength(2);
	await comparison.screenshot({ path: testInfo.outputPath('comparison-reloaded.png') });
	expect(errors).toEqual([]);
});
