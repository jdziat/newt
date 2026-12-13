import { expect, test } from '@playwright/test';
import { writeFile } from 'node:fs/promises';
const server = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';
const draftKey = 'llama-video-draft-v1';
const image = Buffer.from(
	'iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAALUlEQVR4nGN8GGrEQEvARFPTRy0YtWDUglELRi0YtWDUglELRi0YtWDUAioCAJwNAaj/OQF8AAAAAElFTkSuQmCC',
	'base64'
);

test('video draft survives upload, navigation, reload, missing assets and New video', async ({
	page
}, testInfo) => {
	await page.setViewportSize({ width: 1440, height: 1000 });
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	await page.goto(`${server}/#/videos`);
	await expect(page.getByRole('button', { name: 'New video', exact: true })).toBeEnabled();
	await page.locator('#vid-prompt').fill('A small robot walks toward the camera');
	await page.locator('#vid-steps').fill('2');
	await page.locator('#vid-steps').blur();
	await page
		.getByLabel('Choose an image to animate', { exact: true })
		.setInputFiles({ name: 'robot-reference.png', mimeType: 'image/png', buffer: image });
	await expect(page.locator('[data-testid="source-image-preview"]')).toBeVisible();
	await expect(page.getByText('Draft saved on this device', { exact: true })).toBeVisible();
	const original = await page.locator('[data-testid="source-image-preview"]').getAttribute('src');
	expect(await page.evaluate((key) => localStorage.getItem(key), draftKey)).not.toContain(
		image.toString('base64')
	);
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Model Browser', exact: true })
		.click();
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Videos', exact: true })
		.click();
	await expect(page.locator('#vid-prompt')).toHaveValue('A small robot walks toward the camera');
	await expect(page.locator('[data-testid="source-image-preview"]')).toHaveAttribute(
		'src',
		original!
	);
	await page.reload();
	await expect(page.locator('[data-testid="source-image-preview"]')).toHaveAttribute(
		'src',
		original!
	);
	await expect(page.locator('#vid-steps')).toHaveValue('2');
	await page.screenshot({
		path: testInfo.outputPath('video-draft-restored-desktop.png'),
		fullPage: true
	});
	// Simulate browser eviction of assets while the small manifest survives.
	await page.evaluate(async () => {
		await new Promise<void>((resolve, reject) => {
			const request = indexedDB.open('LlamaVideoDrafts');
			request.onerror = () => reject(request.error);
			request.onsuccess = () => {
				const db = request.result;
				const tx = db.transaction('assets', 'readwrite');
				tx.objectStore('assets').clear();
				tx.oncomplete = () => {
					db.close();
					resolve();
				};
				tx.onerror = () => {
					db.close();
					reject(tx.error);
				};
			};
		});
	});
	await page.reload();
	await expect(
		page.getByText(/Draft images are missing: Start: robot-reference.png/)
	).toBeVisible();
	await expect(page.getByRole('button', { name: 'Generate', exact: true })).toBeDisabled();
	await page.setViewportSize({ width: 390, height: 844 });
	await page.getByText(/Draft images are missing:/).scrollIntoViewIfNeeded();
	await page.screenshot({
		path: testInfo.outputPath('video-draft-missing-mobile.png'),
		fullPage: true
	});
	await page
		.getByRole('button', { name: 'Remove missing image dependencies', exact: true })
		.click();
	await expect(page.getByText(/Draft images are missing:/)).toHaveCount(0);
	await page.getByRole('button', { name: 'New video', exact: true }).click();
	await expect(page.locator('#vid-prompt')).toHaveValue('');
	await expect(page.getByText('Draft saved on this device', { exact: true })).toBeVisible();
	await page.reload();
	await expect(page.locator('#vid-prompt')).toHaveValue('');
	await expect(page.locator('#vid-steps')).toHaveValue('25');
	await expect(page.locator('[data-testid="source-image-preview"]')).toHaveCount(0);
	expect(errors).toEqual([]);
});

test('restored video draft requires acknowledgement of a different resident model', async ({
	page
}) => {
	const response = await page.request.get(`${server}/v1/videos/status`);
	expect(response.ok()).toBe(true);
	const status = await response.json();
	test.skip(!status.model_loaded, 'Requires a video model already resident; never loads one');
	await page.goto(`${server}/#/videos`);
	await expect(page.getByText('Draft saved on this device', { exact: true })).toBeVisible();
	await page.evaluate((key) => {
		const draft = JSON.parse(localStorage.getItem(key)!);
		draft.modelId = 'original-draft-model.gguf';
		draft.modelName = 'Original draft model';
		localStorage.setItem(key, JSON.stringify(draft));
	}, draftKey);
	await page.reload();
	await expect(page.getByText(/This draft was prepared for Original draft model/)).toBeVisible();
	await page.getByRole('button', { name: 'Use loaded model for this draft', exact: true }).click();
	await expect(page.getByText(/This draft was prepared for Original draft model/)).toHaveCount(0);
});

test('resident video model generates a playable two-step clip through the UI', async ({
	page
}, testInfo) => {
	test.skip(
		process.env.TEST_RUN_VIDEO_GENERATION !== '1',
		'Opt in only when the isolated GPU server is available'
	);
	test.setTimeout(600_000);
	expect(
		await page.evaluate(() => document.createElement('video').canPlayType('video/mp4; codecs="avc1.64001e"')),
		'Live video verification needs H.264 support; set TEST_BROWSER_EXECUTABLE to Chrome'
	).not.toBe('');
	if (process.env.TEST_LOAD_VIDEO_MODEL) {
		await page.goto(`${server}/#/videos`);
		await page.getByRole('button', { name: 'Select video model...', exact: true }).click();
		await page
			.getByRole('button')
			.filter({ hasText: process.env.TEST_LOAD_VIDEO_MODEL.replace(/\.gguf$/, '') })
			.click();
		await expect(page.getByTestId('model-load-state').filter({ hasText: 'Resident' })).toBeVisible({
			timeout: 180_000
		});
		await page.screenshot({
			path: testInfo.outputPath('video-model-resident.png'),
			fullPage: true
		});
	}
	const response = await page.request.get(`${server}/v1/videos/status`);
	expect(response.ok()).toBe(true);
	const status = await response.json();
	expect(status.model_loaded).toBe(true);
	const valid: number[] = status.frames?.valid ?? [];
	const frames = valid.find((n) => n >= 5);
	expect(frames, 'Model must admit a multi-frame clip').toBeDefined();
	if (!process.env.TEST_LOAD_VIDEO_MODEL) await page.goto(`${server}/#/videos`);
	await expect(page.getByRole('button', { name: 'New video', exact: true })).toBeEnabled();
	await page.getByRole('button', { name: 'New video', exact: true }).click();
	await page
		.locator('#vid-prompt')
		.fill('A red ball rolls slowly across a wooden table, fixed camera');
	await page.locator('#vid-steps').fill('2');
	await page.locator('#vid-steps').blur();
	await page.locator('#vid-frames').fill(String(frames));
	await page.locator('#vid-frames').blur();
	await page.locator('#vid-cfg').fill('5');
	await page.locator('#vid-cfg').blur();
	const completed = page.waitForResponse(
		(r) => r.url().endsWith('/v1/videos/generations') && r.request().method() === 'POST',
		{ timeout: 540_000 }
	);
	await page.getByRole('button', { name: 'Generate', exact: true }).click();
	await expect(page.getByTestId('video-progress')).toBeVisible();
	await expect(page.getByTestId('activity-cancel')).toBeVisible();
	await expect(page.getByTestId('video-step-counter')).toHaveText(/Step [12] \/ 2/, {
		timeout: 120_000
	});
	const progressStatus = await (await page.request.get(`${server}/v1/videos/status`)).json();
	expect(progressStatus.frame_progress_available).toBe(false);
	expect(progressStatus.total_frames).toBe(frames);
	expect(progressStatus.current_frame).toBe(0);
	await writeFile(
		testInfo.outputPath('video-progress-status.json'),
		JSON.stringify(progressStatus, null, 2)
	);
	await page.getByTestId('video-progress').scrollIntoViewIfNeeded();
	await page.screenshot({
		path: testInfo.outputPath('video-generation-progress.png'),
		fullPage: true
	});
	const result = await completed;
	expect(result.ok()).toBe(true);
	const responseData = await result.json();
	await writeFile(testInfo.outputPath('video-response.json'), JSON.stringify(responseData));
	expect(
		responseData.data[0].b64_json,
		'Requires an encoded playable video, not fallback PNG frames'
	).toBeTruthy();
	await writeFile(
		testInfo.outputPath('video-generated.mp4'),
		Buffer.from(responseData.data[0].b64_json, 'base64')
	);
	await writeFile(
		testInfo.outputPath('video-request.json'),
		JSON.stringify(result.request().postDataJSON(), null, 2)
	);
	await testInfo.attach('video-request.json', {
		body: JSON.stringify(result.request().postDataJSON(), null, 2),
		contentType: 'application/json'
	});
	await testInfo.attach('video-response.json', {
		body: await result.body(),
		contentType: 'application/json'
	});
	const player = page.locator('video').first();
	await expect(player).toBeVisible();
	await expect
		.poll(() => player.evaluate((node) => (node as HTMLVideoElement).readyState))
		.toBeGreaterThanOrEqual(2);
	await player.evaluate(async (node) => {
		const video = node as HTMLVideoElement;
		video.muted = true;
		await video.play();
	});
	await page.screenshot({ path: testInfo.outputPath('video-generated.png'), fullPage: true });
});
