import { expect, test } from '@playwright/test';

/**
 * Native LTX-2.5 adapter through the UI.
 *
 * Needs a live server (TEST_SERVER_URL) whose registry holds an LTX-2.5 video
 * model and at least one adapter with lora_base_arch "ltx2.5". Set
 * VIDEO_MODEL_ID and VIDEO_LORA_ID to pick them; the test skips otherwise.
 *
 * What it proves: the picker offers only ltx2.5 adapters, Apply reloads the
 * model with the adapter merged, and the panel reflects what the SERVER says
 * is merged (read back from /v1/videos/models/status), not what was clicked.
 */
const server = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';
const modelId = process.env.VIDEO_MODEL_ID || '';
const loraId = process.env.VIDEO_LORA_ID || '';

test.skip(!modelId || !loraId, 'set VIDEO_MODEL_ID and VIDEO_LORA_ID against a live LTX-2.5 server');

async function status(page: import('@playwright/test').Page) {
	return (await page.request.get(`${server}/v1/videos/models/status`)).json();
}

test('video adapter picker merges an LTX-2.5 LoRA at load time and reports it back', async ({
	page
}, testInfo) => {
	test.setTimeout(20 * 60 * 1000);
	await page.setViewportSize({ width: 1440, height: 1000 });
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));

	// Start from the base model, no adapter, so the panel's "None merged" is real.
	const load = await page.request.post(`${server}/v1/videos/models/load`, {
		data: { model: modelId, wait: true }
	});
	expect([200, 202]).toContain(load.status());
	expect((await status(page)).lora).toBeNull();

	await page.goto(`${server}/#/videos`);
	const panel = page.locator('[data-testid="video-lora-panel"]');
	await expect(panel).toBeVisible({ timeout: 60_000 });
	await expect(panel).toContainText('None merged');
	await testInfo.attach('panel-before', {
		body: await panel.screenshot(),
		contentType: 'image/png'
	});

	// Only ltx2.5 adapters are offered.
	const options = await page.locator('[data-testid="video-lora-select"] option').allTextContents();
	expect(options).toContain(loraId);
	for (const o of options) {
		if (o !== 'None') expect(o.toLowerCase()).toContain('ltx');
	}

	await page.locator('[data-testid="video-lora-select"]').selectOption(loraId);
	await page.locator('[data-testid="video-lora-scale"]').fill('0.7');
	await page.locator('[data-testid="video-lora-scale"]').blur();
	const apply = page.locator('[data-testid="video-lora-apply"]');
	await expect(apply).toBeEnabled();
	await apply.click();

	// The reload is the whole point: the model comes back with the adapter
	// merged, and the panel reads the merged state back from the server.
	await expect(panel).toContainText('Merged now', { timeout: 15 * 60 * 1000 });
	await expect(panel).toContainText('at 0.7');
	const after = await status(page);
	expect(after.state).toBe('ready');
	expect(after.lora).toContain(loraId.replace(/\.gguf$/, ''));
	expect(after.lora_scale).toBeCloseTo(0.7, 5);
	await testInfo.attach('panel-after', {
		body: await panel.screenshot(),
		contentType: 'image/png'
	});

	// Apply is idle again: nothing is dirty once the server agrees with the picker.
	await expect(apply).toBeDisabled();
	expect(errors).toEqual([]);
});
