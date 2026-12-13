import { expect, test } from '@playwright/test';

/**
 * STOP MUST STOP THE RENDER, NOT JUST THE STREAM.
 *
 * Aborting the SSE stream left the server rendering: the user pressed Stop,
 * the UI went quiet, and a 60 second clip kept cooking on the GPU with no way
 * to reach it. This drives the real thing: ask for a video in chat, wait until
 * the server says it is generating, press Stop, and require the server to go
 * idle. The assertion is on /v1/videos/status, not on anything the UI draws,
 * because the UI going quiet is exactly the bug.
 */
test.use({ actionTimeout: 30000 });
test.setTimeout(1_800_000);

test('Stop cancels the render the chat started', async ({ page }) => {
	const settings = await (await page.request.get('/v1/settings')).json();
	test.skip(!settings.video_model, 'this host has no video_model configured');

	const status = async () => (await page.request.get('/v1/videos/status')).json();
	expect((await status()).is_generating, 'another render is already running').toBe(false);

	await page.goto('/#/');
	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled();
	await expect
		.poll(async () => (await page.locator('body').innerText()).includes(settings.default_model), {
			timeout: 120000
		})
		.toBe(true);

	await composer.fill('Make me a 5 second video of snow falling over a quiet street at night.');
	await composer.press('Enter');

	// Wait for the server to actually be rendering. Model load comes first and
	// can take minutes, so this is generous.
	await expect
		.poll(async () => (await status()).is_generating, { timeout: 900000, intervals: [2000] })
		.toBe(true);

	// How many clips existed before. A render that was really cancelled does
	// not add one, and this is what keeps the test from passing on a render
	// that simply finished on its own while we were pressing Stop.
	const completedCount = async () => {
		const body = await (await page.request.get('/v1/videos/history?limit=50')).json();
		const rows = Array.isArray(body) ? body : (body.data ?? body.generations ?? []);
		return rows.filter((r: { status?: string }) => r.status === 'completed').length;
	};
	const before = await completedCount();

	const stop = page
		.getByTestId('workspace-content')
		.getByRole('button', { name: 'Stop', exact: true });
	await expect(stop).toBeVisible({ timeout: 30000 });
	await stop.click();

	// THE POINT. The server must stop, not just the browser.
	await expect
		.poll(async () => (await status()).is_generating, { timeout: 180000, intervals: [2000] })
		.toBe(false);

	// And it must have stopped BECAUSE of the cancel. Going idle is also what
	// finishing looks like, so require that no new completed clip appeared.
	expect(await completedCount(), 'a cancelled render must not produce a clip').toBe(before);
});
