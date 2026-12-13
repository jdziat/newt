import { expect, test } from '@playwright/test';
import { writeFileSync } from 'node:fs';

/**
 * "MAKE ME A MINUTE-LONG VIDEO" IN THE REAL CHAT, AGAINST A REAL HOST.
 *
 *   TEST_SERVER_URL=http://127.0.0.1:8080 \
 *     npx playwright test tests/e2e/chat-video-tool.test.ts \
 *     --config=playwright-e2e.config.ts --reporter=list
 *
 * Needs a router with a chat model and a `video_model` (POST /v1/settings, or
 * the chat sidebar's "Video in chat" picker). With none configured the tool is
 * not offered and this is skipped rather than failed: that is the documented
 * behaviour.
 *
 * SIXTY SECONDS IS THE POINT. 60 s at 24 fps is 1441 frames, which is 1 + 8*180
 * and inside the 2881-frame per-request ceiling, so it is ONE render rather
 * than a chain -- and it is the case a tool that multiplied seconds by fps
 * would get wrong (1440 is not of the form 1 + 8k and the server refuses it).
 * The render is long; the timeout is sized for it, and the clip is written out
 * so a human can watch what the chat produced.
 */
const WANT_SECONDS = 60;

test.use({ actionTimeout: 30000 });
test.setTimeout(3_600_000);

test('the chat model renders a minute-long clip and it plays in the transcript', async ({ page }, info) => {
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));

	// OBSERVED, NOT INTERCEPTED. page.route() + route.continue() proxies the
	// response through the driver, and on this page it stalled the turn before
	// the request ever reached the server: a 55-minute run produced no
	// POST /v1/chat/completions at all, while the same page driven without
	// routes answered in a second. A request listener sees the same bodies and
	// touches nothing.
	const chatBodies: Record<string, unknown>[] = [];
	const videoRequests: Record<string, unknown>[] = [];
	page.on('request', (req) => {
		if (req.method() !== 'POST') return;
		let body: Record<string, unknown>;
		try {
			body = JSON.parse(req.postData() || '{}');
		} catch {
			return; // a body we cannot parse is not a reason to break the page
		}
		if (req.url().includes('/v1/chat/completions')) chatBodies.push(body);
		if (req.url().includes('/v1/videos/generations')) videoRequests.push(body);
	});

	const settings = await (await page.request.get('/v1/settings')).json();
	test.skip(!settings.video_model, 'this host has no video_model configured');
	console.log('video_model:', settings.video_model, 'default_model:', settings.default_model);

	await page.setViewportSize({ width: 1280, height: 1100 });
	await page.goto('/#/');

	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled();

	// WAIT FOR THE APP, NOT ONLY THE TEXTBOX. The composer enables before the
	// router's model list and /v1/settings have arrived, and a turn sent in that
	// window is dropped on the floor: measured twice, a run that typed
	// immediately produced no POST /v1/chat/completions at all for seven
	// minutes, while the same page driven after a pause answered in a second.
	// The model name appearing is the app saying it knows what to send to.
	await expect
		.poll(async () => (await page.locator('body').innerText()).includes(settings.default_model), {
			timeout: 120000
		})
		.toBe(true);

	await composer.fill(
		`Make me a ${WANT_SECONDS} second video: a slow cinematic drone shot flying low over a ` +
			'frozen lake at sunrise, bare pine forest on the far shore, mist drifting across the ice, ' +
			'the sun breaking the horizon.'
	);
	await composer.press('Enter');

	// The clip plays inside the ASSISTANT's message. Deliberately not in the
	// attachment thumbnail list: a video has no still to show there.
	const clip = page.getByTestId('assistant-video').locator('video').first();
	await expect(clip).toBeVisible({ timeout: 3_300_000 });

	// A REAL CLIP, WITHOUT ASKING THIS BROWSER TO DECODE IT.
	//
	// Playwright's bundled Chromium is built WITHOUT proprietary codecs, and our
	// mp4 is H.264 + AAC. Measured: loading the exact file this server produced
	// from a data: URL in that browser gives
	// `DEMUXER_ERROR_NO_SUPPORTED_STREAMS: FFmpegDemuxer: no supported streams`
	// with readyState 0, while `ffprobe` reports h264 Main / yuv420p + AAC LC.
	// So a readyState assertion here tests the test runner, not the product.
	//
	// What IS asserted is everything the page controls: the element carries an
	// mp4 data URL, and that URL holds a real mp4 (the ftyp box, which is the
	// first thing in the file) of a plausible size for the duration asked for.
	const meta = await clip.evaluate((el) => {
		const v = el as HTMLVideoElement;
		return {
			src: v.currentSrc.slice(0, 32),
			bytes: v.currentSrc.length,
			error: v.error ? v.error.code : null
		};
	});
	console.log('clip:', meta);
	expect(meta.src).toContain('data:video/mp4');
	const head = await clip.evaluate((el) => {
		const s = (el as HTMLVideoElement).currentSrc.split(',')[1] ?? '';
		return atob(s.slice(0, 32)).slice(0, 12);
	});
	expect(head, 'the data URL holds a real mp4').toContain('ftyp');
	expect(meta.bytes, 'a minute of video is not a few kilobytes').toBeGreaterThan(200000);

	// THE FRAME COUNT THE TOOL COMPUTED. 1 + 8k or the server refuses it, and
	// 60 s * 24 fps = 1440 is NOT of that form.
	console.log('video requests:', JSON.stringify(videoRequests.map((r) => ({ frames: r.frames, fps: r.fps }))));
	expect(videoRequests.length, 'the tool must have rendered').toBeGreaterThanOrEqual(1);
	const frames = videoRequests[0].frames as number;
	expect((frames - 1) % 8, `frames=${frames} is not 1+8k`).toBe(0);
	expect(frames).toBeGreaterThan(WANT_SECONDS * 24 * 0.75);

	// The follow-up turn's spelling, on the deployed build.
	const followUp = chatBodies[chatBodies.length - 1] as { tools?: unknown[]; tool_choice?: string };
	expect(followUp.tool_choice, "the follow-up turn bounds this at one render").toBe('none');

	// The acknowledgement must be PROSE, not the model's own tool-call markup.
	// That leak is what tool_choice 'none' used to produce on gemma-4.
	const turn = await page.getByTestId('assistant-video').locator('..').innerText();
	expect(turn, 'the tool call must not reach the transcript as text').not.toContain('<|tool_call>');
	expect(turn).not.toContain('<tool_call|>');

	await page.screenshot({
		path: info.outputPath('chat-video-tool.png'),
		fullPage: true,
		animations: 'disabled'
	});

	// Write the clip out so a human can watch what the chat produced.
	const b64 = await clip.evaluate((el) => (el as HTMLVideoElement).currentSrc.split(',')[1] ?? '');
	if (b64) {
		const out = info.outputPath('chat-minute.mp4');
		writeFileSync(out, Buffer.from(b64, 'base64'));
		console.log('clip written to', out);
	}

	expect(errors, 'no page errors').toEqual([]);
});
