import { expect, test } from '@playwright/test';
import { writeFileSync } from 'node:fs';

/**
 * THE WHOLE LOOP, IN ONE CONVERSATION: draw a picture, then animate THAT
 * picture for a minute.
 *
 *   TEST_SERVER_URL=http://127.0.0.1:8080 \
 *     npx playwright test tests/e2e/chat-image-to-video.test.ts \
 *     --config=playwright-e2e.config.ts --reporter=list
 *
 * The two tools have been verified apart: generate_image renders into the
 * transcript, generate_video renders a minute-long clip. What this pins is the
 * JOIN, which is the only part that can look right while being wrong: the clip
 * must be conditioned on the PNG the first turn produced, not on a fresh scene
 * that merely resembles it. That is asserted off the intercepted request body
 * (`image` present and equal to the rendered PNG), because no amount of looking
 * at the clip proves which image seeded it.
 */
const WANT_SECONDS = 60;

test.use({ actionTimeout: 30000 });
test.setTimeout(3_600_000);

test('the chat draws a picture and animates that picture for a minute', async ({ page }, info) => {
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));

	const imageRequests: Record<string, unknown>[] = [];
	const videoRequests: Record<string, unknown>[] = [];
	page.on('request', (req) => {
		if (req.method() !== 'POST') return;
		let body: Record<string, unknown>;
		try {
			body = JSON.parse(req.postData() || '{}');
		} catch {
			return;
		}
		if (req.url().includes('/v1/images/generations')) imageRequests.push(body);
		if (req.url().includes('/v1/videos/generations')) videoRequests.push(body);
	});

	const settings = await (await page.request.get('/v1/settings')).json();
	test.skip(!settings.image_model, 'this host has no image_model configured');
	test.skip(!settings.video_model, 'this host has no video_model configured');
	console.log('image_model:', settings.image_model, 'video_model:', settings.video_model);

	await page.setViewportSize({ width: 1280, height: 1100 });
	await page.goto('/#/');

	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled();
	// The app has to know its model before a turn will send; see the note in
	// chat-video-tool.test.ts.
	await expect
		.poll(async () => (await page.locator('body').innerText()).includes(settings.default_model), {
			timeout: 120000
		})
		.toBe(true);

	// ── turn 1: the picture ────────────────────────────────────────────────
	await composer.fill(
		'Draw me a picture of a lone red fox standing on a snowy ridge at sunrise, cinematic, side view.'
	);
	await composer.press('Enter');

	const picture = page.getByTestId('assistant-attachments').locator('img').first();
	await expect(picture).toBeVisible({ timeout: 900000 });
	const pictureMeta = await picture.evaluate((el) => ({
		w: (el as HTMLImageElement).naturalWidth,
		h: (el as HTMLImageElement).naturalHeight,
		b64: (el as HTMLImageElement).src.split(',')[1] ?? ''
	}));
	console.log('picture:', pictureMeta.w, 'x', pictureMeta.h);
	expect(pictureMeta.w, 'the first turn produced a real image').toBeGreaterThan(64);

	// ── turn 2: animate THAT picture ───────────────────────────────────────
	// The picture appears the moment the tool result lands, while the model is
	// still streaming its closing sentence. The composer stays ENABLED through
	// that stream (its disabled prop ignores isLoading), so waiting on the
	// textarea proves nothing: Enter pressed now is silently dropped by
	// sendMessage()'s isLoading guard and the turn never goes out. Wait for the
	// Stop button to leave instead, which is the actual send gate.
	// Scoped and exact: the sidebar's per-conversation "Stop generation" controls
	// also answer to the name Stop.
	const stop = page
		.getByTestId('workspace-content')
		.getByRole('button', { name: 'Stop', exact: true });
	await expect(stop).toBeHidden({ timeout: 300000 });
	await expect(composer).toBeEnabled({ timeout: 300000 });

	const secondTurn =
		`Now animate that picture into a ${WANT_SECONDS} second video: the fox turns its head and ` +
		'walks slowly along the ridge as the sun rises, handheld tracking shot, wind over snow.';
	const userMessages = page.getByRole('group', { name: /^User message/ });
	await expect(userMessages).toHaveCount(1);
	await composer.fill(secondTurn);
	await composer.press('Enter');
	// A dropped send must fail here in seconds, not after an hour of waiting on
	// a clip that was never requested.
	await expect(userMessages, 'the second turn must actually be sent').toHaveCount(2, {
		timeout: 30000
	});

	const clip = page.getByTestId('assistant-video').locator('video').first();
	await expect(clip).toBeVisible({ timeout: 3_000_000 });

	// THE JOIN. The render must have been conditioned on the PNG above.
	expect(videoRequests.length, 'the video tool must have rendered').toBeGreaterThanOrEqual(1);
	const vid = videoRequests[videoRequests.length - 1];
	console.log('video request:', JSON.stringify({ frames: vid.frames, fps: vid.fps, hasImage: !!vid.image }));
	expect(vid.image, 'the clip must be seeded by the rendered picture').toBeTruthy();
	expect(vid.image, 'and by THAT picture, not another').toBe(pictureMeta.b64);

	// A minute, in frames LTX-2.5 accepts (1 + 8k).
	const frames = vid.frames as number;
	expect((frames - 1) % 8, `frames=${frames} is not 1+8k`).toBe(0);
	expect(frames).toBeGreaterThan(WANT_SECONDS * 24 * 0.75);

	const meta = await clip.evaluate((el) => ({
		src: (el as HTMLVideoElement).currentSrc.slice(0, 32),
		bytes: (el as HTMLVideoElement).currentSrc.length
	}));
	console.log('clip:', meta);
	expect(meta.src).toContain('data:video/mp4');
	const head = await clip.evaluate((el) => {
		const s = (el as HTMLVideoElement).currentSrc.split(',')[1] ?? '';
		return atob(s.slice(0, 32)).slice(0, 12);
	});
	expect(head, 'the data URL holds a real mp4').toContain('ftyp');

	await page.screenshot({
		path: info.outputPath('chat-image-to-video.png'),
		fullPage: true,
		animations: 'disabled'
	});
	const b64 = await clip.evaluate((el) => (el as HTMLVideoElement).currentSrc.split(',')[1] ?? '');
	if (b64) {
		writeFileSync(info.outputPath('chat-minute-from-image.mp4'), Buffer.from(b64, 'base64'));
	}
	if (pictureMeta.b64) {
		writeFileSync(info.outputPath('chat-seed.png'), Buffer.from(pictureMeta.b64, 'base64'));
	}

	expect(imageRequests.length, 'the picture came from the image tool').toBeGreaterThanOrEqual(1);
	expect(errors, 'no page errors').toEqual([]);
});
