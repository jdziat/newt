import { expect, test } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';

/**
 * THE REPORTED STALL, AS A TEST.
 *
 * "Two generations then link them together in a video" stalled and had to be
 * reprompted (user report, 2026-09-17, conversation dd097cfc). The cause was
 * decideNextStep narrowing the act turn's tool list to the LAST tool used, so
 * once a picture had rendered the loop was offered generate_image and nothing
 * else and could never reach generate_video. Fixed in b8acca1a6; this is the
 * red half, run against a real server.
 */
const OUT = process.env.AGENT_REVIEW_DIR ?? 'test-results/two-then-video';

test.setTimeout(2_400_000);

test('one turn draws two frames and links them into a clip', async ({ page }) => {
	mkdirSync(OUT, { recursive: true });
	const settings = await (await page.request.get('/v1/settings')).json();
	test.skip(!settings.image_model, 'this host has no image_model configured');
	test.skip(!settings.video_model, 'this host has no video_model configured');

	const bodies: string[] = [];
	page.on('request', (r) => {
		if (r.url().includes('/v1/chat/completions') && r.method() === 'POST') {
			bodies.push(r.postData() ?? '');
		}
	});

	await page.setViewportSize({ width: 1280, height: 1100 });
	await page.goto('/#/');

	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled();
	const modelPrefix = settings.default_model.split('-').slice(0, 2).join('-');
	await expect
		.poll(async () => (await page.locator('body').innerText()).includes(modelPrefix), {
			timeout: 120000
		})
		.toBe(true);

	await composer.fill(
		'Draw two frames for a short shot: first a lone red fox standing on a snowy ridge at ' +
			'sunrise, then the same fox mid-stride further along the ridge. Then link those two ' +
			'frames together into a video.'
	);
	await composer.press('Enter');

	// AT LEAST ONE PICTURE, THEN THE CLIP.
	//
	// The clip is the assertion that matters: reaching generate_video after a
	// render is what the stall made impossible. How many frames the model
	// chooses to draw first is its own judgement, and pinning it to two would
	// make this test fail for a reason the fix was never about. The count is
	// recorded in evidence.json instead.
	const pictures = page.getByTestId('assistant-attachments').locator('img');
	await expect.poll(async () => pictures.count(), { timeout: 1_200_000 }).toBeGreaterThanOrEqual(1);

	const clip = page.getByTestId('assistant-video').locator('video');
	await expect(clip.first()).toBeVisible({ timeout: 1_800_000 });

	const stop = page
		.getByTestId('workspace-content')
		.getByRole('button', { name: 'Stop', exact: true });
	await expect(stop).toBeHidden({ timeout: 600_000 });

	await page.screenshot({ path: `${OUT}/two-then-video.png`, fullPage: true });
	const askedForVideo = bodies.filter((b) => b.includes('generate_video')).length;
	writeFileSync(
		`${OUT}/evidence.json`,
		JSON.stringify(
			{ pictures: await pictures.count(), chatRequests: bodies.length, askedForVideo },
			null,
			2
		)
	);
	// The whole point: a turn that had already rendered could still be offered
	// the video tool.
	expect(askedForVideo).toBeGreaterThan(0);
});
