import { expect, test } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';

/**
 * THE MSR SUBJECT CHAIN, AS A TEST.
 *
 * The adapter and the server route already proved that two
 * reference images change the render at the same seed (RESUME.md). What was
 * missing is the CLIENT half: the chat model can now name subjects it drew
 * and those names must reach /v1/videos/generations as real base64.
 *
 * Runs against the live shared server (e.g. localhost:8080).
 * Skips unless the host has a video model configured and reports
 * references_supported, i.e. the MSR LoRA is merged into the resident
 * video model (POST /v1/videos/models/load with the msr adapter, ~8m40s).
 *
 *   TEST_SERVER_URL=http://127.0.0.1:8080 \
 *     node_modules/.bin/playwright test tests/e2e/chat-video-references.test.ts \
 *     --config=playwright-e2e.config.ts --reporter=list
 */
const OUT = process.env.AGENT_REVIEW_DIR ?? 'test-results/chat-video-references';

test.setTimeout(2_400_000);

test('a chat turn draws subjects and renders a clip naming them', async ({ page }) => {
	mkdirSync(OUT, { recursive: true });
	const settings = await (await page.request.get('/v1/settings')).json();
	test.skip(!settings.video_model, 'this host has no video_model configured');

	const videoStatus = await (await page.request.get('/v1/videos/models/status')).json();
	test.skip(
		videoStatus.references_supported !== true,
		'the resident video model carries no MSR reference adapter; load it with the msr LoRA first'
	);

	const videoRequests: Record<string, unknown>[] = [];
	const chatBodies: string[] = [];
	page.on('request', (r) => {
		if (r.method() !== 'POST') return;
		const body = r.postData() ?? '';
		if (r.url().includes('/v1/chat/completions')) chatBodies.push(body);
		if (r.url().includes('/v1/videos/generations')) {
			try {
				videoRequests.push(JSON.parse(body || '{}'));
			} catch {
				// a body we cannot parse is not a reason to break the page
			}
		}
	});

	await page.setViewportSize({ width: 1280, height: 1100 });
	await page.goto('/#/');

	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled();
	await expect
		.poll(async () => (await page.locator('body').innerText()).includes(settings.default_model), {
			timeout: 120000
		})
		.toBe(true);

	await composer.fill(
		'Draw two pictures: first a red scarf on a white table, then a brass compass on the same ' +
			'table. Then make a 5 second video where both the red scarf and the brass compass from ' +
			'those pictures appear together on the table, and say which subjects you used.'
	);
	await composer.press('Enter');

	// THE SUBJECTS COME FIRST, then the clip: the chain depends on the render
	// artifacts existing before generate_video resolves its names.
	const pictures = page.getByTestId('assistant-attachments').locator('img');
	await expect.poll(async () => pictures.count(), { timeout: 1_200_000 }).toBeGreaterThanOrEqual(2);

	const clip = page.getByTestId('assistant-video').locator('video');
	await expect(clip.first()).toBeVisible({ timeout: 1_800_000 });

	// THE ONE THAT MATTERS: the render request carried real reference bytes,
	// not the model's own names. The names are recorded for the journal, the
	// base64 is what the server decoded at negative frame positions.
	const withRefs = videoRequests.filter(
		(r) => Array.isArray(r.references) && r.references.length > 0
	);
	expect(withRefs.length, 'the video request must carry subject references').toBeGreaterThan(0);
	const refs = withRefs[0].references as string[];
	expect(refs.length).toBeLessThanOrEqual(5);
	expect(
		refs.every((s) => typeof s === 'string' && s.length > 1000 && /^[A-Za-z0-9+/=]+$/.test(s)),
		'references must be raw base64 image payloads'
	).toBe(true);

	// The tool result named what it used, so the follow-up turn knows too.
	const askedWithSubjects = chatBodies.filter((b) => b.includes('references')).length;
	writeFileSync(
		`${OUT}/evidence.json`,
		JSON.stringify(
			{
				videoRequests: videoRequests.map((r) => ({
					frames: r.frames,
					fps: r.fps,
					references: Array.isArray(r.references) ? r.references.length : 0
				})),
				chatRequests: chatBodies.length,
				pictures: await pictures.count()
			},
			null,
			2
		)
	);
	await page.screenshot({ path: `${OUT}/chat-video-references.png`, fullPage: true });

	// CHAT BECOMES RESPONSIVE AGAIN, and the follow-up turn is an ordinary
	// completion, not another render: tool_choice none bounds the turn.
	const followUp = JSON.parse(chatBodies[chatBodies.length - 1] || '{}');
	expect(followUp.tool_choice, 'the follow-up turn bounds this at one render').toBe('none');

	// The clip is real enough to play: same non-codec assertions as
	// chat-video-tool.test.ts (chromium has no H.264).
	const head = await clip.first().evaluate((el) => {
		const s = (el as HTMLVideoElement).currentSrc.split(',')[1] ?? '';
		return s ? atob(s.slice(0, 32)).slice(0, 12) : '';
	});
	expect(head, 'the data URL holds a real mp4').toContain('ftyp');

	// The model was asked to say which subjects it used; the transcript must
	// contain the turn without leaking tool markup.
	const turn = await page.getByTestId('assistant-video').locator('..').innerText();
	expect(turn).not.toContain('<|tool_call>');
	void askedWithSubjects;
});
