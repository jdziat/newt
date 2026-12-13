import { expect, test } from '@playwright/test';
import { mkdirSync } from 'node:fs';

/**
 * Serve-and-chat gate of the distributed hardware CI (plan P1c).
 *
 * A server (single process, TP ring, or the front on :8090) is already running. The test sends one chat through the real
 * page, requires a non-empty answer from the server, reloads, requires the conversation to survive, and writes screenshots
 * that a human must inspect (AGENTS.md: a passing assertion alone is not the bar).
 *
 *   DIST_CHAT_URL=http://127.0.0.1:8081 \
 *     node_modules/.bin/playwright test tests/e2e/distributed-chat.test.ts \
 *     --config=playwright-e2e.config.ts --reporter=list
 *
 * It skips (and says so) without DIST_CHAT_URL. A skip is not a pass for the nightly gate: the nightly suite lists this
 * test as pending until a nightly host runs it with a server up. Screenshots land in DIST_CHAT_OUT (default test-results/distributed-chat).
 */
const URL = process.env.DIST_CHAT_URL;
const OUT = process.env.DIST_CHAT_OUT ?? 'test-results/distributed-chat';

test.skip(!URL, 'DIST_CHAT_URL is not set: no distributed server to chat with');
test.setTimeout(900_000);

test('a chat through the distributed server answers, and survives a reload', async ({ page }) => {
	mkdirSync(OUT, { recursive: true });
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	await page.setViewportSize({ width: 1280, height: 900 });

	const answers: string[] = [];
	page.on('response', async (res) => {
		if (res.request().method() !== 'POST' || !res.url().includes('/v1/chat/completions')) return;
		try {
			const text = await res.text();
			answers.push(text);
		} catch {
			// a streamed body may be gone once the page navigates; the count below is what matters
		}
	});

	await page.goto(`${URL}/#/`);
	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled({ timeout: 120_000 });
	await page.screenshot({ path: `${OUT}/01-loaded.png`, fullPage: true, animations: 'disabled' });

	const question = 'Reply with exactly one short sentence that contains the word "distributed".';
	await composer.fill(question);
	await composer.press('Enter');

	await expect.poll(() => answers.length, { timeout: 600_000 }).toBeGreaterThan(0);
	await expect
		.poll(() => answers.some((a) => /"content"\s*:\s*"[^"]+/.test(a)), { timeout: 600_000 })
		.toBe(true);
	await expect(page.getByText(question, { exact: false })).toBeVisible();
	await page.screenshot({ path: `${OUT}/02-answered.png`, fullPage: true, animations: 'disabled' });

	await page.reload();
	await expect(page.getByText(question, { exact: false })).toBeVisible({ timeout: 60_000 });
	await page.screenshot({ path: `${OUT}/03-after-reload.png`, fullPage: true, animations: 'disabled' });

	expect(errors, 'the page raised errors').toEqual([]);
});
