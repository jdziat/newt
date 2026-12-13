import { test } from '@playwright/test';
import { mkdirSync } from 'node:fs';

/**
 * SCREENSHOTS FOR A HUMAN TO JUDGE. No assertions: this exists to put the
 * chrome in front of a reviewer at the sizes people actually use it.
 */
const OUT = process.env.AGENT_REVIEW_DIR ?? 'test-results/agent-review';

test.setTimeout(300_000);

test('capture the sidebars', async ({ page }) => {
	mkdirSync(OUT, { recursive: true });
	const settings = await (await page.request.get('/v1/settings')).json();

	await page.setViewportSize({ width: 1440, height: 1000 });
	await page.goto('/#/');
	await page
		.getByPlaceholder('Ask anything...')
		.waitFor({ state: 'visible', timeout: 60000 })
		.catch(() => {});
	await page
		.locator('body')
		.filter({ hasText: settings.default_model })
		.first()
		.waitFor({ timeout: 60000 })
		.catch(() => {});

	// Open the config sidebar if it is collapsed.
	const expand = page.getByRole('button', { name: /Expand config sidebar/i });
	if (await expand.isVisible().catch(() => false)) await expand.click();
	await page.waitForTimeout(800);

	await page.screenshot({ path: `${OUT}/ui-both-sidebars.png`, fullPage: false });

	const config = page.getByTestId('config-sidebar');
	if (await config.isVisible().catch(() => false)) {
		await config.screenshot({ path: `${OUT}/ui-config-sidebar.png` });
	}

	// The left sidebar, whatever it is called in this build.
	const left = page.locator('[data-sidebar="sidebar"]').first();
	if (await left.isVisible().catch(() => false)) {
		await left.screenshot({ path: `${OUT}/ui-left-sidebar.png` });
	}

	await page.setViewportSize({ width: 820, height: 900 });
	await page.waitForTimeout(500);
	await page.screenshot({ path: `${OUT}/ui-narrow.png`, fullPage: false });
});
