import { expect, test } from '@playwright/test';

// Live server only: no intercepted requests or synthetic forecast responses.
// Start with --chronos-model /path/to/chronos-2.gguf --chronos-backend cpu.
const server = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';

test('live forecast draft, saved run, CSV and mobile workspace', async ({ page }, testInfo) => {
	test.setTimeout(180_000);
	await page.setViewportSize({ width: 1440, height: 1000 });
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	await page.goto(`${server}/#/forecast`);
	await expect(page.locator('[data-testid="forecast-workbench"]')).toBeVisible();
	await page.locator('#series-id-input').fill('workspace-demand');
	const values = Array.from({ length: 24 }, (_, i) => String(30 + i + Math.sin(i) * 3)).join('\n');
	await page.locator('[data-testid="forecast-sidebar"] textarea').first().fill(values);
	await page.locator('#quantile-select').selectOption('10-50-90');
	// Navigation destroys the controls component; the draft must survive.
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Model Browser', exact: true })
		.click();
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Forecast', exact: true })
		.click();
	await expect(page.locator('#series-id-input')).toHaveValue('workspace-demand');
	await expect(page.locator('[data-testid="forecast-sidebar"] textarea').first()).toHaveValue(
		values
	);
	const completed = page.waitForResponse(
		(r) => r.url().endsWith('/v1/forecast') && r.request().method() === 'POST'
	);
	await page.getByRole('button', { name: 'Run forecast', exact: true }).click();
	const result = await completed;
	expect(result.ok()).toBe(true);
	const body = await result.json();
	expect(body.forecasts[0].id).toBe('workspace-demand');
	expect(
		body.forecasts[0].quantiles['0.5'].every(
			(v: unknown) => typeof v === 'number' && Number.isFinite(v)
		)
	).toBe(true);
	await expect(page.locator('svg[aria-label="Forecast fan chart"]')).toBeVisible();
	await page.screenshot({ path: testInfo.outputPath('forecast-desktop.png'), fullPage: true });
	const downloaded = page.waitForEvent('download');
	await page.getByRole('button', { name: 'Download CSV', exact: true }).click();
	const csv = await downloaded;
	expect(csv.suggestedFilename()).toBe('forecast-workspace-demand.csv');
	await csv.saveAs(testInfo.outputPath(csv.suggestedFilename()));
	await page.getByRole('button', { name: 'New forecast', exact: true }).click();
	await expect(page.locator('#series-id-input')).toHaveValue('series-1');
	await expect(page.locator('[data-testid="forecast-sidebar"] textarea').first()).toHaveValue('');
	await expect(page.locator('[data-testid="forecast-chart-wrapper"]')).toHaveCount(0);
	await page.reload();
	const savedId = await page.locator('#saved-forecasts option').nth(1).getAttribute('value');
	await page.locator('#saved-forecasts').selectOption(savedId!);
	await expect(page.locator('#series-id-input')).toHaveValue('workspace-demand');
	await expect(page.locator('svg[aria-label="Forecast fan chart"]')).toBeVisible();
	await expect(page.locator('#quantile-select')).toHaveValue('10-50-90');
	await page.setViewportSize({ width: 390, height: 844 });
	await expect(page.locator('[data-testid="forecast-sidebar"]')).toBeVisible();
	const controls = page.locator('[data-testid="forecast-sidebar"]');
	expect((await controls.boundingBox())!.width).toBeGreaterThan(300);
	const workbench = page.locator('[data-testid="forecast-workbench"]');
	expect(await workbench.evaluate((e) => e.scrollWidth)).toBeLessThanOrEqual(390);
	await controls.scrollIntoViewIfNeeded();
	await page.screenshot({
		path: testInfo.outputPath('forecast-mobile-controls.png'),
		fullPage: true
	});
	await page.getByRole('button', { name: 'Collapse controls sidebar', exact: true }).click();
	await page.locator('svg[aria-label="Forecast fan chart"]').scrollIntoViewIfNeeded();
	await page.screenshot({
		path: testInfo.outputPath('forecast-mobile-results.png'),
		fullPage: true
	});
	await page
		.getByRole('button', { name: 'More, current workspace: Forecast', exact: true })
		.click();
	const initialTheme = await page.locator('html').getAttribute('class');
	await page.getByRole('button', { name: 'Toggle theme', exact: true }).click();
	await expect.poll(() => page.locator('html').getAttribute('class')).not.toBe(initialTheme);
	await page.screenshot({ path: testInfo.outputPath('forecast-mobile-more.png'), fullPage: true });
	expect(errors).toEqual([]);
});
