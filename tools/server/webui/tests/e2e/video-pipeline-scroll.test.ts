import { expect, test } from '@playwright/test';

// Regression: the pipeline page must scroll on overflow so the checkpoint
// approval controls at the bottom stay reachable. The workspace container in
// +layout.svelte is overflow-hidden, so the page supplies its own scroll region
// (the sidebar has its own scroller, hence the class-specific locator).
test('video pipeline: page scrolls to reach checkpoint approvals', async ({ page }) => {
	test.setTimeout(300000);
	await page.setViewportSize({ width: 1440, height: 720 });
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));

	await page.goto('http://127.0.0.1:8080/#/video-pipeline');
	await expect(page.locator('#pipeline-description')).toBeVisible();
	await page.locator('#pipeline-description').fill('A red balloon drifts over a quiet city at dawn, then lands in a park.');
	await page.locator('#pipeline-duration').fill('6');
	await page.getByRole('button', { name: 'Create pipeline' }).click();

	const storyboard = page.locator('section').filter({ has: page.getByRole('heading', { name: 'Storyboard' }) });
	await storyboard.getByRole('button', { name: 'Use one-shot plan' }).click();
	await expect(storyboard.locator('article').first()).toBeVisible();

	await page.getByRole('button', { name: 'Generate checkpoints' }).click();
	const approve = page.getByRole('button', { name: 'Approve', exact: true }).first();
	await expect(approve).toBeVisible({ timeout: 240000 });

	const scroller = page.locator('div.max-w-7xl.overflow-y-auto');
	const dims = await scroller.evaluate((el) => ({ scrollHeight: el.scrollHeight, clientHeight: el.clientHeight }));
	expect(dims.scrollHeight).toBeGreaterThan(dims.clientHeight);

	const lastApprove = page.getByRole('button', { name: 'Approve', exact: true }).last();
	await lastApprove.scrollIntoViewIfNeeded();
	await expect.poll(() => scroller.evaluate((el) => el.scrollTop)).toBeGreaterThan(0);

	await lastApprove.click();
	await expect(page.getByRole('button', { name: 'Approved' }).first()).toBeVisible({ timeout: 30000 });
	expect(errors, errors.join('; ')).toHaveLength(0);
});
