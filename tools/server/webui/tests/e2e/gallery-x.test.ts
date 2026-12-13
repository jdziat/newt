import { expect, test } from '@playwright/test';

/**
 * The gallery generation-detail panel must show exactly ONE close X in the
 * top-right corner. When mounted inside Sheet.Content (narrow layout), the
 * sheet's own X renders; the detail panel's header X must be suppressed.
 * The bug: two stacked, slightly-skewed XX in the corner.
 *
 * Navigates to the gallery against the live server, opens the first
 * generation's detail panel, and asserts exactly one close button.
 */
test('gallery detail shows exactly one X close button, not two', async ({ page }) => {
	const serverUrl = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';
	await page.goto(serverUrl + '/#/gallery');
	// Wait for at least one gallery cell (GalleryScreen renders each item as
	// a button[data-testid="gallery-cell"], see GalleryScreen.svelte:213).
	await page.waitForSelector('[data-testid="gallery-cell"]', { timeout: 15_000 });
	// Click the first cell
	const items = page.locator('[data-testid="gallery-cell"]');
	await expect(items.first()).toBeVisible();
	await items.first().click();
	// Wait for the detail panel
	await page.waitForSelector('[data-testid="gallery-detail"]', { timeout: 10_000 });
	// Exactly one close affordance, whether the sheet variant (suppressed
	// header X, the sheet's own X is the affordance) or the desktop aside.
	const closeButtons = page.locator('[data-testid="gallery-detail"] button[aria-label*="lose" i]');
	await expect(closeButtons).toHaveCount(1);
	await page.screenshot({ path: '/tmp/gallery-detail-x.png', fullPage: false });
});
