import { test, expect } from '@playwright/test';

test('supported image/video workspaces remain reachable without loaded models', async ({
	page
}, testInfo) => {
	const response = await page.request.get('/props');
	expect(response.ok()).toBe(true);
	const props = await response.json();
	expect(props.workspace_support).toEqual({ images: true, videos: true });
	test.skip(
		props.capabilities?.images || props.capabilities?.videos,
		'Requires a server started without generation models'
	);
	await page.setViewportSize({ width: 1440, height: 1000 });
	await page.goto('/#/');
	const nav = page.getByRole('navigation', { name: 'Primary', exact: true });
	await nav.getByRole('link', { name: 'Images', exact: true }).click();
	await expect(page.getByTestId('image-no-model')).toBeVisible();
	await expect(nav.getByRole('link', { name: 'Images', exact: true })).toHaveAttribute(
		'aria-current',
		'page'
	);
	await expect(page.getByRole('link', { name: 'Train an image LoRA' })).toBeVisible();
	await page.screenshot({ path: testInfo.outputPath('images-no-model-desktop.png') });
	await nav.getByRole('link', { name: 'Videos', exact: true }).click();
	await expect(page.getByTestId('video-no-model')).toBeVisible();
	await page.screenshot({ path: testInfo.outputPath('videos-no-model-desktop.png') });
	await nav.getByRole('link', { name: 'Gallery', exact: true }).click();
	await expect(page.getByRole('heading', { name: 'Gallery', exact: true })).toBeVisible();
	await page.setViewportSize({ width: 390, height: 844 });
	await nav.getByRole('link', { name: 'Images', exact: true }).click();
	await expect(page.getByTestId('image-no-model')).toBeVisible();
	await expect(nav.getByRole('link', { name: 'Images', exact: true })).toHaveAttribute(
		'aria-current',
		'page'
	);
	await page.screenshot({ path: testInfo.outputPath('images-no-model-mobile.png') });
	await nav.getByRole('link', { name: 'Videos', exact: true }).click();
	await expect(page.getByTestId('video-no-model')).toBeVisible();
	await page.screenshot({ path: testInfo.outputPath('videos-no-model-mobile.png') });
});
test('explicit unsupported workspaces stay hidden while local gallery remains reachable', async ({
	page
}) => {
	await page.route('**/props?*', async (route) => {
		const response = await route.fetch();
		const props = await response.json();
		await route.fulfill({
			json: { ...props, workspace_support: { images: false, videos: false } }
		});
	});
	await page.setViewportSize({ width: 1440, height: 1000 });
	await page.goto('/#/gallery');
	const nav = page.getByRole('navigation', { name: 'Primary', exact: true });
	await expect(page.getByRole('heading', { name: 'Gallery', exact: true })).toBeVisible();
	await expect(nav.getByRole('link', { name: 'Images', exact: true })).toHaveCount(0);
	await expect(nav.getByRole('link', { name: 'Videos', exact: true })).toHaveCount(0);
	await expect(nav.getByRole('link', { name: 'Gallery', exact: true })).toBeVisible();
});

test('workspace sidebar control stays above scrolled form fields without remounting the draft', async ({
	page
}, testInfo) => {
	await page.setViewportSize({ width: 390, height: 844 });
	await page.goto('/#/training/images');
	const adapter = page.getByRole('textbox', { name: 'Adapter name', exact: true });
	await adapter.fill('sidebar-scroll-draft');
	const title = page.getByRole('heading', { name: 'Image LoRA training', exact: true });
	await title.scrollIntoViewIfNeeded();
	const select = page.getByRole('combobox', { name: /Training goal/ });
	const toolbar = page.getByTestId('workspace-sidebar-toolbar');
	await expect(toolbar).toBeVisible();
	await select.evaluate((e) => {
		let ancestor = e.parentElement;
		while (ancestor && ancestor.scrollHeight <= ancestor.clientHeight)
			ancestor = ancestor.parentElement;
		if (!ancestor) throw new Error('Missing training scroll container');
		ancestor.scrollTop += e.getBoundingClientRect().top - ancestor.getBoundingClientRect().top - 8;
	});
	const toggle = page.getByRole('button', { name: 'Toggle Sidebar', exact: true });
	const toggleBox = await toggle.boundingBox();
	const fieldBox = await select.boundingBox();
	expect(toggleBox).not.toBeNull();
	expect(fieldBox).not.toBeNull();
	expect(toggleBox!.y + toggleBox!.height).toBeLessThanOrEqual(fieldBox!.y);
	await page.screenshot({ path: testInfo.outputPath('training-scroll-toolbar-mobile.png') });
	await page.setViewportSize({ width: 1440, height: 1000 });
	await page.waitForTimeout(300);
	await page.keyboard.press('Control+b');
	await expect(toolbar).toBeVisible();
	await expect(adapter).toHaveValue('sidebar-scroll-draft');
	await page.keyboard.press('Control+b');
	await expect(toolbar).toBeVisible();
	await expect(adapter).toHaveValue('sidebar-scroll-draft');
});

test('fresh desktop Collections exposes its closed sidebar opener', async ({ page }, testInfo) => {
	await page.setViewportSize({ width: 1440, height: 1000 });
	await page.goto('/#/collections');
	const toggle = page.getByRole('button', { name: 'Toggle Sidebar', exact: true });
	await expect(toggle).toBeVisible();
	const sidebar = page.locator('[data-slot="sidebar-container"]');
	await toggle.click();
	await expect(sidebar).toBeInViewport();
	await expect.poll(async () => (await sidebar.boundingBox())?.x).toBe(68);
	await page.waitForTimeout(250);
	await page.screenshot({ path: testInfo.outputPath('collections-sidebar-open-desktop.png') });
	await toggle.click();
	await expect(toggle).toBeVisible();
});
