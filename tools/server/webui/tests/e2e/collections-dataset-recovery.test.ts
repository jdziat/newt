import { test, expect, type Route } from '@playwright/test';

test.setTimeout(30000);
test.afterEach(async ({ page }, info) => {
	await page.screenshot({ path: info.outputPath('final-state.png'), fullPage: true });
});

// Served by the rebuilt application; controlled API timing exercises races
// independently of the optional PostgreSQL/S3 deployment.
test('collection dataset responses retain their owner and newer draft', async ({
	page
}, testInfo) => {
	const dataset = (id: string, collection_id: string) => ({
		id,
		collection_id,
		n_series: 1,
		n_points: 3,
		stats: {
			n_series: 1,
			n_points: 3,
			n_null: 0,
			length_min: 3,
			length_max: 3,
			length_mean: 3,
			min: 1,
			max: 3
		}
	});
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	await page.setViewportSize({ width: 1440, height: 1100 });
	await page.route('**/v1/collections', (r) =>
		r.fulfill({
			json: [
				{ id: 'a', name: 'Collection A' },
				{ id: 'b', name: 'Collection B' }
			]
		})
	);
	let oldList: Route | undefined;
	let upload: Route | undefined;
	let aLists = 0;
	let failB = false;
	await page.route('**/v1/collections/a/datasets', async (r) => {
		if (r.request().method() === 'POST') {
			upload = r;
			return;
		}
		if (++aLists === 1) {
			oldList = r;
			return;
		}
		await r.fulfill({ json: [] });
	});
	await page.route('**/v1/collections/b/datasets', (r) =>
		r.fulfill(
			failB
				? { status: 503, json: { error: { message: 'Dataset storage unavailable' } } }
				: { json: [dataset('current-b', 'b')] }
		)
	);
	await page.goto('/#/collections');
	await page.getByRole('button', { name: 'Toggle Sidebar', exact: true }).click();
	await page.getByTestId('collection-item-a').click();
	await expect.poll(() => !!oldList).toBe(true);
	await page.getByTestId('collection-item-b').click();
	await expect(page.getByTestId('dataset-row-current-b')).toBeVisible();
	await oldList!.fulfill({ json: [dataset('stale-a', 'a')] });
	await expect(page.getByTestId('dataset-row-stale-a')).toHaveCount(0);
	await page.getByTestId('collection-item-a').click();
	const original = '{"id":"old","values":[1,2,3]}';
	const newer = '{"id":"next","values":[4,5,6,7]}';
	await page.getByLabel('Dataset JSONL').fill(original);
	await page.getByTestId('upload-btn').click();
	await expect.poll(() => !!upload).toBe(true);
	expect(upload!.request().postData()).toBe(original);
	await page.getByLabel('Dataset JSONL').fill(newer);
	await page.getByTestId('collection-item-b').click();
	await upload!.fulfill({ json: dataset('uploaded-a', 'a') });
	await expect(page.getByLabel('Dataset JSONL')).toHaveValue(newer);
	await expect(page.getByTestId('dataset-row-current-b')).toBeVisible();
	await page.screenshot({
		path: testInfo.outputPath('collection-draft-preserved.png'),
		fullPage: true
	});
	failB = true;
	await page.getByTestId('collection-item-a').click();
	await page.getByTestId('collection-item-b').click();
	await expect(page.getByRole('button', { name: 'Retry dataset list' })).toBeVisible();
	await page.screenshot({ path: testInfo.outputPath('collection-list-error.png'), fullPage: true });
	failB = false;
	await page.getByRole('button', { name: 'Retry dataset list' }).click();
	await expect(page.getByTestId('dataset-row-current-b')).toBeVisible();
	await expect(page.getByLabel('Dataset JSONL')).toHaveValue(newer);
	expect(errors).toEqual([]);
});

test('mobile collection controls stack above a usable dataset editor', async ({
	page
}, testInfo) => {
	await page.setViewportSize({ width: 390, height: 844 });
	await page.route('**/v1/collections', (route) =>
		route.fulfill({ json: [{ id: 'mobile', name: 'Mobile collection' }] })
	);
	await page.route('**/v1/collections/mobile/datasets', (route) => route.fulfill({ json: [] }));
	await page.goto('/#/collections');
	await page.getByRole('button', { name: 'Toggle Sidebar', exact: true }).click();
	await page.getByTestId('collection-item-mobile').click();
	await page.keyboard.press('Escape');
	await expect(page.getByRole('dialog')).toHaveCount(0);
	const editor = page.getByLabel('Dataset JSONL');
	await editor.fill('{"id":"mobile-series","values":[1,2,3,4]}');
	await editor.scrollIntoViewIfNeeded();
	const box = await editor.boundingBox();
	expect(box).not.toBeNull();
	expect(box!.width).toBeGreaterThanOrEqual(300);
	expect(box!.x).toBeGreaterThanOrEqual(0);
	expect(box!.x + box!.width).toBeLessThanOrEqual(390);
	await expect(page.getByTestId('upload-btn')).toBeEnabled();
	await page.screenshot({ path: testInfo.outputPath('collection-dataset-mobile.png') });
	const controls = page.getByTestId('view-segmented-control');
	await controls.scrollIntoViewIfNeeded();
	const controlsBox = await controls.boundingBox();
	const datasetBox = await page.getByTestId('collection-dataset-panel').boundingBox();
	expect(controlsBox!.y + controlsBox!.height).toBeLessThanOrEqual(datasetBox!.y);
	await page.screenshot({ path: testInfo.outputPath('collection-controls-mobile.png') });
	await page.setViewportSize({ width: 1440, height: 1000 });
	const desktopControls = await controls.boundingBox();
	const desktopDataset = await page.getByTestId('collection-dataset-panel').boundingBox();
	expect(desktopControls!.x + desktopControls!.width).toBeLessThanOrEqual(desktopDataset!.x);
	await expect(editor).toHaveValue('{"id":"mobile-series","values":[1,2,3,4]}');
});
