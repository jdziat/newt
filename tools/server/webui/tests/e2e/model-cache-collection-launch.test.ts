import { expect, test, type Route } from '@playwright/test';

test.setTimeout(30_000);

// Uses the rebuilt embedded UI with controlled API responses. These tests do
// not claim to validate HuggingFace downloads or PostgreSQL/S3 integration.
test('cached inventory failure recovers and one file does not hide other downloads', async ({
	page
}, info) => {
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	await page.setViewportSize({ width: 1440, height: 1000 });
	let unavailable = true;
	await page.route('**/v1/models/hf/cached', (route) =>
		route.fulfill(
			unavailable
				? { status: 503, json: { error: 'Unavailable' } }
				: {
						json: {
							object: 'list',
							data: [
								{
									id: 'example/model:small.gguf',
									user: 'example',
									model: 'model',
									tag: 'small.gguf',
									size: 1024,
									manifest_path: '/cache/example.json'
								}
							]
						}
					}
		)
	);
	await page.route('https://huggingface.co/api/models?*', (route) =>
		route.fulfill({ json: [{ _id: 'example', id: 'example/model', downloads: 100, likes: 1 }] })
	);
	await page.route('https://huggingface.co/api/models/example/model', (route) =>
		route.fulfill({
			json: { siblings: [{ rfilename: 'small.gguf' }, { rfilename: 'large.gguf' }] }
		})
	);
	await page.goto('/#/models');
	await page.getByRole('button', { name: 'Cached Models', exact: true }).click();
	await expect(page.locator('main').getByRole('alert')).toContainText(
		'Failed to list cached models'
	);
	await expect(page.getByText('No cached models', { exact: true })).toHaveCount(0);
	await page.getByRole('button', { name: 'Toggle Sidebar', exact: true }).click();
	await expect(page.getByRole('button', { name: 'Retry Cache', exact: true })).toBeVisible();
	await page.screenshot({
		path: info.outputPath('cached-error.png'),
		fullPage: true,
		animations: 'disabled'
	});
	unavailable = false;
	await page.getByRole('button', { name: 'Retry', exact: true }).click();
	await expect(page.getByText('example/model:small.gguf', { exact: true })).toBeVisible();
	await page.getByRole('button', { name: 'Search HuggingFace', exact: true }).click();
	await page
		.getByPlaceholder('Search HuggingFace models (e.g., llama, qwen, phi)...')
		.fill('example');
	await page.getByRole('button', { name: /example\/model/ }).click();
	await expect(page.getByText('Downloaded', { exact: true })).toBeVisible();
	await expect(page.getByRole('button', { name: 'Download', exact: true })).toBeVisible();
	await page.screenshot({
		path: info.outputPath('file-specific-download.png'),
		fullPage: true,
		animations: 'disabled'
	});
	expect(errors).toEqual([]);
});

test('late training launch retains its collection and restores its monitor', async ({
	page
}, info) => {
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	await page.setViewportSize({ width: 1440, height: 1000 });
	await page.route('**/v1/collections', (route) =>
		route.fulfill({
			json: [
				{ id: 'a', name: 'Collection A' },
				{ id: 'b', name: 'Collection B' }
			]
		})
	);
	let datasetUnavailable = false;
	const dataset = {
		id: 'dataset-a',
		collection_id: 'a',
		n_series: 1,
		n_points: 1024,
		stats: {
			length_min: 1024,
			length_max: 1024,
			length_mean: 1024,
			n_series: 1,
			n_points: 1024,
			n_null: 0,
			min: 0,
			max: 1
		}
	};
	await page.route('**/v1/collections/*/datasets', (route) =>
		route.fulfill(
			datasetUnavailable
				? { status: 503, json: { error: { message: 'Dataset storage unavailable' } } }
				: {
						json: [
							{
								...dataset,
								id: route.request().url().includes('/a/') ? 'dataset-a' : 'dataset-b',
								collection_id: route.request().url().includes('/a/') ? 'a' : 'b'
							}
						]
					}
		)
	);
	let launch: Route | undefined;
	await page.route('**/v1/collections/a/train', (route) => {
		launch = route;
	});
	await page.route('**/v1/collections/a/jobs/job-a/events', (route) =>
		route.fulfill({
			contentType: 'text/event-stream',
			body: 'data: {"type":"running","epoch":1}\n\n'
		})
	);
	await page.route('**/v1/collections/a/jobs/job-a', (route) =>
		route.fulfill({ json: { id: 'job-a', collection_id: 'a', status: 'running' } })
	);
	await page.goto('/#/collections');
	await page.getByRole('button', { name: 'Toggle Sidebar', exact: true }).click();
	await page.getByTestId('collection-item-a').click();
	datasetUnavailable = true;
	await page.getByTestId('view-btn-train').click();
	await expect(page.getByRole('alert')).toContainText('Dataset storage unavailable');
	await expect(page.getByTestId('train-launch-btn')).toBeDisabled();
	await page.screenshot({
		path: info.outputPath('training-datasets-error.png'),
		fullPage: true,
		animations: 'disabled'
	});
	datasetUnavailable = false;
	await page.getByRole('button', { name: 'Retry datasets', exact: true }).click();
	await expect(page.getByTestId('train-launch-btn')).toBeEnabled();
	await page.getByTestId('train-launch-btn').click();
	await expect.poll(() => !!launch).toBe(true);
	await page.getByTestId('collection-item-b').click();
	await expect(page.getByTestId('collection-dataset-panel')).toBeVisible();
	await launch!.fulfill({ status: 202, json: { job_id: 'job-a' } });
	await expect
		.poll(() => page.evaluate(() => localStorage.getItem('chronos.collection.a.activeJob')))
		.toBe('job-a');
	expect(
		await page.evaluate(() => localStorage.getItem('chronos.collection.b.activeJob'))
	).toBeNull();
	await expect(page.getByTestId('collection-dataset-panel')).toBeVisible();
	await page.screenshot({
		path: info.outputPath('late-launch-preserves-selection.png'),
		fullPage: true,
		animations: 'disabled'
	});
	await page.reload();
	if (
		!(await page
			.getByTestId('collection-item-a')
			.evaluate((element) => element.getBoundingClientRect().x >= 0))
	)
		await page.getByRole('button', { name: 'Toggle Sidebar', exact: true }).click();
	await page.getByTestId('collection-item-a').click();
	const monitorRequest = page.waitForRequest('**/v1/collections/a/jobs/job-a/events');
	await page.getByTestId('view-btn-monitor').click();
	await monitorRequest;
	await page.screenshot({
		path: info.outputPath('original-collection-monitor.png'),
		fullPage: true,
		animations: 'disabled'
	});
	expect(errors).toEqual([]);
});
