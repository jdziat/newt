import { test, expect } from '@playwright/test';

test.use({ viewport: { width: 1440, height: 1600 } });

test('training history and latest sample follow polling without replay regression', async ({
	page
}, testInfo) => {
	// releaseLock runs in the consumer's finally block, after parsing the replay.
	// Completing route.fulfill alone does not prove the application consumed it.
	await page.addInitScript(() => {
		const originalFetch = window.fetch.bind(window);
		window.fetch = async (...args) => {
			const response = await originalFetch(...args);
			if (response.url.endsWith('/jobs/monitored/events') && response.body) {
				const getReader = response.body.getReader.bind(response.body);
				Object.defineProperty(response.body, 'getReader', {
					value: () => {
						const reader = getReader();
						const releaseLock = reader.releaseLock.bind(reader);
						reader.releaseLock = () => {
							releaseLock();
							document.documentElement.dataset.trainingReplayConsumed = 'true';
						};
						return reader;
					}
				});
			}
			return response;
		};
	});
	const initial = { step: 1001, grad_norm: 8, clip_coef: 0.25, clipped_steps: 100 };
	const final = { step: 1200, grad_norm: 9.25, clip_coef: 0.125, clipped_steps: 101 };
	let completed = false;
	const job = () => ({
		id: 'monitored',
		output_name: 'Monitored run',
		status: completed ? 'completed' : 'training',
		step: completed ? 1200 : 1001,
		total_steps: 1200,
		epoch: 1,
		total_epochs: 1,
		last_loss: 0.1,
		last_lr: 0.0001,
		eta_seconds: -1,
		checkpoints: [],
		config: {},
		telemetry: completed ? final : initial
	});
	const legacy = {
		...job(),
		id: 'legacy',
		output_name: 'Legacy run',
		status: 'completed',
		telemetry: undefined
	};
	await page.route('**/v1/diffusion/models', (r) => r.fulfill({ json: { data: [] } }));
	await page.route('**/v1/diffusion/training/batches', (r) => r.fulfill({ json: { batches: [] } }));
	await page.route('**/v1/diffusion/training/jobs', (r) =>
		r.fulfill({ json: { jobs: [job(), legacy] } })
	);
	let holdPolling = false;
	let resumePolling!: () => void;
	const pollingResumed = new Promise<void>((resolve) => {
		resumePolling = resolve;
	});
	await page.route('**/v1/diffusion/training/jobs/monitored', async (r) => {
		if (holdPolling) await pollingResumed;
		await r.fulfill({ json: job() });
	});
	await page.route('**/v1/diffusion/training/jobs/legacy', (r) => r.fulfill({ json: legacy }));
	let releaseReplay!: () => void;
	const replayReady = new Promise<void>((resolve) => {
		releaseReplay = resolve;
	});
	let replayFinished!: () => void;
	const replayDelivered = new Promise<void>((resolve) => {
		replayFinished = resolve;
	});
	await page.route('**/v1/diffusion/training/jobs/monitored/events', async (r) => {
		await replayReady;
		await r.fulfill({
			contentType: 'text/event-stream',
			body: `data: ${JSON.stringify({
				type: 'step',
				step: 1000,
				grad_norm: 2,
				clip_coef: 0.5,
				clipped_steps: 3
			})}\n\ndata: [DONE]\n\n`
		});
		replayFinished();
	});
	await page.route('**/v1/diffusion/training/jobs/legacy/events', (r) =>
		r.fulfill({ contentType: 'text/event-stream', body: 'data: [DONE]\n\n' })
	);
	await page.goto('/#/training/images');
	const selector = page.getByRole('combobox', { name: 'Training run', exact: true });
	await selector.selectOption('monitored');
	await expect(page.getByText('Gradient norm 8.000 (step 1001)', { exact: false })).toBeVisible();
	completed = true;
	await expect(selector.locator('option:checked')).toContainText('completed');
	const norm = page.getByText('Gradient norm 9.250 (step 1200)', { exact: false });
	await expect(norm).toBeVisible();
	// A later poll must not repair a replay regression before we inspect it.
	holdPolling = true;
	releaseReplay();
	await replayDelivered;
	await expect(page.locator('html')).toHaveAttribute('data-training-replay-consumed', 'true');
	expect(await page.getByText('Gradient norm', { exact: false }).textContent()).toContain(
		'Gradient norm 9.250 (step 1200)'
	);
	holdPolling = false;
	resumePolling();
	await page.reload();
	await expect(norm).toBeVisible();
	await expect(selector.locator('option:checked')).toContainText('completed');
	await page.getByRole('heading', { name: '3. Monitor your run' }).scrollIntoViewIfNeeded();
	await page.screenshot({
		path: testInfo.outputPath('training-latest-sample.png'),
		fullPage: true
	});
	await selector.selectOption('legacy');
	await expect(page.getByText('Legacy run · completed', { exact: true })).toBeVisible();
	await expect(page.getByText('Gradient norm', { exact: false })).toHaveCount(0);
});
