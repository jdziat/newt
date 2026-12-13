import { test, expect } from '@playwright/test';
import { IMAGE_TRAINING_DRAFT_KEY } from '../../src/lib/services/image-training-draft';

test('image recipe and uploaded dataset recover without persisting file blobs', async ({
	page
}) => {
	let present = true;
	await page.route('**/v1/diffusion/models', (r) =>
		r.fulfill({
			json: {
				data: [
					{
						id: 'draft-krea.gguf',
						path: '/models/draft-krea.gguf',
						architecture: 'krea2',
						category: 'image',
						status: 'loaded'
					}
				]
			}
		})
	);
	await page.route('**/v1/diffusion/training/batches', (r) =>
		r.fulfill({
			json: {
				batches: present
					? [
							{
								id: 'uploaded-batch',
								name: 'Uploaded character',
								count: 12,
								ready: true,
								resolution_default: 512,
								caption_dropout_default: 0.1
							}
						]
					: []
			}
		})
	);
	await page.route('**/v1/diffusion/training/jobs', (r) => r.fulfill({ json: { jobs: [] } }));
	await page.goto('/#/training/images');
	await page
		.getByRole('combobox', { name: 'Saved dataset', exact: true })
		.selectOption('uploaded-batch');
	await page
		.getByRole('combobox', { name: 'Base model', exact: true })
		.selectOption('draft-krea.gguf');
	await page.getByLabel('Adapter name', { exact: true }).fill('character-pose-draft');
	await page.getByLabel('Training steps', { exact: true }).fill('123');
	await page.getByText('Advanced recipe', { exact: true }).click();
	await page.getByLabel('Warmup steps', { exact: true }).fill('0');
	await page.getByLabel(/Keep checkpoints/).fill('0');
	await page.getByRole('combobox', { name: 'Scope', exact: true }).selectOption('full');
	await expect
		.poll(() =>
			page.evaluate(
				(key) => JSON.parse(localStorage.getItem(key) ?? '{}').draft?.recipe?.scope,
				IMAGE_TRAINING_DRAFT_KEY
			)
		)
		.toBe('full');
	await page.reload();
	await expect(page.getByLabel('Adapter name', { exact: true })).toHaveValue(
		'character-pose-draft'
	);
	await expect(page.getByRole('combobox', { name: 'Saved dataset', exact: true })).toHaveValue(
		'uploaded-batch'
	);
	await expect(page.getByRole('combobox', { name: 'Base model', exact: true })).toHaveValue(
		'draft-krea.gguf'
	);
	await expect(page.getByLabel('Training steps', { exact: true })).toHaveValue('123');
	await page.getByText('Advanced recipe', { exact: true }).click();
	await expect(page.getByLabel('Warmup steps', { exact: true })).toHaveValue('0');
	await expect(page.getByLabel(/Keep checkpoints/)).toHaveValue('0');
	const saved = await page.evaluate(
		(key) => JSON.parse(localStorage.getItem(key)!),
		IMAGE_TRAINING_DRAFT_KEY
	);
	expect(saved.draft.recipe.scope).toBe('full');
	// The opt-in scope must survive draft validation and reload just like full.
	await page.getByRole('combobox', { name: 'Scope', exact: true }).selectOption('attention');
	await expect
		.poll(() =>
			page.evaluate(
				(key) => JSON.parse(localStorage.getItem(key) ?? '{}').draft?.recipe?.scope,
				IMAGE_TRAINING_DRAFT_KEY
			)
		)
		.toBe('attention');
	await page.reload();
	await page.getByText('Advanced recipe', { exact: true }).click();
	await expect(page.getByRole('combobox', { name: 'Scope', exact: true })).toHaveValue('attention');
	expect(saved.draft).not.toHaveProperty('uploads');
	// A deleted server dataset is not revived by browser persistence.
	present = false;
	await page.reload();
	await expect(page.getByRole('combobox', { name: 'Saved dataset', exact: true })).toHaveValue('');
	await expect(
		page.getByText(
			'The saved dataset is no longer available on this server. Select another dataset.',
			{ exact: true }
		)
	).toBeVisible();
	await expect(page.getByLabel('Adapter name', { exact: true })).toHaveValue(
		'character-pose-draft'
	);
});

test('uploaded dataset and recipe restore against the real server', async ({ page }, testInfo) => {
	const source = process.env.TRAINING_TEST_IMAGE;
	test.skip(!source, 'Set TRAINING_TEST_IMAGE for the real dataset roundtrip.');
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	await page.setViewportSize({ width: 1440, height: 1000 });
	await page.goto('/#/training/images');
	await page.getByText('Create dataset', { exact: true }).click();
	await page.getByLabel('Dataset name', { exact: true }).fill(`draft-recovery-${Date.now()}`);
	await page.getByLabel('Training images', { exact: true }).setInputFiles(source!);
	await page
		.getByRole('textbox', { name: /Caption for/ })
		.fill('A tricolor dog wearing brass goggles and a teal scarf.');
	const uploaded = page.waitForResponse(
		(r) => r.url().endsWith('/items') && r.request().method() === 'POST'
	);
	await page.getByRole('button', { name: 'Save dataset (1 images)', exact: true }).click();
	expect((await uploaded).ok()).toBe(true);
	const selection = page.getByRole('combobox', { name: 'Saved dataset', exact: true });
	await expect(selection).not.toHaveValue('');
	const batch = await selection.inputValue();
	try {
		await page.getByLabel('Adapter name', { exact: true }).fill('recoverable-recipe');
		await page.getByLabel('Training steps', { exact: true }).fill('321');
		await page.getByText('Advanced recipe', { exact: true }).click();
		await page.getByLabel('Warmup steps', { exact: true }).fill('0');
		await page.getByLabel(/Keep checkpoints/).fill('0');
		await page.reload();
		await expect(selection).toHaveValue(batch);
		await expect(page.getByLabel('Adapter name', { exact: true })).toHaveValue(
			'recoverable-recipe'
		);
		await expect(page.getByLabel('Training steps', { exact: true })).toHaveValue('321');
		await page.getByText('Advanced recipe', { exact: true }).click();
		await expect(page.getByLabel('Warmup steps', { exact: true })).toHaveValue('0');
		await expect(page.getByLabel(/Keep checkpoints/)).toHaveValue('0');
		await page.screenshot({
			path: testInfo.outputPath('real-draft-restored-desktop.png'),
			fullPage: true
		});
		await page.setViewportSize({ width: 390, height: 844 });
		await page
			.getByRole('heading', { name: '2. Configure training', exact: true })
			.scrollIntoViewIfNeeded();
		await page.screenshot({
			path: testInfo.outputPath('real-draft-restored-mobile.png'),
			fullPage: true
		});
		const deleted = await page.request.delete(
			`/v1/diffusion/training/batches/${encodeURIComponent(batch)}`
		);
		expect(deleted.ok()).toBe(true);
		await page.reload();
		await expect(selection).toHaveValue('');
		await expect(
			page.getByText(
				'The saved dataset is no longer available on this server. Select another dataset.',
				{ exact: true }
			)
		).toBeVisible();
		await expect(page.getByLabel('Adapter name', { exact: true })).toHaveValue(
			'recoverable-recipe'
		);
		expect(errors).toEqual([]);
	} finally {
		await page.request.delete(`/v1/diffusion/training/batches/${encodeURIComponent(batch)}`);
	}
});
