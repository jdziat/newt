import { expect, test } from '@playwright/test';
import { writeFile } from 'node:fs/promises';
import { TEXT_TRAINING_DRAFT_KEY } from '../../src/lib/services/text-training-draft';

test.setTimeout(60_000);
test.use({ actionTimeout: 10_000 });
test('text training sources, method and settings survive navigation/reload and presets reuse settings', async ({
	page
}, info) => {
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	let jobPosts = 0;
	await page.route('**/v1/fine-tuning/jobs*', async (route) => {
		if (route.request().method() === 'POST') {
			jobPosts++;
			await route.fulfill({
				status: 400,
				json: { error: { message: 'Draft test must not start training' } }
			});
		} else await route.continue();
	});
	await page.setViewportSize({ width: 1440, height: 1100 });
	await page.goto('/#/training');
	await page
		.getByLabel('Training file path', { exact: true })
		.fill('/server/datasets/keep-this-path.txt');
	await page.getByRole('button', { name: 'Paste Text', exact: true }).click();
	await page
		.getByLabel('Training text', { exact: true })
		.fill('Unsubmitted training text.\nPreserve this trailing newline.\n');
	await page.getByLabel('Epochs', { exact: true }).fill('7');
	await page.getByLabel('Learning rate', { exact: true }).fill('0.002');
	await page.getByRole('button', { name: 'Optimizer', exact: true }).click();
	await page.getByRole('option', { name: 'SGD', exact: true }).click();
	await page.getByLabel('LoRA Fine-Tuning', { exact: true }).uncheck();
	await page.getByRole('button', { name: 'Advanced Options', exact: true }).click();
	await page.getByLabel('Context length', { exact: true }).fill('256');
	await page.getByLabel('Warmup steps', { exact: true }).fill('0');
	await page.getByLabel('Gradient Checkpointing', { exact: true }).uncheck();
	await page.getByRole('button', { name: 'Flash attention', exact: true }).click();
	await page.getByRole('option', { name: 'Disabled', exact: true }).click();
	await expect
		.poll(() =>
			page.evaluate(
				(key) => JSON.parse(localStorage.getItem(key)!).draft.flashAttnValue,
				TEXT_TRAINING_DRAFT_KEY
			)
		)
		.toBe('0');
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Model Browser', exact: true })
		.click();
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Training', exact: true })
		.click();
	await expect(page.getByLabel('Training text', { exact: true })).toHaveValue(
		'Unsubmitted training text.\nPreserve this trailing newline.\n'
	);
	await page.reload();
	await expect(page.getByLabel('Epochs', { exact: true })).toHaveValue('7');
	await expect(page.getByRole('button', { name: 'Optimizer', exact: true })).toHaveText('SGD');
	await expect(page.getByLabel('LoRA Fine-Tuning', { exact: true })).not.toBeChecked();
	await expect(page.getByLabel('Context length', { exact: true })).toHaveValue('256');
	await expect(page.getByLabel('Warmup steps', { exact: true })).toHaveValue('0');
	await expect(page.getByRole('button', { name: 'Flash attention', exact: true })).toHaveText(
		'Disabled'
	);
	await expect(page.getByLabel('Gradient Checkpointing', { exact: true })).not.toBeChecked();
	await page.getByTestId('text-training-form').scrollIntoViewIfNeeded();
	await page.screenshot({
		path: info.outputPath('text-draft-restored.png'),
		fullPage: true,
		animations: 'disabled'
	});
	await page.getByRole('button', { name: 'File Path', exact: true }).click();
	await expect(page.getByLabel('Training file path', { exact: true })).toHaveValue(
		'/server/datasets/keep-this-path.txt'
	);
	await expect(
		page.getByText('The draft saves the path, not the file;', { exact: false })
	).toBeVisible();
	await page.getByRole('button', { name: 'Presets', exact: true }).click();
	await page.getByRole('button', { name: /Save Current as Preset/ }).click();
	await page.getByRole('textbox', { name: 'Preset name', exact: true }).fill('Reload recipe');
	await page.getByRole('button', { name: 'Save preset', exact: true }).click();
	const preset = await page.evaluate(() =>
		JSON.parse(localStorage.getItem('Newt.trainingPresets')!).find(
			(p: { name: string }) => p.name === 'Reload recipe'
		)
	);
	expect(preset.params).toMatchObject({
		epochs: 7,
		optimizer: 'sgd',
		use_lora: false,
		context_length: 256,
		warmup_steps: 0,
		gradient_checkpointing: false,
		flash_attn: 0
	});
	for (const field of ['data_path', 'data_text', 'model', 'save_path'])
		expect(preset.params).not.toHaveProperty(field);
	await page.getByRole('button', { name: 'New training draft', exact: true }).click();
	await expect(page.getByLabel('Training file path', { exact: true })).toHaveValue('');
	await page.reload();
	await expect(page.getByRole('button', { name: 'Start Training', exact: true })).toBeDisabled();
	await page.getByRole('button', { name: 'Paste Text', exact: true }).click();
	await expect(page.getByLabel('Training text', { exact: true })).toHaveValue('');
	await page
		.getByLabel('Training text', { exact: true })
		.fill('A new source stays untouched when applying a preset.');
	await page.getByRole('button', { name: 'Presets', exact: true }).click();
	await page.getByRole('button', { name: 'Reload recipe', exact: true }).click();
	await expect(page.getByLabel('Epochs', { exact: true })).toHaveValue('7');
	await expect(page.getByLabel('Training text', { exact: true })).toHaveValue(
		'A new source stays untouched when applying a preset.'
	);
	await expect(page.getByLabel('LoRA Fine-Tuning', { exact: true })).not.toBeChecked();
	await page.getByRole('button', { name: 'Advanced Options', exact: true }).click();
	await expect(page.getByLabel('Warmup steps', { exact: true })).toHaveValue('0');
	await page.screenshot({
		path: info.outputPath('preset-reapplied.png'),
		fullPage: true,
		animations: 'disabled'
	});
	expect(jobPosts).toBe(0);
	expect(errors).toEqual([]);
});

test('storage failure leaves training text editable with an honest warning on mobile', async ({
	page
}, info) => {
	await page.addInitScript((key) => {
		const set = Storage.prototype.setItem;
		Storage.prototype.setItem = function (name, value) {
			if (name === key) throw new DOMException('Storage full', 'QuotaExceededError');
			return set.call(this, name, value);
		};
	}, TEXT_TRAINING_DRAFT_KEY);
	await page.setViewportSize({ width: 390, height: 844 });
	await page.goto('/#/training');
	await page.getByRole('button', { name: 'Paste Text', exact: true }).click();
	await page
		.getByLabel('Training text', { exact: true })
		.fill('Keep this text available when storage is full.');
	await expect(page.getByTestId('text-training-form').getByRole('status')).toContainText(
		'Draft could not be saved'
	);
	await expect(page.getByLabel('Training text', { exact: true })).toHaveValue(
		'Keep this text available when storage is full.'
	);
	await expect(page.getByRole('button', { name: 'Start Training', exact: true })).toBeEnabled();
	await page.getByTestId('text-training-form').scrollIntoViewIfNeeded();
	await page.screenshot({
		path: info.outputPath('text-draft-storage-warning-mobile.png'),
		fullPage: true,
		animations: 'disabled'
	});
});

test('real CPU training completes from a restored draft and reapplied preset', async ({
	page
}, info) => {
	test.skip(
		process.env.TEST_RUN_TEXT_TRAINING !== '1',
		'Opt in against an isolated CPU text-training server'
	);
	test.setTimeout(180_000);
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	await page.setViewportSize({ width: 1440, height: 1100 });
	await page.goto('/#/training');
	await page.getByRole('button', { name: 'New training draft', exact: true }).click();
	await page.getByRole('button', { name: 'Paste Text', exact: true }).click();
	const text =
		'<|im_start|>user\nSay a short greeting.<|im_end|>\n<|im_start|>assistant\nHello! It is nice to meet you. Have a good day.<|im_end|>\n'.repeat(
			20
		);
	await page.getByLabel('Training text', { exact: true }).fill(text);
	await page.getByLabel('LoRA rank', { exact: true }).fill('1');
	await page.getByLabel('LoRA alpha', { exact: true }).fill('1');
	await page.getByRole('button', { name: 'Advanced Options', exact: true }).click();
	await page.getByLabel('Context length', { exact: true }).fill('256');
	await page.getByLabel('Validation split', { exact: true }).fill('0');
	await page.getByLabel('Warmup steps', { exact: true }).fill('0');
	await page.getByLabel('Microbatch size', { exact: true }).fill('256');
	await page.getByLabel('Gradient Checkpointing', { exact: true }).uncheck();
	await page.getByRole('button', { name: 'Presets', exact: true }).click();
	await page.getByRole('button', { name: /Save Current as Preset/ }).click();
	await page
		.getByRole('textbox', { name: 'Preset name', exact: true })
		.fill('CPU draft verification');
	await page.getByRole('button', { name: 'Save preset', exact: true }).click();
	await page.getByLabel('Epochs', { exact: true }).fill('2');
	await page.getByLabel('Warmup steps', { exact: true }).fill('9');
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Model Browser', exact: true })
		.click();
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Training', exact: true })
		.click();
	await expect(page.getByLabel('Training text', { exact: true })).toHaveValue(text);
	await page.reload();
	await expect(page.getByLabel('Training text', { exact: true })).toHaveValue(text);
	await expect(page.getByLabel('Epochs', { exact: true })).toHaveValue('2');
	await page.getByRole('button', { name: 'Presets', exact: true }).click();
	await page.getByRole('button', { name: 'CPU draft verification', exact: true }).click();
	await expect(page.getByLabel('Epochs', { exact: true })).toHaveValue('1');
	await expect(page.getByLabel('Warmup steps', { exact: true })).toHaveValue('0');
	await expect(page.getByLabel('Gradient Checkpointing', { exact: true })).not.toBeChecked();
	await page.screenshot({
		path: info.outputPath('real-training-restored-recipe.png'),
		fullPage: true,
		animations: 'disabled'
	});
	const responsePromise = page.waitForResponse(
		(response) =>
			response.url().includes('/v1/fine-tuning/jobs') && response.request().method() === 'POST'
	);
	await page.getByRole('button', { name: 'Start Training', exact: true }).click();
	const response = await responsePromise;
	const request = response.request().postDataJSON();
	await writeFile(
		info.outputPath('actual-training-request.json'),
		JSON.stringify(request, null, 2)
	);
	await info.attach('actual-training-request.json', {
		body: JSON.stringify(request, null, 2),
		contentType: 'application/json'
	});
	expect(response.status()).toBe(202);
	const job = await response.json();
	expect(request.training_data).toBe(text);
	expect(request.hyperparameters).toMatchObject({
		n_epochs: 1,
		context_length: 256,
		lora_rank: 1,
		lora_alpha: 1,
		validation_split: 0,
		warmup_steps: 0,
		ubatch_size: 256,
		gradient_checkpointing: false,
		auto_lr: false
	});
	expect(request.hyperparameters).not.toHaveProperty('learning_rate_decay_epochs');
	let final: any;
	await expect
		.poll(
			async () => {
				const status = await page.request.get(`/v1/fine-tuning/jobs/${job.id}`);
				expect(status.ok()).toBe(true);
				final = await status.json();
				return ['completed', 'failed', 'cancelled'].includes(final.status)
					? final.status
					: 'running';
			},
			{ timeout: 150_000, intervals: [1000] }
		)
		.toBe('completed');
	await writeFile(
		info.outputPath('actual-training-completed.json'),
		JSON.stringify(final, null, 2)
	);
	await info.attach('actual-training-completed.json', {
		body: JSON.stringify(final, null, 2),
		contentType: 'application/json'
	});
	expect(Number.isFinite(final.metrics.train_loss)).toBe(true);
	expect(final.progress.current_batch).toBe(final.progress.total_batches);
	expect(final.progress.total_batches).toBeGreaterThanOrEqual(2);
	expect(final.training_data).toBe(text);
	await expect(page.getByText(/^completed$/i).first()).toBeVisible();
	await page.getByText('Loss', { exact: true }).first().scrollIntoViewIfNeeded();
	await page.screenshot({
		path: info.outputPath('real-training-completed.png'),
		fullPage: true,
		animations: 'disabled'
	});
	expect(errors).toEqual([]);
});
