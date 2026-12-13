import { beforeEach, afterEach, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import TrainingJobForm from '$lib/components/app/training/TrainingJobForm.svelte';
import { trainingStore } from '$lib/stores/training.svelte';
import { TrainingService } from '$lib/services/training';
import {
	emptyTextTrainingDraft,
	readTextTrainingDraft,
	writeTextTrainingDraft,
	TEXT_TRAINING_DRAFT_KEY
} from '$lib/services/text-training-draft';

beforeEach(() => {
	localStorage.removeItem(TEXT_TRAINING_DRAFT_KEY);
	trainingStore.disconnect();
	trainingStore.jobs = [];
	trainingStore.loading = false;
});
afterEach(() => {
	vi.restoreAllMocks();
	localStorage.removeItem(TEXT_TRAINING_DRAFT_KEY);
});

it('restores unsubmitted sources/settings after remount and New draft clears both sources', async () => {
	let screen = render(TrainingJobForm);
	await page.getByLabelText('Training file path', { exact: true }).fill('/server/draft.txt');
	await page.getByRole('button', { name: 'Paste Text', exact: true }).click();
	await page.getByLabelText('Training text', { exact: true }).fill('preserve trailing newline\n');
	await page.getByLabelText('Epochs', { exact: true }).fill('4');
	await page.getByLabelText('LoRA Fine-Tuning', { exact: true }).click();
	await page.getByRole('button', { name: 'Advanced Options', exact: true }).click();
	await page.getByLabelText('Warmup steps', { exact: true }).fill('0');
	await vi.waitFor(() => expect(readTextTrainingDraft(localStorage)?.warmupSteps).toBe(0));
	await screen.unmount();
	screen = render(TrainingJobForm);
	await expect
		.element(page.getByLabelText('Training text', { exact: true }))
		.toHaveValue('preserve trailing newline\n');
	await expect.element(page.getByLabelText('Epochs', { exact: true })).toHaveValue(4);
	await expect.element(page.getByLabelText('LoRA Fine-Tuning', { exact: true })).not.toBeChecked();
	await expect.element(page.getByLabelText('Warmup steps', { exact: true })).toHaveValue(0);
	await page.getByRole('button', { name: 'File Path', exact: true }).click();
	await expect
		.element(page.getByLabelText('Training file path', { exact: true }))
		.toHaveValue('/server/draft.txt');
	await page.getByRole('button', { name: 'New training draft', exact: true }).click();
	await expect.element(page.getByLabelText('Training file path', { exact: true })).toHaveValue('');
	await expect
		.element(page.getByRole('button', { name: 'Start Training', exact: true }))
		.toBeDisabled();
	await page.getByRole('button', { name: 'Paste Text', exact: true }).click();
	await expect.element(page.getByLabelText('Training text', { exact: true })).toHaveValue('');
});

it('preserves restored model and explicit zero/false submission semantics', async () => {
	writeTextTrainingDraft(localStorage, {
		...emptyTextTrainingDraft(),
		model: 'chosen.gguf',
		dataMode: 'text',
		dataText: 'training source',
		repeatedParams: {
			chunk_tokens: 0,
			ubatch_size: 0,
			flash_attn: -1,
			packing: false,
			stride: 0,
			save_path: '',
			lr_min: 0,
			lr_decay_epochs: 0
		}
	});
	const create = vi
		.spyOn(TrainingService, 'createJob')
		.mockRejectedValue(new Error('Fixture rejects submission'));
	render(TrainingJobForm);
	await page.getByRole('button', { name: 'Start Training', exact: true }).click();
	expect(create).toHaveBeenCalledWith(
		expect.objectContaining({
			model: 'chosen.gguf',
			data_text: 'training source',
			chunk_tokens: 0,
			ubatch_size: 0,
			flash_attn: -1,
			packing: false,
			stride: 0,
			save_path: '',
			lr_min: 0,
			lr_decay_epochs: 0
		})
	);
	await expect
		.element(page.getByLabelText('Training text', { exact: true }))
		.toHaveValue('training source');
});

it('keeps edits usable and warns when storage cannot save the draft', async () => {
	const original = Storage.prototype.setItem;
	vi.spyOn(Storage.prototype, 'setItem').mockImplementation(function (this: Storage, key, value) {
		if (key === TEXT_TRAINING_DRAFT_KEY) throw new DOMException('Full', 'QuotaExceededError');
		return original.call(this, key, value);
	});
	render(TrainingJobForm);
	await page.getByRole('button', { name: 'Paste Text', exact: true }).click();
	await page.getByLabelText('Training text', { exact: true }).fill('still present');
	await expect.element(page.getByRole('status')).toHaveTextContent('Draft could not be saved');
	await expect
		.element(page.getByLabelText('Training text', { exact: true }))
		.toHaveValue('still present');
	await expect
		.element(page.getByRole('button', { name: 'Start Training', exact: true }))
		.toBeEnabled();
});

it('saves actual settings as a reusable preset and reapplies zeros without changing the source', async () => {
	render(TrainingJobForm);
	await page.getByRole('button', { name: 'Paste Text', exact: true }).click();
	await page.getByLabelText('Training text', { exact: true }).fill('private draft source');
	await page.getByLabelText('Epochs', { exact: true }).fill('6');
	await page.getByLabelText('LoRA Fine-Tuning', { exact: true }).click();
	await page.getByRole('button', { name: 'Advanced Options', exact: true }).click();
	await page.getByLabelText('Warmup steps', { exact: true }).fill('0');
	await page.getByLabelText('Max gradient norm', { exact: true }).fill('0');
	await page.getByRole('button', { name: 'Presets', exact: true }).click();
	await page.getByRole('button', { name: /Save Current as Preset/ }).click();
	await page.getByLabelText('Preset name', { exact: true }).fill('Recovery recipe');
	await page.getByRole('button', { name: 'Save preset', exact: true }).click();
	const preset = JSON.parse(localStorage.getItem('Newt.trainingPresets')!).find(
		(p: { name: string }) => p.name === 'Recovery recipe'
	);
	expect(preset.params).toMatchObject({
		epochs: 6,
		use_lora: false,
		warmup_steps: 0,
		max_grad_norm: 0
	});
	expect(preset.params).not.toHaveProperty('lr_decay_epochs');
	expect(preset.params).not.toHaveProperty('flash_attn');
	for (const key of ['model', 'data_path', 'data_text', 'save_path'])
		expect(preset.params).not.toHaveProperty(key);
	await page.getByRole('button', { name: 'New training draft', exact: true }).click();
	await page.getByLabelText('Training file path', { exact: true }).fill('/new/source.txt');
	await page.getByRole('button', { name: 'Presets', exact: true }).click();
	await page.getByRole('button', { name: 'Recovery recipe', exact: true }).click();
	await expect.element(page.getByLabelText('Epochs', { exact: true })).toHaveValue(6);
	await expect.element(page.getByLabelText('LoRA Fine-Tuning', { exact: true })).not.toBeChecked();
	await expect
		.element(page.getByLabelText('Training file path', { exact: true }))
		.toHaveValue('/new/source.txt');
	await page.getByRole('button', { name: 'Advanced Options', exact: true }).click();
	await expect.element(page.getByLabelText('Warmup steps', { exact: true })).toHaveValue(0);
	await expect.element(page.getByLabelText('Max gradient norm', { exact: true })).toHaveValue(0);
});
