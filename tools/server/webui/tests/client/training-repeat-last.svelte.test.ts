import { TEXT_TRAINING_DRAFT_KEY } from '$lib/services/text-training-draft';
import { beforeEach, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import TrainingJobMonitor from '$lib/components/app/training/TrainingJobMonitor.svelte';
import TrainingJobForm from '$lib/components/app/training/TrainingJobForm.svelte';
import { trainingStore } from '$lib/stores/training.svelte';
import { TrainingService } from '$lib/services/training';
import type { TrainingJobParams, TrainingJob } from '$lib/types/training';
const complete: TrainingJobParams = {
	model: 'prior-model.gguf',
	data_path: '/datasets/previous.txt',
	epochs: 7,
	learning_rate: 0.002,
	optimizer: 'sgd',
	batch_size: 8,
	context_length: 2048,
	use_lora: false,
	lora_rank: 4,
	lora_alpha: 8,
	validation_split: 0,
	weight_decay: 0,
	gradient_checkpointing: false,
	warmup_steps: 0,
	auto_lr: false,
	early_stopping_patience: 0,
	max_grad_norm: 0,
	chunk_tokens: 4096,
	ubatch_size: 2,
	flash_attn: 0,
	packing: false,
	stride: 256,
	save_path: '/output/repeated.gguf',
	lr_min: 0.00001,
	lr_decay_epochs: 3
};
const create = vi.spyOn(TrainingService, 'createJob');
function history(params: Partial<TrainingJobParams>) {
	trainingStore.jobs = [{ id: 'prior', status: 'completed', created_at: 1, params } as TrainingJob];
}
beforeEach(() => {
	localStorage.removeItem(TEXT_TRAINING_DRAFT_KEY);
	trainingStore.disconnect();
	trainingStore.jobs = [];
	trainingStore.loading = false;
	create.mockReset().mockImplementation(async (params) => ({
		id: 'captured',
		status: 'queued',
		created_at: 2,
		params
	}));
});
it('restores every supported field from history through repeat and submit', async () => {
	history(complete);
	render(TrainingJobForm);
	await page.getByRole('button', { name: 'Repeat Last' }).click();
	await expect
		.element(page.getByPlaceholder('/path/to/training-data.txt'))
		.toHaveValue(complete.data_path!);
	await page.getByRole('button', { name: 'Start Training', exact: true }).click();
	expect(create).toHaveBeenCalledExactlyOnceWith(complete);
});
it('switches to pasted data and preserves optional explicit zeros and false', async () => {
	const params = {
		...complete,
		data_path: undefined,
		data_text: 'exact training text\n',
		chunk_tokens: 0,
		ubatch_size: 0,
		stride: 0,
		save_path: '',
		lr_min: 0,
		lr_decay_epochs: 0,
		flash_attn: -1
	};
	delete params.data_path;
	history(params);
	render(TrainingJobForm);
	await page.getByPlaceholder('/path/to/training-data.txt').fill('/unrelated/draft.txt');
	await page.getByRole('button', { name: 'Repeat Last' }).click();
	await expect
		.element(page.getByPlaceholder('Paste training text here...'))
		.toHaveValue(params.data_text);
	await page.getByRole('button', { name: 'Start Training', exact: true }).click();
	expect(create).toHaveBeenCalledExactlyOnceWith(params);
});
it('resets missing legacy fields to defaults rather than retaining a previous draft', async () => {
	history(complete);
	render(TrainingJobForm);
	await page.getByRole('button', { name: 'Repeat Last' }).click();
	history({ data_text: 'legacy text' });
	await page.getByRole('button', { name: 'Repeat Last' }).click();
	await page.getByRole('button', { name: 'Start Training', exact: true }).click();
	expect(create).toHaveBeenCalledExactlyOnceWith({
		model: '',
		data_text: 'legacy text',
		epochs: 1,
		learning_rate: 1e-5,
		optimizer: 'adamw',
		batch_size: 1,
		context_length: 512,
		use_lora: true,
		lora_rank: 16,
		lora_alpha: 32,
		validation_split: 0.05,
		weight_decay: 0.01,
		gradient_checkpointing: true,
		warmup_steps: 10,
		auto_lr: false,
		early_stopping_patience: 0,
		max_grad_norm: 1
	});
});
it('clears old data when history lacks a data source and prevents accidental submission', async () => {
	history({ epochs: 3 });
	render(TrainingJobForm);
	await page.getByPlaceholder('/path/to/training-data.txt').fill('/unrelated/draft.txt');
	await page.getByRole('button', { name: 'Repeat Last' }).click();
	await expect.element(page.getByPlaceholder('/path/to/training-data.txt')).toHaveValue('');
	await expect
		.element(page.getByRole('button', { name: 'Start Training', exact: true }))
		.toBeDisabled();
	expect(create).not.toHaveBeenCalled();
});

it('shows an actionable backend failure in the active monitor', async () => {
	history(complete);
	trainingStore.jobs[0].status = 'failed';
	trainingStore.jobs[0].error =
		'Insufficient training data: got 12 tokens; need at least 385 for context_length=256.';
	trainingStore.activeJobId = 'prior';
	render(TrainingJobMonitor);
	await expect.element(page.getByRole('alert')).toHaveTextContent('Insufficient training data');
});
