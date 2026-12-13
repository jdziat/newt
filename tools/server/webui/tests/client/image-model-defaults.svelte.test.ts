import { beforeEach, afterEach, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import ImageGenerationForm from '$lib/components/app/image/ImageScreen/ImageGenerationForm.svelte';
import { diffusionModelsStore as models } from '$lib/stores/diffusion-models.svelte';
import { generationLimits } from '$lib/stores/generation-limits.svelte';
import { imageStore } from '$lib/stores/image-generation.svelte';
import { generationPrefill } from '$lib/stores/generation-prefill.svelte';
import { EVALUATION_KEY } from '$lib/services/diffusion-training';
import type { DiffusionModelInfo } from '$lib/types';
const model = (id: string, steps: number, cfg: number): DiffusionModelInfo => ({
	id,
	path: `/models/${id}`,
	architecture: 'krea2',
	quantization: 'Q8_0',
	size_bytes: 1,
	category: 'image',
	status: 'loaded',
	generation_defaults: { steps, cfg_scale: cfg },
	capabilities: { txt2img: true, edit: false, max_reference_images: 0, lora: true }
});
const stepsInput = () => page.getByRole('spinbutton', { name: 'Denoising steps', exact: true });
const cfgInput = () =>
	page.getByRole('spinbutton', { name: 'Classifier-free guidance scale', exact: true });
beforeEach(() => {
	generationPrefill.clear();
	sessionStorage.removeItem(EVALUATION_KEY);
	models.loadedImageModel = null;
	models.allModels = [];
	models.modelLoading = false;
	models.error = null;
	vi.spyOn(generationLimits, 'refresh').mockResolvedValue(undefined);
	vi.spyOn(imageStore, 'generate').mockResolvedValue(null);
});
afterEach(() => {
	vi.restoreAllMocks();
	generationPrefill.clear();
	sessionStorage.removeItem(EVALUATION_KEY);
});
it('uses server row defaults and updates only untouched fields across model changes', async () => {
	models.loadedImageModel = model('unrelated-name.gguf', 8, 1);
	render(ImageGenerationForm);
	await expect.element(stepsInput()).toHaveValue(8);
	await expect.element(cfgInput()).toHaveValue(1);
	await stepsInput().fill('10');
	models.loadedImageModel = model('second.gguf', 28, 5.5);
	await expect.element(stepsInput()).toHaveValue(10);
	await expect.element(cfgInput()).toHaveValue(5.5);
	await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill('test');
	await page.getByRole('button', { name: 'Generate', exact: true }).click();
	expect(imageStore.generate).toHaveBeenLastCalledWith(
		expect.objectContaining({ steps: 10, cfg_scale: 5.5 })
	);
});
it('keeps edits made while loading and does not apply old resident defaults', async () => {
	models.modelLoading = true;
	models.loadedImageModel = model('old.gguf', 28, 5.5);
	render(ImageGenerationForm);
	await expect.element(cfgInput()).toHaveValue(7);
	await cfgInput().fill('0');
	models.loadedImageModel = model('new.gguf', 8, 1);
	models.modelLoading = false;
	await expect.element(stepsInput()).toHaveValue(8);
	await expect.element(cfgInput()).toHaveValue(0);
});
it('restores and submits explicit history CFG zero sentinel', async () => {
	generationPrefill.set({
		type: 'image',
		prompt: 'history',
		negativePrompt: '',
		size: '768x1376',
		steps: 10,
		cfgScale: 0,
		seed: 2468,
		seedKnown: true,
		frames: null,
		fps: null,
		denoiseTileSize: 0,
		imageConditioned: false,
		sourceId: 'history-zero'
	});
	models.loadedImageModel = model('model.gguf', 8, 1);
	render(ImageGenerationForm);
	await expect.element(stepsInput()).toHaveValue(10);
	await expect.element(cfgInput()).toHaveValue(0);
	await page.getByRole('button', { name: 'Generate', exact: true }).click();
	expect(imageStore.generate).toHaveBeenLastCalledWith(
		expect.objectContaining({ steps: 10, cfg_scale: 0, seed: 2468 })
	);
});
it('preserves evaluation identity and edits during asynchronous model load', async () => {
	const target = model('evaluation.gguf', 8, 1);
	const adapter = {
		...target,
		id: 'adapter.gguf',
		path: '/models/adapter.gguf',
		category: 'lora' as const,
		lora_compatible: true
	};
	models.allModels = [target, adapter];
	sessionStorage.setItem(
		EVALUATION_KEY,
		JSON.stringify({
			model: target.id,
			adapter: adapter.id,
			prompt: 'evaluation',
			seed: 9,
			strength: 0.6
		})
	);
	vi.spyOn(models, 'fetchModels').mockResolvedValue(undefined);
	let finish!: () => void;
	vi.spyOn(models, 'loadModel').mockImplementation(async () => {
		models.modelLoading = true;
		await new Promise<void>((resolve) => {
			finish = resolve;
		});
		models.loadedImageModel = target;
		models.modelLoading = false;
	});
	render(ImageGenerationForm);
	await vi.waitFor(() => expect(finish).toBeTypeOf('function'));
	await stepsInput().fill('10');
	await cfgInput().fill('0');
	finish();
	await expect
		.element(page.getByRole('textbox', { name: 'Prompt', exact: true }))
		.toHaveValue('evaluation');
	await expect.element(stepsInput()).toHaveValue(10);
	await expect.element(cfgInput()).toHaveValue(0);
	await page.getByRole('button', { name: 'Generate', exact: true }).click();
	expect(imageStore.generate).toHaveBeenLastCalledWith(
		expect.objectContaining({
			steps: 10,
			cfg_scale: 0,
			seed: 9,
			lora: { name: adapter.id, scale: 0.6 }
		})
	);
});

it.each(['load', 'unload'] as const)(
	'refetches after %s invalidates a pending registry response, with multiple waiters',
	async (operation) => {
		const { DiffusionModelsService } = await import('$lib/services/diffusion-models');
		const { VideoGenerationService } = await import('$lib/services/video-generation');
		const old = model('old-registry.gguf', 28, 5.5);
		const target = model('target-registry.gguf', 8, 1);
		models.loadedImageModel = old;
		models.allModels = [old, target];
		type Rows = { object: 'list'; data: DiffusionModelInfo[] };
		let finishOld!: (rows: Rows) => void, finishNew!: (rows: Rows) => void;
		const oldRequest = new Promise<Rows>((resolve) => {
			finishOld = resolve;
		});
		const newRequest = new Promise<Rows>((resolve) => {
			finishNew = resolve;
		});
		const expected: Rows = { object: 'list', data: operation === 'load' ? [target] : [] };
		const list = vi
			.spyOn(DiffusionModelsService, 'list')
			.mockImplementationOnce(() => oldRequest)
			.mockImplementationOnce(() => newRequest)
			.mockResolvedValue(expected);
		vi.spyOn(DiffusionModelsService, 'load').mockResolvedValue({ success: true });
		vi.spyOn(DiffusionModelsService, 'unload').mockResolvedValue({ success: true });
		vi.spyOn(DiffusionModelsService, 'status').mockResolvedValue({
			model_loaded: true,
			model_path: target.path,
			is_generating: false,
			is_loading: false
		});
		vi.spyOn(VideoGenerationService, 'getStatus').mockRejectedValue(new Error('No video runtime'));
		const first = models.fetchModels();
		const change = operation === 'load' ? models.loadModel(target.id) : models.unloadModel();
		const waiters = [models.fetchModels(), models.fetchModels()];
		finishOld({ object: 'list', data: [old] });
		await vi.waitFor(() => expect(list).toHaveBeenCalledTimes(2));
		expect(models.loading).toBe(true);
		finishNew(expected);
		await Promise.all([first, change, ...waiters]);
		expect(models.loadedImageModel?.id ?? null).toBe(operation === 'load' ? target.id : null);
		if (operation === 'load')
			expect(models.loadedImageModel?.generation_defaults).toEqual({ steps: 8, cfg_scale: 1 });
		expect(models.loading).toBe(false);
		expect(models.modelLoading).toBe(false);
		expect(models.error).toBeNull();
	}
);
