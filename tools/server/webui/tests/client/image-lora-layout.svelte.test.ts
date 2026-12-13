import { expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import '../../src/app.css';
import ImageGenerationForm from '$lib/components/app/image/ImageScreen/ImageGenerationForm.svelte';
import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
import { generationLimits } from '$lib/stores/generation-limits.svelte';
import type { DiffusionModelInfo } from '$lib/types';

it('contains a long selected LoRA label and keeps strength controls accessible at390px', async () => {
	await page.viewport(390, 844);
	const refresh = vi.spyOn(generationLimits, 'refresh').mockResolvedValue(undefined);
	const adapter =
		'character-positioning-training-2026-09-11-checkpoint-00001568-identity-and-layout-rank16-adapter.gguf';
	const base: DiffusionModelInfo = {
		id: 'krea2.gguf',
		path: '/models/krea2.gguf',
		architecture: 'krea2',
		quantization: 'F16',
		size_bytes: 1,
		category: 'image',
		status: 'loaded',
		capabilities: { txt2img: true, edit: false, max_reference_images: 0, lora: true }
	};
	diffusionModelsStore.loadedImageModel = base;
	diffusionModelsStore.allModels = [
		base,
		{ ...base, id: adapter, path: `/models/${adapter}`, category: 'lora', lora_compatible: true }
	];
	try {
		const screen = render(ImageGenerationForm);
		await page.getByRole('button', { name: 'LoRA adapter', exact: true }).click();
		const option = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find(
			(item) => item.textContent?.trim() === adapter
		)!;
		expect(option.getBoundingClientRect().right).toBeLessThanOrEqual(390);
		expect(option.scrollWidth).toBeLessThanOrEqual(option.clientWidth);
		await page.getByRole('option', { name: adapter, exact: true }).click();
		const trigger = screen.container.querySelector('#img-lora') as HTMLElement;
		const label = trigger.querySelector('span') as HTMLElement;
		const slider = screen.container.querySelector('#img-lora-scale') as HTMLElement;
		const labelRect = label.getBoundingClientRect(),
			triggerRect = trigger.getBoundingClientRect(),
			sliderRect = slider.getBoundingClientRect();
		expect(trigger.title).toBe(adapter);
		expect(labelRect.right).toBeLessThan(triggerRect.right);
		expect(label.scrollWidth).toBeGreaterThan(label.clientWidth);
		expect(sliderRect.right).toBeLessThanOrEqual(390);
		expect(triggerRect.bottom <= sliderRect.top || triggerRect.right <= sliderRect.left).toBe(true);
		await new Promise((resolve) => setTimeout(resolve, 250));
		await page.screenshot({ path: '/tmp/image-lora-long-label-mobile.png' });
	} finally {
		refresh.mockRestore();
		diffusionModelsStore.allModels = [];
		diffusionModelsStore.loadedImageModel = null;
	}
});
