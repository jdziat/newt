import { expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import '../../src/app.css';
import ImageGenerationForm from '$lib/components/app/image/ImageScreen/ImageGenerationForm.svelte';
import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
import { generationLimits } from '$lib/stores/generation-limits.svelte';
import { imageStore } from '$lib/stores/image-generation.svelte';

it('shows selected tile sizes and submits numbers, with Off omitting tiling', async () => {
	await page.viewport(1024, 768);
	const refresh = vi.spyOn(generationLimits, 'refresh').mockResolvedValue(undefined);
	const generate = vi.spyOn(imageStore, 'generate').mockResolvedValue(null);
	diffusionModelsStore.loadedImageModel = {
		id: 'base.gguf',
		path: '/models/base.gguf',
		architecture: 'sd15',
		quantization: 'F16',
		size_bytes: 1,
		category: 'image',
		status: 'loaded',
		capabilities: { txt2img: true, edit: false, max_reference_images: 0, lora: true }
	};
	try {
		render(ImageGenerationForm);
		await page
			.getByPlaceholder('Describe the image you want to generate...')
			.fill('A small test image');
		await page.getByRole('button', { name: 'Show advanced settings', exact: true }).click();
		await page.getByRole('button', { name: 'Denoise tiling', exact: true }).click();
		await page.getByRole('option', { name: '512px', exact: true }).click();
		await expect
			.element(page.getByRole('button', { name: 'Denoise tiling', exact: true }))
			.toHaveTextContent('512px');
		await new Promise((resolve) => setTimeout(resolve, 150));
		await page.screenshot({ path: '/tmp/image-denoise-tiling-selected.png' });
		await page.getByRole('button', { name: 'Generate', exact: true }).click();
		expect(generate).toHaveBeenLastCalledWith(expect.objectContaining({ denoise_tile_size: 512 }));
		await page.getByRole('button', { name: 'Denoise tiling', exact: true }).click();
		await page.getByRole('option', { name: 'Off', exact: true }).click();
		await expect
			.element(page.getByRole('button', { name: 'Denoise tiling', exact: true }))
			.toHaveTextContent('Off');
		await page.getByRole('button', { name: 'Generate', exact: true }).click();
		expect(generate).toHaveBeenLastCalledWith(
			expect.objectContaining({ denoise_tile_size: undefined })
		);
	} finally {
		refresh.mockRestore();
		generate.mockRestore();
	}
});
