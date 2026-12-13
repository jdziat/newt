import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import ImageGenerationForm from '$lib/components/app/image/ImageScreen/ImageGenerationForm.svelte';
import { diffusionModelsStore as models } from '$lib/stores/diffusion-models.svelte';
import { generationLimits } from '$lib/stores/generation-limits.svelte';
import { imageStore } from '$lib/stores/image-generation.svelte';
import { generationPrefill } from '$lib/stores/generation-prefill.svelte';
import type { DiffusionModelInfo } from '$lib/types';

// Below the floor an in-context adapter stops EDITING the supplied reference and
// copies it verbatim. Measured (krea2-turbo-q4_0 +
// krea2-identity-edit-r128, one 512x896 reference, seed 42, 10 steps, 1024x1024):
// at 1.0 and 0.7 the caption's red scarf and falling snow both rendered over a
// reference whose scarf is teal on flat grey; at 0.4 and 0.2 the reference came
// back pasted verbatim. A user whose reaction to "the reference dominates" is to
// drag the strength DOWN makes it strictly worse -- so the control must not go
// there.

const base: DiffusionModelInfo = {
	id: 'krea2.gguf',
	path: '/models/krea2.gguf',
	architecture: 'krea2',
	quantization: 'Q8_0',
	size_bytes: 1,
	category: 'image',
	status: 'loaded',
	capabilities: { txt2img: true, edit: false, max_reference_images: 0, lora: true }
};

// Verbatim from diffusion_model_info::lora_guidance() in
// tools/server/server-diffusion-models.h -- the server owns this wording.
const IN_CONTEXT_GUIDANCE =
	'In-context adapter: it EDITS a reference image you supply, so send it to ' +
	"/v1/images/edits with 'images'. Use scale 0.7 to 1.0 (1.0 is the default); " +
	'below about 0.6 the reference is copied verbatim instead of edited.';
const STYLE_GUIDANCE =
	"Style adapter: merged into the model's weights, it changes every render and " +
	'takes no reference image. No strength sweep has been measured for it on this ' +
	'server, so no range is recommended; 1.0 is the default.';

const identityRow: DiffusionModelInfo = {
	...base,
	id: 'krea2-identity-edit-r128.gguf',
	path: '/models/krea2-identity-edit-r128.gguf',
	category: 'lora',
	lora_compatible: true,
	lora_in_context: true,
	lora_guidance: IN_CONTEXT_GUIDANCE,
	lora_min_scale: 0.6
};

const styleRow: DiffusionModelInfo = {
	...base,
	id: 'krea2-lora-retroanime.gguf',
	path: '/models/krea2-lora-retroanime.gguf',
	category: 'lora',
	lora_compatible: true,
	lora_in_context: false,
	lora_guidance: STYLE_GUIDANCE
};

const slider = () => document.querySelector('#img-lora-scale') as HTMLInputElement;

beforeEach(() => {
	generationPrefill.clear();
	models.loadedImageModel = base;
	models.allModels = [base, identityRow, styleRow];
	models.modelLoading = false;
	models.error = null;
	vi.spyOn(generationLimits, 'refresh').mockResolvedValue(undefined);
	vi.spyOn(imageStore, 'generate').mockResolvedValue(null);
	vi.spyOn(imageStore, 'generateWithReferences').mockResolvedValue(undefined);
});

afterEach(() => {
	vi.restoreAllMocks();
	models.allModels = [];
	models.loadedImageModel = null;
	generationPrefill.clear();
});

// The picker appends a suffix to an in-context row ("— reference images"), so
// the option is matched by the label the component actually renders.
async function pick(row: DiffusionModelInfo) {
	await page.getByRole('button', { name: 'LoRA adapter', exact: true }).click();
	const label = row.lora_in_context ? `${row.id} — reference images` : row.id;
	await page.getByRole('option', { name: label, exact: true }).click();
}

it('clamps the strength slider to the server-published in-context floor', async () => {
	render(ImageGenerationForm);
	await pick(identityRow);

	// The floor is the CONTROL's minimum, so the degenerate range cannot be
	// reached by dragging -- not merely warned about after the render.
	expect(slider().min).toBe('0.6');

	// And the bound value is lifted too: a number below the control's own
	// minimum would be a slider showing a position it cannot represent.
	slider().value = '0.2';
	slider().dispatchEvent(new Event('input', { bubbles: true }));
	await expect.poll(() => Number(slider().value)).toBeGreaterThanOrEqual(0.6);
});

it('leaves a style adapter free to go below 0.6, having no measured floor', async () => {
	render(ImageGenerationForm);
	await pick(styleRow);

	// The floor belongs to the adapter that was measured, not to every LoRA.
	// Publishing it for a style adapter would invent a limit nothing supports.
	expect(slider().min).toBe('0');
});

it("shows the server's own guidance sentence for the selected adapter", async () => {
	render(ImageGenerationForm);
	await pick(identityRow);
	await expect
		.element(page.getByTestId('img-lora-guidance'))
		.toHaveTextContent('below about 0.6 the reference is copied verbatim');

	await pick(styleRow);
	// The style sentence must ADMIT it has no measured range rather than quietly
	// reusing the in-context numbers.
	await expect
		.element(page.getByTestId('img-lora-guidance'))
		.toHaveTextContent('No strength sweep has been measured');
});
