import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';

// ---------------------------------------------------------------------------
// PHASE 5, P2-11 -- "seed reuse / tweak-and-regenerate ... the iteration loop
// the design review called the product's missing heart".
//
// From any past generation, ONE action pre-fills the form with its exact
// settings, seed included, ready to modify. Before this there was no seam at
// all: both forms hold their own `$state` and accept no props, so nothing could
// reach them.
//
// THE BITE:
//   (a) Drop the seed from the prefill and the whole feature is "a prompt box
//       with history" -- the first assertion reads the seed input's value.
//   (b) Make the prefill persistent instead of consumed-once and the
//       remount assertion fails: a prefill that stays pending silently
//       overwrites an edit every time the form remounts.
//   (c) Prefill a video FRAME COUNT and the frames assertion fails. Frames is
//       the number that governs whether a request fits the graph pool, its
//       legal set is per-model, and a count carried over from a different model
//       is exactly the un-enumerated number P0-2 removed from this form.
//   (d) Prefill a random seed as the literal -1 and the "not reproducible"
//       assertion fails -- -1 in a seed box looks like a value.
// ---------------------------------------------------------------------------

vi.mock('$app/environment', () => ({ browser: true }));

vi.mock('$lib/services/image-generation', () => ({
	ImageGenerationService: {
		getStatus: vi.fn(async () => ({ is_generating: false }))
	},
	errorFromResponse: vi.fn()
}));

vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: {
		getStatus: vi.fn(async () => ({ is_generating: false, model_loaded: false })),
		getHistory: vi.fn(async () => []),
		loadModel: vi.fn(),
		generate: vi.fn()
	}
}));

vi.mock('$lib/db/generations', () => ({
	GenerationsDB: {
		getAll: vi.fn(async () => []),
		add: vi.fn(async () => {}),
		remove: vi.fn(async () => {}),
		clearAll: vi.fn(async () => {}),
		clearByType: vi.fn(async () => {})
	}
}));

const { generationPrefill } = await import('$lib/stores/generation-prefill.svelte');
import ImageGenerationForm from '$lib/components/app/image/ImageScreen/ImageGenerationForm.svelte';
import VideoGenerationForm from '$lib/components/app/video/VideoScreen/VideoGenerationForm.svelte';
import type { GenerationPrefill } from '$lib/utils/gallery';

const flush = () => new Promise((r) => setTimeout(r, 20));

function imagePrefill(over: Partial<GenerationPrefill> = {}): GenerationPrefill {
	return {
		type: 'image',
		prompt: 'a red barn at dusk',
		negativePrompt: 'blurry',
		size: '768x512',
		steps: 33,
		cfgScale: 4.5,
		seed: 4242,
		seedKnown: true,
		frames: null,
		fps: null,
		denoiseTileSize: 0,
		imageConditioned: false,
		sourceId: 'img-1',
		sourceModel: '/m/sd15.gguf',
		...over
	};
}

function value(container: Element, selector: string): string {
	const el = container.querySelector(selector) as HTMLInputElement | HTMLTextAreaElement | null;
	return el?.value ?? '';
}

beforeEach(() => {
	generationPrefill.clear();
});

describe('the prefill store', () => {
	it('routes an image prefill to the image form only', () => {
		generationPrefill.set(imagePrefill());
		expect(generationPrefill.has('image')).toBe(true);
		expect(generationPrefill.has('video')).toBe(false);
	});

	it('is CONSUMED as it is read', () => {
		// (b) A prefill that stayed pending would re-apply on every remount and
		// silently discard whatever the user typed after the first apply.
		generationPrefill.set(imagePrefill());
		expect(generationPrefill.take('image')).not.toBeNull();
		expect(generationPrefill.take('image')).toBeNull();
		expect(generationPrefill.has('image')).toBe(false);
	});

	it('SURVIVES A DOCUMENT RELOAD, because the navigation it performs is one', () => {
		// Measured in a real browser: setting `window.location.hash` from
		// `#/gallery` to `#/images` loads a NEW DOCUMENT, so an in-memory
		// hand-off is destroyed by the very navigation this feature makes. The
		// prefill is therefore in sessionStorage, and this asserts it is really
		// there rather than only in the module singleton.
		generationPrefill.set(imagePrefill({ seed: 555 }));
		const raw = sessionStorage.getItem('llama:prefill:image');
		expect(raw, 'a reload would lose an in-memory-only prefill').toBeTruthy();
		expect(JSON.parse(raw as string).seed).toBe(555);

		// And taking it clears the persisted copy, or the next reload re-applies it.
		generationPrefill.take('image');
		expect(sessionStorage.getItem('llama:prefill:image')).toBeNull();
	});

	it('drops a corrupt persisted entry instead of failing the form mount', () => {
		sessionStorage.setItem('llama:prefill:image', '{not json');
		expect(generationPrefill.take('image')).toBeNull();
		expect(sessionStorage.getItem('llama:prefill:image')).toBeNull();
	});

	it('holds an image and a video prefill independently', () => {
		generationPrefill.set(imagePrefill());
		generationPrefill.set(imagePrefill({ type: 'video' }));
		expect(generationPrefill.take('image')).not.toBeNull();
		expect(generationPrefill.take('video')).not.toBeNull();
	});
});

describe('ImageGenerationForm — tweak and regenerate', () => {
	it('pre-fills prompt, negative prompt, size, steps, cfg AND the seed', async () => {
		// (a) The seed is the point.
		generationPrefill.set(imagePrefill());
		const screen = render(ImageGenerationForm);
		await flush();

		expect(value(screen.container, '#img-prompt')).toBe('a red barn at dusk');
		expect(screen.container.textContent).toContain('4242');

		const numbers = Array.from(screen.container.querySelectorAll('input[type="number"]')).map(
			(i) => (i as HTMLInputElement).value
		);
		expect(numbers, 'the seed must reach an actual form control').toContain('4242');
		expect(numbers).toContain('33');
	});

	it('says where the settings came from and that the seed is reproducible', async () => {
		generationPrefill.set(imagePrefill({ seed: 987654 }));
		const screen = render(ImageGenerationForm);
		await flush();

		const note = screen.container.querySelector('[data-testid="image-prefill-note"]');
		expect(note).toBeTruthy();
		expect(note?.textContent).toContain('987654');
		expect(note?.getAttribute('role')).toBe('status');
	});

	it('says a random-seed render CANNOT be reproduced instead of prefilling -1', async () => {
		// (d)
		generationPrefill.set(imagePrefill({ seed: -1, seedKnown: false }));
		const screen = render(ImageGenerationForm);
		await flush();

		const note = screen.container.querySelector('[data-testid="image-prefill-note"]');
		expect(note?.textContent).toContain('cannot be reproduced exactly');
	});

	it('carries denoise tiling, which changes the render', async () => {
		// Phase-5 review finding 12.
		generationPrefill.set(imagePrefill({ denoiseTileSize: 512 }));
		const screen = render(ImageGenerationForm);
		await flush();

		// The tiling control renders its own value in its trigger.
		const trigger = screen.container.querySelector('#img-tiling');
		expect(
			trigger?.textContent?.trim(),
			'a prefill that drops tiling is not "the exact settings"'
		).toBe('512px');
	});

	it('shows no note at all when nothing was queued', async () => {
		const screen = render(ImageGenerationForm);
		await flush();
		expect(screen.container.querySelector('[data-testid="image-prefill-note"]')).toBeNull();
		expect(value(screen.container, '#img-prompt')).toBe('');
	});

	it('does not re-apply on a second mount', async () => {
		// (b) again, through the real component.
		generationPrefill.set(imagePrefill());
		const first = render(ImageGenerationForm);
		await flush();
		expect(value(first.container, '#img-prompt')).toBe('a red barn at dusk');

		const second = render(ImageGenerationForm);
		await flush();
		expect(value(second.container, '#img-prompt')).toBe('');
		expect(second.container.querySelector('[data-testid="image-prefill-note"]')).toBeNull();
	});

	it('ignores a video prefill', async () => {
		generationPrefill.set(imagePrefill({ type: 'video' }));
		const screen = render(ImageGenerationForm);
		await flush();
		expect(value(screen.container, '#img-prompt')).toBe('');
	});
});

describe('VideoGenerationForm — tweak and regenerate', () => {
	function videoPrefill(over: Partial<GenerationPrefill> = {}): GenerationPrefill {
		return imagePrefill({ type: 'video', frames: 25, fps: 24, size: '', ...over });
	}

	it('pre-fills prompt, steps, cfg, fps and the seed', async () => {
		generationPrefill.set(videoPrefill());
		const screen = render(VideoGenerationForm);
		await flush();

		expect(value(screen.container, '#vid-prompt')).toBe('a red barn at dusk');
		const numbers = Array.from(screen.container.querySelectorAll('input[type="number"]')).map(
			(i) => (i as HTMLInputElement).value
		);
		expect(numbers).toContain('4242');
		expect(numbers).toContain('24');
	});

	it('does NOT pre-fill the frame count, and says why', async () => {
		// (c) The whole reason this form stopped sending `frames ?? 16`.
		generationPrefill.set(videoPrefill({ frames: 25 }));
		const screen = render(VideoGenerationForm);
		await flush();

		const note = screen.container.querySelector('[data-testid="video-prefill-note"]');
		expect(note?.textContent).toContain('Frame count is not carried over');
		expect(note?.textContent).toContain('25');

		// No control anywhere is holding 25 as a frame count.
		const frameInput = screen.container.querySelector(
			'input[aria-label*="rame" i], input[id*="frame" i]'
		) as HTMLInputElement | null;
		expect(frameInput?.value ?? '').not.toBe('25');
	});

	it('SAYS the conditioning image is gone rather than silently dropping it', async () => {
		// Phase-5 review finding 9 (LOW-MED): `image_conditioned` is persisted,
		// the image itself is not, and reusing the seed of an img2vid render
		// without it produces a completely different clip. The data needed to
		// warn was already in the record; silence was the one wrong answer.
		generationPrefill.set(videoPrefill({ imageConditioned: true }));
		const screen = render(VideoGenerationForm);
		await flush();

		const note = screen.container.querySelector('[data-testid="video-prefill-note"]');
		expect(note?.textContent).toContain('conditioned on an uploaded image');
		expect(note?.textContent).toContain('re-attach');
	});

	it('says nothing about conditioning for a text-to-video render', async () => {
		generationPrefill.set(videoPrefill({ imageConditioned: false }));
		const screen = render(VideoGenerationForm);
		await flush();
		expect(
			screen.container.querySelector('[data-testid="video-prefill-note"]')?.textContent
		).not.toContain('uploaded image');
	});

	it('shows no note at all when nothing was queued', async () => {
		const screen = render(VideoGenerationForm);
		await flush();
		expect(screen.container.querySelector('[data-testid="video-prefill-note"]')).toBeNull();
	});
});
