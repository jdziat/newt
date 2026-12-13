import { videoDraftStore } from '$lib/stores/video-draft.svelte';
import { emptyVideoDraft } from '$lib/services/video-draft';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { tick } from 'svelte';
import VideoGenerationForm from '$lib/components/app/video/VideoScreen/VideoGenerationForm.svelte';
import { videoStore } from '$lib/stores/video-generation.svelte';
import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
import type { VideoFrameConstraint } from '$lib/utils/video-frames';

// ---------------------------------------------------------------------------
// PHASE 2 AC 2, AC 6, AC 7, AC 8.
//
// P1-2: attaching an image DISABLED the prompt box -- but `prompt` is mandatory
//       on the endpoint that actually performs img2vid, so the only supported
//       request could not be built from this form.
// P1-6: every control needs an accessible name.
// P1-7: Generate stays enabled when the form cannot succeed, and the validation
//       message names no value the user can type ("LTX-2.5 accepts 361 frame
//       counts up to 2881" is a fact, not an instruction).
// P1-8: clicking Generate with no model selected silently started a job, letting
//       the server's auto-select load a 15.7 GB model nobody chose.
// F2:   `valid_up_to` contradicted `valid`, and THIS FORM rendered the wrong one.
// ---------------------------------------------------------------------------

const LTX2: VideoFrameConstraint = {
	min: 1,
	max: 2881,
	valid: [1, 9, 17, 25, 33],
	// DELIBERATELY WRONG, exactly as a pre-F2-fix server reported it: the
	// architecture ceiling, not the last enumerated count.
	valid_up_to: 2881,
	valid_at_steps: 30,
	recommended: 25,
	model_type: 'LTX-2.5'
};

const generate = vi.fn().mockResolvedValue({ created: 0, data: [{ b64_json: 'x' }] });
const fromImage = vi.fn();

vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: {
		getStatus: vi.fn(async () => ({
			is_generating: false,
			current_frame: 0,
			total_frames: 0,
			current_step: 0,
			total_steps: 0,
			progress: 0,
			eta_seconds: 0,
			model_loaded: true,
			native_size: '768x512',
			width: 768,
			height: 512,
			frames: LTX2
		})),
		getHistory: vi.fn(async () => null),
		loadModel: vi.fn(),
		generate: (...a: unknown[]) => generate(...a),
		fromImage: (...a: unknown[]) => fromImage(...a)
	}
}));

async function settle(times = 6): Promise<void> {
	for (let i = 0; i < times; i++) {
		await tick();
		await new Promise((r) => setTimeout(r, 0));
	}
}

function q<T extends HTMLElement>(c: HTMLElement, sel: string): T {
	const el = c.querySelector<T>(sel);
	if (!el) throw new Error(`not found: ${sel}`);
	return el;
}

function generateButton(c: HTMLElement): HTMLButtonElement {
	const btn = Array.from(c.querySelectorAll('button')).find((b) =>
		/Generate|Img2Vid/.test(b.textContent ?? '')
	);
	if (!btn) throw new Error('generate button not found');
	return btn as HTMLButtonElement;
}

async function type(el: HTMLTextAreaElement | HTMLInputElement, value: string) {
	el.value = value;
	el.dispatchEvent(new Event('input', { bubbles: true }));
	await settle(3);
}

const MODEL = {
	id: 'ltx2.gguf',
	path: '/m/ltx2.gguf',
	name: 'ltx2',
	architecture: 'ltx2',
	category: 'video',
	quantization: 'Q8_0',
	size_bytes: 1
} as unknown as (typeof diffusionModelsStore)['loadedVideoModel'];

beforeEach(async () => {
	videoDraftStore.draft = emptyVideoDraft();
	videoDraftStore.ready = true;
	generate.mockClear();
	fromImage.mockClear();
	videoStore.frameConstraint = null;
	videoStore.nativeSize = null;
	diffusionModelsStore.loadedVideoModel = MODEL;
	diffusionModelsStore.modelLoading = false;
});

describe('AC 8 — Generate does not fire without a model', () => {
	it('is disabled, and clicking it issues no request', async () => {
		diffusionModelsStore.loadedVideoModel = null;
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		await type(q<HTMLTextAreaElement>(c, '#vid-prompt'), 'a paper boat');

		const btn = generateButton(c);
		expect(btn.disabled).toBe(true);

		btn.click();
		await settle();
		expect(
			generate,
			'a click with no model selected started a job, implicitly loading a model nobody chose'
		).not.toHaveBeenCalled();
	});

	it('names the sidebar as the thing to do about it', async () => {
		diffusionModelsStore.loadedVideoModel = null;
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		const reason = q(c, '[data-testid="generate-blocked-reason"]').textContent ?? '';
		expect(reason).toMatch(/select a video model/i);
		expect(reason).toMatch(/sidebar/i);
	});
});

describe('AC 7 — Generate is disabled with a reason naming a value the user can type', () => {
	it('blocks an empty prompt and says which field', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		expect(generateButton(c).disabled).toBe(true);
		expect(q(c, '[data-testid="generate-blocked-reason"]').textContent).toMatch(/prompt/i);
	});

	it('names an ACCEPTED frame count, not merely the rejected one', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;
		await type(q<HTMLTextAreaElement>(c, '#vid-prompt'), 'a paper boat');

		// Force an invalid count past the input's own snapping.
		videoStore.frameConstraint = { ...LTX2, valid: [1, 9, 17, 25, 33] };
		await settle();

		// The hint line must state the real ceiling and how the list was costed.
		const hint = c.querySelector('[data-testid="frames-hint"]');
		expect(hint).toBeTruthy();
		const text = hint!.textContent ?? '';
		// F2: read from `valid`, NOT from `valid_up_to` -- which this fixture sets
		// to the contradictory 2881 that a pre-fix server reported.
		expect(text).toContain('33');
		expect(
			text,
			'the hint rendered valid_up_to, so the user is promised a count the server refuses'
		).not.toContain('2881');
		expect(text).toContain('30 steps');
	});

	it('unblocks once the form can succeed', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		await type(q<HTMLTextAreaElement>(c, '#vid-prompt'), 'a paper boat');
		expect(generateButton(c).disabled).toBe(false);
		expect(c.querySelector('[data-testid="generate-blocked-reason"]')).toBeNull();
	});

	it('blocks an out-of-range step count with the range', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		await type(q<HTMLTextAreaElement>(c, '#vid-prompt'), 'a paper boat');
		await type(q<HTMLInputElement>(c, '#vid-steps'), '9999');

		expect(generateButton(c).disabled).toBe(true);
		expect(q(c, '[data-testid="generate-blocked-reason"]').textContent).toContain('150');
	});
});

describe('AC 2 — the prompt box stays enabled with an image attached', () => {
	it('is not disabled, because prompt is mandatory on the working endpoint', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		const prompt = q<HTMLTextAreaElement>(c, '#vid-prompt');
		expect(prompt.disabled, 'attaching an image disabled the one field the endpoint requires').toBe(
			false
		);
	});

	it('blocks submission with an empty prompt in a sentence naming the prompt', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		const reason = q(c, '[data-testid="generate-blocked-reason"]').textContent ?? '';
		expect(reason).toMatch(/prompt/i);
		// Rejected: letting the server's `'prompt' is required` 400 be what the
		// user meets.
		expect(reason).not.toContain("'prompt' is required");
	});
});

describe('AC 6 — every control on the form has an accessible name', () => {
	it('leaves no unnamed input or button', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		const named = (el: Element): boolean => {
			if (el.getAttribute('aria-label')?.trim()) return true;
			if (el.getAttribute('aria-labelledby')?.trim()) return true;
			if ((el.textContent ?? '').trim().length > 0) return true;
			const id = el.getAttribute('id');
			if (id && c.querySelector(`label[for="${id}"]`)) return true;
			return false;
		};

		const unnamed = Array.from(c.querySelectorAll('input, button, textarea, select')).filter(
			(el) => !named(el)
		);

		expect(
			unnamed.map((e) => e.outerHTML.slice(0, 120)),
			'the audit found 3/6 form inputs and 2/14 buttons on this page with no accessible name'
		).toEqual([]);
	});
});

describe('P1-4 — size is a read-out, not a picker', () => {
	it('shows the resolution the server says it renders at', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		expect(q(c, '[data-testid="video-size-readout"]').textContent?.trim()).toBe('768x512');
	});

	it('offers no size dropdown, because the server discards the choice', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		const sizeOptions = Array.from(c.querySelectorAll('button, [role="option"]')).filter((el) =>
			/^\s*(256|512|768|1024)\s*[x×]/.test(el.textContent ?? '')
		);
		expect(
			sizeOptions.map((e) => e.textContent),
			'a picker whose value the server throws away is what let the result card ' +
				'assert a size the artifact did not have'
		).toEqual([]);
	});

	it('sends no `size` on a text-only generate', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		await type(q<HTMLTextAreaElement>(c, '#vid-prompt'), 'a paper boat');
		generateButton(c).click();
		await settle();

		expect(generate).toHaveBeenCalledTimes(1);
		const body = generate.mock.calls[0][0] as Record<string, unknown>;
		expect(Object.prototype.hasOwnProperty.call(body, 'size')).toBe(false);
		expect(fromImage).not.toHaveBeenCalled();
	});

	it('shows the seconds read-out beside the frame stepper', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		// frames/fps, per the plan's §4.2 call: frames stays the unit of truth
		// and seconds ships as a derived read-out beside it.
		expect(q(c, '[data-testid="frames-seconds"]').textContent).toMatch(/\d+\.\d+s/);
	});
});

describe('F12 — the image whitelist and the preview MIME agree', () => {
	async function attach(c: HTMLElement, type: string, name = 'f') {
		const input = c.querySelector<HTMLInputElement>(
			'input[aria-label="Choose an image to animate"]'
		)!;
		const file = new File([new Uint8Array([1, 2, 3])], name, { type });
		const dt = new DataTransfer();
		dt.items.add(file);
		Object.defineProperty(input, 'files', { value: dt.files, configurable: true });
		input.dispatchEvent(new Event('change', { bubbles: true }));
		await settle(8);
	}

	it('previews with the file’s REAL mime, not a hardcoded image/png', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		await attach(c, 'image/jpeg', 'photo.jpg');

		const img = c.querySelector<HTMLImageElement>('[data-testid="source-image-preview"]');
		expect(img, 'no preview rendered for a JPEG').toBeTruthy();
		// Browsers sniff, so a mislabelled JPEG still renders -- but the label was
		// a lie, and it is the same hardcoded string that broke SVG outright.
		expect(img!.getAttribute('src')).toContain('data:image/jpeg;base64,');
		expect(img!.getAttribute('src')).not.toContain('data:image/png');
	});

	it('refuses SVG up front, naming why, instead of a silently broken thumbnail', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const c = screen.container as HTMLElement;

		await attach(c, 'image/svg+xml', 'drawing.svg');

		// `startsWith('image/')` admitted this; the server cannot rasterize it, so
		// the user got a broken preview here and a 400 minutes later.
		expect(c.querySelector('[data-testid="source-image-preview"]')).toBeNull();
		const err = c.querySelector('[data-testid="source-image-error"]');
		expect(err, 'SVG was accepted silently').toBeTruthy();
		expect(err!.textContent).toMatch(/svg/i);
		expect(err!.textContent).toMatch(/PNG, JPEG, WebP or BMP/);
	});

	it('accepts the raster formats the server can actually decode', async () => {
		for (const type of ['image/png', 'image/webp']) {
			videoDraftStore.draft = emptyVideoDraft();
			const screen = render(VideoGenerationForm);
			await settle();
			const c = screen.container as HTMLElement;
			await attach(c, type, `f.${type.split('/')[1]}`);
			expect(
				c
					.querySelector<HTMLImageElement>('[data-testid="source-image-preview"]')
					?.getAttribute('src')
			).toContain(`data:${type};base64,`);
			screen.unmount();
		}
	});
});
