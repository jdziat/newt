import { videoDraftStore } from '$lib/stores/video-draft.svelte';
import { emptyVideoDraft } from '$lib/services/video-draft';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { tick } from 'svelte';
import VideoGenerationForm from '$lib/components/app/video/VideoScreen/VideoGenerationForm.svelte';
import { videoStore } from '$lib/stores/video-generation.svelte';
import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
import type { VideoFrameConstraint } from '$lib/utils/video-frames';

// The two constraints the server would report for two architectures with
// genuinely different frame rules.
const LTX2: VideoFrameConstraint = {
	min: 1,
	max: 128,
	valid: Array.from({ length: 16 }, (_, i) => 1 + i * 8), // 8*(F-1)+1
	recommended: 25,
	model_type: 'LTX-2.5'
};

const ANIMATEDIFF: VideoFrameConstraint = {
	min: 1,
	max: 128,
	valid: Array.from({ length: 128 }, (_, i) => i + 1), // no rule
	recommended: 16,
	model_type: 'AnimateDiff'
};

let served: VideoFrameConstraint = LTX2;
const generate = vi.fn().mockResolvedValue({ created: 0, data: [{ b64_json: 'x' }] });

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
			frames: served
		})),
		generate: (...args: unknown[]) => generate(...args),
		fromImage: (...args: unknown[]) => generate(...args)
	}
}));

async function settle(times = 6): Promise<void> {
	for (let i = 0; i < times; i++) {
		await tick();
		await new Promise((r) => setTimeout(r, 0));
	}
}

function framesInput(container: HTMLElement): HTMLInputElement {
	const el = container.querySelector<HTMLInputElement>('#vid-frames');
	if (!el) throw new Error('frames input not found');
	return el;
}

async function commit(input: HTMLInputElement, value: string): Promise<void> {
	input.value = value;
	input.dispatchEvent(new Event('input', { bubbles: true }));
	await settle(2);
	input.dispatchEvent(new Event('blur', { bubbles: true }));
	await settle();
}

describe('VideoGenerationForm frame control', () => {
	beforeEach(async () => {
		videoDraftStore.draft = emptyVideoDraft();
		videoDraftStore.ready = true;
		served = LTX2;
		generate.mockClear();
		videoStore.frameConstraint = null;
		diffusionModelsStore.loadedVideoModel = null;
	});

	it('defaults to the model recommendation, not a hardcoded 16', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const input = framesInput(screen.container as HTMLElement);
		expect(input.value).toBe('25');
		expect(input.value).not.toBe('16');
	});

	it('shows NO frame count and disabled controls while the server has enumerated none', async () => {
		// The audit's exact cold measurement -- except the value it showed was 1,
		// a number nothing had chosen. `deriveFrameCount`'s empty-list fallback
		// lands on min = 1, and because 1 is valid for every architecture, that
		// manufactured value then SURVIVED the model load and could never be
		// displaced by the model's own recommendation. Null shows as empty.
		served = { min: 1, max: 128, valid: [], recommended: null, model_type: null };
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;
		const input = framesInput(container);

		expect(input.disabled).toBe(true);
		expect(input.value, 'the UI invented a frame count out of the server saying nothing').toBe('');
		expect(input.value).not.toBe('1');
	});

	it('has all three frame controls ENABLED once the server names a constraint', async () => {
		// AC 5, and the exact measurement the audit recorded as broken:
		//   frames value = 1   disabled = true   (no model selected)
		//   +2s .. +40s        frames=1 disabled=true   (after selecting a model)
		//   plus disabled true   minus disabled true
		// A Frames control showing 1 with dead -/+ buttons and a greyed-out field
		// is what made every video the UI could produce one frame long.
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;

		const input = framesInput(container);
		const plus = container.querySelector<HTMLButtonElement>('[aria-label="More frames"]')!;
		const minus = container.querySelector<HTMLButtonElement>('[aria-label="Fewer frames"]')!;

		expect(input.disabled, 'the frames field is still greyed out').toBe(false);
		expect(plus.disabled, 'the "+" button is still dead').toBe(false);
		expect(minus.disabled, 'the "-" button is still dead').toBe(false);
		expect(Number(input.value), 'the control is still pinned at 1 frame').toBeGreaterThan(1);

		// And clicking "+" changes the displayed value.
		const before = input.value;
		plus.click();
		await settle(2);
		expect(framesInput(container).value).not.toBe(before);
	});

	it('offers only counts the selected model accepts when stepping', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;
		const plus = container.querySelector<HTMLButtonElement>('[aria-label="More frames"]');
		const minus = container.querySelector<HTMLButtonElement>('[aria-label="Fewer frames"]');
		expect(plus && minus).toBeTruthy();

		const up: number[] = [];
		for (let i = 0; i < 6; i++) {
			plus!.click();
			await settle(2);
			up.push(Number(framesInput(container).value));
		}
		const down: number[] = [];
		for (let i = 0; i < 10; i++) {
			minus!.click();
			await settle(2);
			down.push(Number(framesInput(container).value));
		}

		// Every value the stepper landed on is one the model accepts ...
		for (const v of [...up, ...down]) {
			expect(LTX2.valid.includes(v), `stepper offered ${v}, which LTX-2.5 rejects`).toBe(true);
		}
		// ... and it actually moved: a stepper that overshoots and gets pulled
		// back to where it started is not a stepper.
		expect(up, 'the "+" button did not advance through the valid counts').toEqual([
			33, 41, 49, 57, 65, 73
		]);
		expect(down[0]).toBe(65);
		expect(down[down.length - 1]).toBe(1);
	});

	it('snaps a typed-in invalid count on commit and says that it did', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;
		const input = framesInput(container);

		await commit(input, '16');

		expect(input.value).toBe('17');
		const notice = container.querySelector('[data-testid="frames-notice"]');
		expect(notice, 'the UI adjusted the value without saying so').toBeTruthy();
		expect(notice!.textContent).toContain('16');
		expect(notice!.textContent).toContain('17');
	});

	it('leaves a typed-in valid count alone and shows no adjustment notice', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;
		const input = framesInput(container);

		await commit(input, '33');

		expect(input.value).toBe('33');
		expect(container.querySelector('[data-testid="frames-notice"]')).toBeNull();
	});

	it('re-derives when the selected model changes to one with a different rule', async () => {
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;
		expect(framesInput(container).value).toBe('25');

		// Switch to AnimateDiff, whose rule and default are different.
		served = ANIMATEDIFF;
		diffusionModelsStore.loadedVideoModel = {
			id: 'animatediff.gguf',
			path: '/m/animatediff.gguf',
			architecture: 'animatediff',
			quantization: 'F16',
			size_bytes: 1,
			category: 'video',
			status: 'loaded'
		} as never;
		await settle(10);

		// 25 is valid for AnimateDiff too, so it is kept; then step to prove the
		// stepper now walks by 1 rather than by 8.
		const plus = container.querySelector<HTMLButtonElement>('[aria-label="More frames"]')!;
		plus.click();
		await settle(2);
		expect(framesInput(container).value).toBe('26');
		expect(ANIMATEDIFF.valid.includes(26)).toBe(true);
	});

	it('re-derives a value the new model refuses', async () => {
		// Start on AnimateDiff at its default of 16 ...
		served = ANIMATEDIFF;
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;
		expect(framesInput(container).value).toBe('16');

		// ... then switch to LTX-2.5, which refuses 16. This is the exact path
		// that produced the reported 400.
		served = LTX2;
		diffusionModelsStore.loadedVideoModel = {
			id: 'ltx2.gguf',
			path: '/m/ltx2.gguf',
			architecture: 'ltxv',
			quantization: 'Q4_K',
			size_bytes: 1,
			category: 'video',
			status: 'loaded'
		} as never;
		await settle(10);

		const value = Number(framesInput(container).value);
		expect(value).not.toBe(16);
		expect(LTX2.valid.includes(value), `carried over ${value}, which LTX-2.5 rejects`).toBe(true);
		expect(container.querySelector('[data-testid="frames-notice"]')).toBeTruthy();
	});

	it('never submits a frame count the selected model refuses', async () => {
		// A MODEL MUST BE SELECTED FOR GENERATE TO FIRE AT ALL (P1-8, Phase 2).
		// This test predates that gate and relied on the old behaviour, where a
		// click with no model selected silently started a job and let the server
		// auto-select -- implicitly loading a 15.7 GB model nobody chose. The
		// bite here is unchanged: whatever IS posted must be a count the model
		// accepts.
		diffusionModelsStore.loadedVideoModel = {
			id: 'ltx2.gguf',
			path: '/m/ltx2.gguf',
			name: 'ltx2',
			architecture: 'ltx2',
			category: 'video',
			quantization: 'Q8_0',
			size_bytes: 1
		} as unknown as (typeof diffusionModelsStore)['loadedVideoModel'];

		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;

		const prompt = container.querySelector<HTMLTextAreaElement>('#vid-prompt')!;
		prompt.value = 'a cat';
		prompt.dispatchEvent(new Event('input', { bubbles: true }));
		await settle(2);

		const input = framesInput(container);
		await commit(input, '16');

		const buttons = Array.from(container.querySelectorAll('button'));
		const generateBtn = buttons.find((b) => /generate/i.test(b.textContent ?? ''));
		expect(generateBtn).toBeTruthy();
		generateBtn!.click();
		await settle(10);

		expect(generate).toHaveBeenCalled();
		const posted = generate.mock.calls[0][0] as { frames: number };
		expect(
			LTX2.valid.includes(posted.frames),
			`posted ${posted.frames}, which LTX-2.5 rejects`
		).toBe(true);
	});
});

// ---------------------------------------------------------------------------
// PHASE 4, REVIEW FINDING 20 -- a loaded model that currently accepts no frame
// count must SAY SO, and must not let Generate through.
//
// Reachable since Phase 3: the server trims the enumerated list against live
// device memory at read time, and a busy shared GPU can trim it to nothing.
// Before this the form blanked the stepper and printed nothing, so the state
// was indistinguishable from a broken control -- and, because the "is this
// count valid" check is guarded on `framesKnown`, Generate stayed enabled and
// posted a request the server was certain to refuse.
//
// THE BITE: drop the notice and the first assertion fails; drop the
// blockingReason branch and the request goes out again.
// ---------------------------------------------------------------------------
describe('VideoGenerationForm — nothing currently fits (finding 20)', () => {
	const EMPTY_BUSY: VideoFrameConstraint = {
		min: 1,
		max: 128,
		valid: [],
		valid_up_to: 0,
		device_limited: true,
		recommended: null,
		model_type: 'Wan 2.1'
	};

	beforeEach(() => {
		videoDraftStore.draft = emptyVideoDraft();
		videoDraftStore.ready = true;
		generate.mockClear();
		videoStore.frameConstraint = null;
		diffusionModelsStore.loadedVideoModel = {
			id: 'wan.gguf',
			name: 'wan',
			quantization: 'Q8_0',
			size_bytes: 1
		} as unknown as (typeof diffusionModelsStore)['loadedVideoModel'];
	});

	it('explains the blank stepper instead of leaving it unexplained', async () => {
		served = EMPTY_BUSY;
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;

		const notice = container.querySelector('[data-testid="frames-unavailable"]');
		expect(notice, 'a blank, disabled frame control with no words next to it').toBeTruthy();
		expect(notice!.textContent).toContain('Wan 2.1');
		// Calm: a status, not an alert, and not styled as a failure.
		expect(notice!.getAttribute('role')).toBe('status');
		expect(notice!.className).not.toMatch(/red|destructive/);
		expect(notice!.textContent).not.toMatch(/fail|error/i);
	});

	it('does not submit a request that cannot succeed', async () => {
		served = EMPTY_BUSY;
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;

		const prompt = container.querySelector<HTMLTextAreaElement>('#vid-prompt')!;
		prompt.value = 'a cat';
		prompt.dispatchEvent(new Event('input', { bubbles: true }));
		await settle(2);

		const reason = container.querySelector('[data-testid="generate-blocked-reason"]');
		expect(reason, 'Generate offered no reason it could not run').toBeTruthy();

		const generateBtn = Array.from(container.querySelectorAll('button')).find((b) =>
			/generate/i.test(b.textContent ?? '')
		)!;
		expect(generateBtn.disabled).toBe(true);
		generateBtn.click();
		await settle(6);
		expect(generate).not.toHaveBeenCalled();
	});

	it('goes quiet again as soon as the device frees up', async () => {
		served = EMPTY_BUSY;
		const screen = render(VideoGenerationForm);
		await settle();
		const container = screen.container as HTMLElement;
		expect(container.querySelector('[data-testid="frames-unavailable"]')).toBeTruthy();

		// The next status poll finds room. The notice must not be sticky.
		videoStore.frameConstraint = LTX2;
		await settle();
		expect(container.querySelector('[data-testid="frames-unavailable"]')).toBeNull();
	});
});
