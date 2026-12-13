import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

// A CLIP LONGER THAN ONE REQUEST, FROM THE UI.
//
// The server has continued shots since the film-job work: it keeps the previous
// LTX-2.5 render's overlap latents and starts the next clip from them
// (`continue: true`), which is a cut-free join rather than two clips stitched.
// Nothing client-side ever sent it, so the only way to make a shot longer than
// the 2881-frame per-request ceiling was curl.
//
// Three properties, each of which bites:
//
//   1. the store knows whether there is anything to continue. `carry_frames`
//      lives on /v1/videos/models/status, NOT on /v1/videos/status, which is
//      the one the store already polls -- reading the wrong endpoint yields
//      undefined and a control that is never enabled.
//   2. a continuation sends `continue: true` and NO image and NO size. The
//      server refuses `continue` with an image by name (frame 0 is already the
//      previous clip's tail), so a continuation built by spreading the previous
//      request's params is a 400.
//   3. `frames` on a continuation is a whole multiple of the temporal
//      compression, not the 1 + 8k a first clip takes: the carried tail is
//      already there, so the new frames are what gets ADDED.

const generate = vi.fn(async () => ({ created: 1, data: [{ b64_json: 'bXA0' }] }));
let modelsStatus: Record<string, unknown> = { carry_frames: 0 };

vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: {
		generate,
		getStatus: async () => ({ is_generating: false }),
		getModelsStatus: async () => modelsStatus
	},
	GenerationCancelService: { cancelVideo: async () => {} }
}));

const { framesToAddForSeconds, continueRequest, temporalCompressionFromValid } = await import(
	'$lib/utils/video-continue'
);

describe('continuing a shot', () => {
	beforeEach(() => {
		generate.mockClear();
		modelsStatus = { carry_frames: 0 };
	});
	afterEach(() => vi.restoreAllMocks());

	it('(3) adds whole latent frames, never a 1+8k count', () => {
		// tc = 8 for LTX-2.5. A first clip is 1+8k; an ADDED span is 8k.
		for (const seconds of [1, 2, 4, 5]) {
			const f = framesToAddForSeconds(seconds, 24, 8);
			expect(f % 8, `${seconds}s -> ${f} is not a multiple of 8`).toBe(0);
			expect(f).toBeGreaterThan(0);
		}
		expect(framesToAddForSeconds(5, 24, 8)).toBe(120);
		// a temporal compression of 1 (no compression) must not divide by zero
		// or round to nothing
		expect(framesToAddForSeconds(1, 24, 1)).toBe(24);
	});

	it('(2) sends continue and strips everything the server refuses with it', () => {
		const req = continueRequest(
			{
				prompt: 'she keeps walking',
				model: 'LTX-2.5-Distilled-Q8_0.gguf',
				image: 'UE5H',
				size: '768x512',
				keyframes: [{ image: 'x', frame: 'last' }],
				steps: 8,
				fps: 24
			},
			120
		);
		expect(req.continue).toBe(true);
		expect(req.frames).toBe(120);
		expect(req.image, "the server refuses 'continue' with an image").toBeUndefined();
		expect(req.keyframes, "the server refuses 'continue' with keyframes").toBeUndefined();
		expect(req.size, 'a continuation keeps the loaded geometry').toBeUndefined();
		// what it must KEEP: without these the continuation renders a different
		// shot at a different speed
		expect(req.prompt).toBe('she keeps walking');
		expect(req.model).toBe('LTX-2.5-Distilled-Q8_0.gguf');
		expect(req.steps).toBe(8);
		expect(req.fps).toBe(24);
	});

	it('(3b) reads the temporal compression off the published frame list', () => {
		// 1 + 8k, the LTX-2.5 list: the gap IS the compression.
		expect(temporalCompressionFromValid([1, 9, 17, 25])).toBe(8);
		// a model with a different compression must not be forced to 8
		expect(temporalCompressionFromValid([1, 5, 9])).toBe(4);
		// too short to measure, and a malformed list, both fall back rather than
		// producing a 0 that would divide by zero in framesToAddForSeconds
		expect(temporalCompressionFromValid([1])).toBe(8);
		expect(temporalCompressionFromValid([])).toBe(8);
		expect(temporalCompressionFromValid(undefined)).toBe(8);
		expect(temporalCompressionFromValid([9, 1])).toBe(8);
	});

	it('(1) reads carry_frames from the endpoint that has it', async () => {
		const { videoStore } = await import('$lib/stores/video-generation.svelte');
		modelsStatus = { carry_frames: 0 };
		await videoStore.fetchCarryFrames();
		expect(videoStore.carryFrames).toBe(0);
		expect(videoStore.canContinue).toBe(false);

		modelsStatus = { carry_frames: 25 };
		await videoStore.fetchCarryFrames();
		expect(videoStore.carryFrames).toBe(25);
		expect(videoStore.canContinue).toBe(true);
	});
});
