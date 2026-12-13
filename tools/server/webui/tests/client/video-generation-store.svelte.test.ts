import { describe, it, expect, vi, beforeEach } from 'vitest';

// ---------------------------------------------------------------------------
// P0-2 -- THE UI MUST NEVER INVENT A FRAME COUNT.
//
// `video-generation.svelte.ts` carried `frames: params.frames ?? 16`. On host
// `gpu-node-a` the web UI sent exactly that -- 16 frames, Wan 2.1, 832x480,
// 25 steps -- and the server's flat 1 GiB ggml pool overran by 2.2 MB, hit
// GGML_ASSERT -> abort(), and took every loaded model, every in-flight chat and
// every other user on the box down with it (ui-functional-audit.md S7.2).
//
// A client-side frame default cannot be correct: 16 is AnimateDiff's number and
// is REFUSED by LTX-2.5, and whether any count fits depends on the loaded
// model's latent geometry, which only the server knows. The right behaviour
// when the count is unknown is to say nothing and let the server apply its own
// per-model recommendation.
//
// THE BITE: substituting any hardcoded number for the omission fails these.
// ---------------------------------------------------------------------------

const generate = vi.fn().mockResolvedValue({ created: 0, data: [{ b64_json: 'x', fps: 8 }] });
const fromImage = vi.fn().mockResolvedValue({ created: 0, data: [{ b64_json: 'x', fps: 8 }] });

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
			model_loaded: false,
			model: null,
			model_path: null
		})),
		loadModel: vi.fn(async () => ({})),
		generate: (...args: unknown[]) => generate(...args),
		fromImage: (...args: unknown[]) => fromImage(...args)
	}
}));

const { videoStore } = await import('$lib/stores/video-generation.svelte');

function postedBody(mock: ReturnType<typeof vi.fn>): Record<string, unknown> {
	expect(mock, 'no request was issued').toHaveBeenCalled();
	return mock.mock.calls[0][0] as Record<string, unknown>;
}

describe('videoStore never invents a frame count', () => {
	beforeEach(() => {
		generate.mockClear();
		fromImage.mockClear();
		videoStore.frameConstraint = null;
		videoStore.generations = [];
	});

	it('omits `frames` entirely when the constraint has not resolved', async () => {
		expect(videoStore.frameConstraint).toBeNull();

		await videoStore.generate({ prompt: 'a paper boat', frames: null });

		const body = postedBody(generate);
		expect(
			Object.prototype.hasOwnProperty.call(body, 'frames'),
			'the request carried a frames field the client made up'
		).toBe(false);
		// Specifically not the value that core-dumped the server, and not any
		// other constant standing in for it.
		expect(body.frames).toBeUndefined();
	});

	it('omits `frames` when the field is simply absent', async () => {
		await videoStore.generate({ prompt: 'a paper boat' });

		const body = postedBody(generate);
		expect(Object.prototype.hasOwnProperty.call(body, 'frames')).toBe(false);
	});

	it('sends a real count through untouched', async () => {
		await videoStore.generate({ prompt: 'a paper boat', frames: 25 });

		expect(postedBody(generate).frames).toBe(25);
	});

	it('applies the same rule to the image-to-video path, on the real endpoint', async () => {
		// P1-1. img2vid is `image` on /v1/videos/generations, not the SVD-only
		// /v1/videos/from-image -- so the frame rule is enforced by the very same
		// code path, and `fromImage` must never be reached at all.
		await videoStore.generate({ prompt: 'it moves', image: 'AAAA', frames: null });

		const body = postedBody(generate);
		expect(Object.prototype.hasOwnProperty.call(body, 'frames')).toBe(false);
		expect(body.image).toBe('AAAA');
		expect(fromImage, 'the retired SVD-only endpoint was called').not.toHaveBeenCalled();
	});

	it('records what the server returned, never a placeholder count', async () => {
		// The server answered with three frames and 8 fps; the request said
		// nothing about either.
		generate.mockResolvedValueOnce({
			created: 1,
			data: [{ b64_json: 'x', fps: 8, frames: ['a', 'b', 'c'] }]
		});

		await videoStore.generate({ prompt: 'a paper boat', frames: null });

		expect(videoStore.generations[0].frames).toBe(3);
		expect(videoStore.generations[0].fps).toBe(8);
	});

	it('records null rather than a guess when the server said nothing', async () => {
		generate.mockResolvedValueOnce({ created: 1, data: [{ b64_json: 'x' }] });

		await videoStore.generate({ prompt: 'a paper boat', frames: null });

		expect(
			videoStore.generations[0].frames,
			'a history entry that states a frame count nobody asked for and nobody returned is ' +
				'the same invention that reached the server as 16'
		).toBeNull();
	});
});
