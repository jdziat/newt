import { describe, it, expect, vi, beforeEach } from 'vitest';

// ---------------------------------------------------------------------------
// PHASE 2 AC 1, AC 3, AC 4 -- img2vid on the REAL endpoint, the enhancer
// surfaced, and an honest size.
//
// P1-1. The UI posted img2vid to /v1/videos/from-image. That endpoint is the
// SVD/Wan path: it takes NO prompt, whitelists `model` to svd|svd-xt, carries a
// motion_bucket_id that means nothing to LTX-2.5, and calls the one-argument
// encoder -- so an LTX-2.5 render routed there silently LOSES ITS AUDIO TRACK,
// and on a host with no SVD model it cannot run at all. The working path is the
// `image` field on /v1/videos/generations, which the server has accepted since
// Task 9 and where t2v and i2v are one pipeline with one extra argument.
//
// P1-4. `size` is DISCARDED by the server for a text-only request, so the UI
// must not send it there and must not report it back; with an image attached it
// is load-bearing and must be sent.
//
// THE BITE: restore the /v1/videos/from-image call, or restore
// `size: params.size ?? '512x512'` on the result record, and these fail.
// ---------------------------------------------------------------------------

const generate = vi.fn();
const fromImage = vi.fn();
const getHistory = vi.fn(async () => null);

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
			model: 'ltx2.gguf',
			model_path: '/m/ltx2.gguf',
			native_size: '768x512',
			width: 768,
			height: 512,
			frames: {
				min: 1,
				max: 2881,
				valid: [1, 9, 17, 25],
				valid_up_to: 25,
				valid_at_steps: 30,
				recommended: 25,
				model_type: 'LTX-2.5'
			}
		})),
		loadModel: vi.fn(async () => ({})),
		getHistory: (...a: unknown[]) => getHistory(...(a as [])),
		generate: (...args: unknown[]) => generate(...args),
		fromImage: (...args: unknown[]) => fromImage(...args)
	}
}));

const { videoStore } = await import('$lib/stores/video-generation.svelte');

const OK = {
	created: 7,
	data: [
		{
			b64_json: 'mp4bytes',
			format: 'mp4',
			fps: 24,
			size: '832x480',
			frames_rendered: 25,
			size_honored: true
		}
	]
};

beforeEach(() => {
	generate.mockReset().mockResolvedValue(OK);
	fromImage.mockReset();
	videoStore.generations = [];
	videoStore.error = null;
	videoStore.isGenerating = false;
});

describe('AC 1 — img2vid issues exactly one POST /v1/videos/generations', () => {
	it('carries image, prompt and size, and never touches /v1/videos/from-image', async () => {
		await videoStore.generate({
			prompt: 'the leaves move in the wind',
			image: 'BASE64IMAGE',
			size: '768x512',
			frames: 25
		});

		expect(generate).toHaveBeenCalledTimes(1);
		const body = generate.mock.calls[0][0] as Record<string, unknown>;
		expect(body.image).toBe('BASE64IMAGE');
		expect(body.prompt).toBe('the leaves move in the wind');
		// Load-bearing on this path: the conditioning frame is resized to it and
		// the server 400s a mismatch rather than silently reframing the picture.
		expect(body.size).toBe('768x512');

		expect(
			fromImage,
			'the SVD-only endpoint was called; an LTX-2.5 render there loses its audio track'
		).not.toHaveBeenCalled();
	});

	it('has no generateFromImage method left to call', () => {
		expect(
			(videoStore as unknown as Record<string, unknown>).generateFromImage,
			'the retired path is still reachable and can be called by accident'
		).toBeUndefined();
	});
});

describe('AC 4 — the UI reports the size the server rendered, not the one it asked for', () => {
	it('drops `size` from a text-only request, because the server discards it', async () => {
		await videoStore.generate({ prompt: 'a paper boat', size: '512x512', frames: 25 });

		const body = generate.mock.calls[0][0] as Record<string, unknown>;
		expect(
			Object.prototype.hasOwnProperty.call(body, 'size'),
			'a size the server will throw away was sent anyway, which is what let the ' +
				'result card assert a geometry the file did not have'
		).toBe(false);
	});

	it('records the returned size, not the requested one', async () => {
		await videoStore.generate({ prompt: 'a paper boat', size: '512x512', frames: 25 });

		// The request said 512x512 (and was stripped); the server rendered 832x480.
		expect(videoStore.generations[0].size).toBe('832x480');
		expect(videoStore.generations[0].size).not.toBe('512x512');
	});

	it('records null rather than a placeholder when the server did not say', async () => {
		generate.mockResolvedValueOnce({ created: 1, data: [{ b64_json: 'x' }] });

		await videoStore.generate({ prompt: 'a paper boat', frames: 25 });

		expect(
			videoStore.generations[0].size,
			'"512x512" reappeared as a default; that constant is the whole of P1-4'
		).toBeNull();
	});

	it('keeps both sizes and the server’s explanation when they disagree', async () => {
		generate.mockResolvedValueOnce({
			created: 1,
			data: [
				{
					b64_json: 'x',
					size: '832x480',
					requested_size: '512x512',
					size_honored: false,
					size_note: 'this model renders at a fixed resolution'
				}
			]
		});

		await videoStore.generate({ prompt: 'a paper boat', image: 'I', size: '512x512', frames: 25 });

		const g = videoStore.generations[0];
		expect(g.size).toBe('832x480');
		expect(g.requestedSize).toBe('512x512');
		expect(g.sizeNote).toContain('fixed resolution');
	});

	it('prefers the server’s rendered frame count over the requested one', async () => {
		generate.mockResolvedValueOnce({
			created: 1,
			data: [{ b64_json: 'x', frames_rendered: 17, fps: 24 }]
		});

		await videoStore.generate({ prompt: 'a paper boat', frames: 25 });

		expect(videoStore.generations[0].frames).toBe(17);
	});
});

describe('AC 3 — the prompt enhancer is surfaced, not swallowed', () => {
	it('keeps revised_prompt and every enhancer field off the response', async () => {
		generate.mockResolvedValueOnce({
			created: 1,
			data: [
				{
					b64_json: 'x',
					revised_prompt: 'A weathered paper boat drifts across a rain-dimpled puddle…',
					prompt_enhanced: true,
					prompt_enhanced_words: 191,
					prompt_enhancer_status: 'ok'
				}
			]
		});

		await videoStore.generate({ prompt: 'a paper boat', frames: 25 });

		const g = videoStore.generations[0];
		expect(g.revised_prompt).toContain('rain-dimpled');
		expect(g.prompt_enhanced).toBe(true);
		expect(g.prompt_enhancer_status).toBe('ok');
		// The typed prompt is still what the card headlines; the rewrite is the
		// disclosure beneath it. Losing either is the defect.
		expect(g.prompt).toBe('a paper boat');
	});

	it('preserves a DEGRADED status distinctly from ok', async () => {
		// `resampled` means a retry produced this caption; a client that renders
		// it identically to `ok` is the silent fallback the server distinguished
		// these statuses to prevent.
		generate.mockResolvedValueOnce({
			created: 1,
			data: [{ b64_json: 'x', revised_prompt: 'r', prompt_enhanced: true, prompt_enhancer_status: 'resampled' }]
		});

		await videoStore.generate({ prompt: 'p', frames: 25 });

		expect(videoStore.generations[0].prompt_enhancer_status).toBe('resampled');
	});

	it('carries prompt_enhancer_saw_image on an image request', async () => {
		generate.mockResolvedValueOnce({
			created: 1,
			data: [
				{
					b64_json: 'x',
					revised_prompt: 'r',
					prompt_enhanced: true,
					prompt_enhancer_status: 'ok_text_only',
					prompt_enhancer_saw_image: false
				}
			]
		});

		await videoStore.generate({ prompt: 'p', image: 'I', size: '768x512', frames: 25 });

		const g = videoStore.generations[0];
		expect(g.prompt_enhancer_status).toBe('ok_text_only');
		expect(g.prompt_enhancer_saw_image).toBe(false);
		expect(g.image_conditioned).toBe(true);
	});
});

describe('P1-13 — audio is reported from the artifact, never assumed', () => {
	it('carries the track and whether the container holds it', async () => {
		generate.mockResolvedValueOnce({
			created: 1,
			data: [{ b64_json: 'x', audio: 'WAVBYTES', audio_format: 'wav', audio_in_container: true }]
		});

		await videoStore.generate({ prompt: 'p', frames: 25 });

		expect(videoStore.generations[0].audio).toBe('WAVBYTES');
		expect(videoStore.generations[0].audio_in_container).toBe(true);
	});

	it('leaves audio undefined when the model produced none', async () => {
		await videoStore.generate({ prompt: 'p', frames: 25 });

		expect(
			videoStore.generations[0].audio,
			'an absent soundtrack must stay absent; an empty string reads as "silent track"'
		).toBeUndefined();
	});
});

describe('P1-4 — the native render size reaches the form', () => {
	it('is read from the status endpoint', async () => {
		await videoStore.fetchFrameConstraint();
		expect(videoStore.nativeSize).toBe('768x512');
	});
});
