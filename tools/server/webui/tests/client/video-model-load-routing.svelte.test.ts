import { describe, it, expect, vi, beforeEach } from 'vitest';
import type { DiffusionModelInfo, VideoGenerationStatus } from '$lib/types';

// ---------------------------------------------------------------------------
// P0-3 -- THE FRAME STEPPER WAS LOCKED AT 1 FOR EVERY MODEL ON EVERY HOST.
//
// Not a stepper bug. Every model selection went through
// POST /v1/diffusion/models/load, which fills `server_diffusion_ctx` -- the
// IMAGE pipeline -- and never touches `server_video_ctx`. So with a Wan DiT
// confirmed loaded, the audit measured these two answers at the same instant:
//
//   GET /v1/diffusion/models/status -> {"model_loaded": true,  ...}
//   GET /v1/videos/status           -> {"model_loaded": false,
//                                       "frames": {"valid": [], ...}}
//
// The stepper reads the second. `deriveFrameCount` collapsed to min = 1, both
// buttons and the field went disabled, and every video the UI could produce was
// one frame long -- for 240 s of waiting, for both installed video models, on
// two different hosts.
//
// The fix is in the LOAD PATH: a video model goes to the video loader.
// THE BITE: route a video model back through the diffusion loader and the first
// two tests fail.
// ---------------------------------------------------------------------------

const diffusionLoad = vi.fn(async () => ({ success: true }));
const videoLoadModel = vi.fn(async () => ({ object: 'video_model', model_loaded: true }));

const WAN: DiffusionModelInfo = {
	id: 'wan2.1-t2v-1.3b-dit.gguf',
	path: '/opt/llama/models/gen/wan21-t2v-1.3b/wan2.1-t2v-1.3b-dit.gguf',
	architecture: 'wan',
	quantization: 'F16',
	size_bytes: 1,
	category: 'video',
	status: 'unloaded'
};

const SD15: DiffusionModelInfo = {
	id: 'sd15-llama-q8_0.gguf',
	path: '/opt/llama/models/gen/sd15/sd15-llama-q8_0.gguf',
	architecture: 'sd15',
	quantization: 'Q8_0',
	size_bytes: 1,
	category: 'image',
	status: 'unloaded'
};

// What /v1/videos/status reports. Starts as the BROKEN state the audit
// captured, and the video loader flips it.
let videoStatus: VideoGenerationStatus = {
	is_generating: false,
	current_frame: 0,
	total_frames: 0,
	current_step: 0,
	total_steps: 0,
	progress: 0,
	eta_seconds: 0,
	model_loaded: false,
	model: null,
	model_path: null,
	frames: {
		min: 1,
		max: 128,
		valid: [],
		valid_up_to: 1,
		recommended: null,
		model_type: null
	}
};

vi.mock('$lib/services/diffusion-models', () => ({
	DiffusionModelsService: {
		list: vi.fn(async () => ({ data: [WAN, SD15] })),
		load: (...a: unknown[]) => diffusionLoad(...(a as [])),
		status: vi.fn(async () => ({ is_loading: false, load_error: null })),
		unload: vi.fn(async () => ({}))
	}
}));

vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: {
		getStatus: vi.fn(async () => videoStatus),
		loadModel: async (id: string) => {
			// What the real route does: the model becomes resident in the VIDEO
			// context and the constraint stops being empty.
			videoStatus = {
				...videoStatus,
				model_loaded: true,
				model: id,
				model_path: WAN.path,
				frames: {
					min: 1,
					max: 128,
					valid: Array.from({ length: 72 }, (_, i) => i + 1),
					valid_up_to: 72,
					recommended: 16,
					model_type: 'wan-2.1'
				}
			};
			return videoLoadModel();
		},
		generate: vi.fn(),
		fromImage: vi.fn()
	}
}));

const { diffusionModelsStore } = await import('$lib/stores/diffusion-models.svelte');
const { videoStore } = await import('$lib/stores/video-generation.svelte');
// Read after async store updates without narrowing the property to its reset null value.
const currentFrameConstraint = () => videoStore.frameConstraint;

describe('video model selection loads into the VIDEO context', () => {
	beforeEach(async () => {
		diffusionLoad.mockClear();
		videoLoadModel.mockClear();
		videoStatus = { ...videoStatus, model_loaded: false, model: null, model_path: null };
		videoStatus.frames = {
			min: 1,
			max: 128,
			valid: [],
			valid_up_to: 1,
			recommended: null,
			model_type: null
		};
		diffusionModelsStore.loadedVideoModel = null;
		await diffusionModelsStore.fetchModels();
	});

	it('routes a video GGUF to /v1/videos/models/load, not the image loader', async () => {
		await diffusionModelsStore.loadModel(WAN.id);

		expect(videoLoadModel, 'the video model never reached the video context').toHaveBeenCalledTimes(
			1
		);
		expect(
			diffusionLoad,
			'a video model was loaded into the IMAGE pipeline, which is exactly the defect: it ' +
				'reports model_loaded:true while /v1/videos/status still says false'
		).not.toHaveBeenCalled();
	});

	it('leaves image models on the diffusion loader', async () => {
		await diffusionModelsStore.loadModel(SD15.id);

		expect(diffusionLoad).toHaveBeenCalledTimes(1);
		expect(videoLoadModel).not.toHaveBeenCalled();
	});

	it('reconciles the loaded video model from /v1/videos/status, not the diffusion list', async () => {
		// WAN's status in the diffusion list stays 'unloaded' forever -- that
		// list describes the image context. Reading the selection out of it is
		// why the UI could never see a loaded video model.
		expect(diffusionModelsStore.videoModels[0].status).toBe('unloaded');

		await diffusionModelsStore.loadModel(WAN.id);

		expect(diffusionModelsStore.loadedVideoModel?.id).toBe(WAN.id);
	});

	it('yields a non-empty frame constraint after the load, which is what un-disables the stepper', async () => {
		videoStore.frameConstraint = null;
		await videoStore.fetchFrameConstraint();
		expect(
			currentFrameConstraint()?.valid ?? [],
			'precondition: before the load the constraint is empty, as the audit measured'
		).toHaveLength(0);

		await diffusionModelsStore.loadModel(WAN.id);
		await videoStore.fetchFrameConstraint();

		expect(currentFrameConstraint()?.valid.length ?? 0).toBeGreaterThan(1);
		expect(currentFrameConstraint()?.recommended).not.toBeNull();
		expect(currentFrameConstraint()?.model_type).not.toBeNull();
	});
});
