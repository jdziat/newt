import { describe, it, expect, vi, beforeEach } from 'vitest';
import type { DiffusionModelInfo, VideoGenerationStatus } from '$lib/types';

// ---------------------------------------------------------------------------
// THE ADAPTER PICK RIDES ALONG ON EVERY VIDEO LOAD.
//
// 2026-09-14, CUDA host: the user chose an LTX-2.5 adapter in the video form's
// picker and then loaded the model from the model sidebar. Three loads in a
// row reached the server as `{model}` alone, no merge ran, the panel said
// "None merged", and the user reported adapter loading as broken. Only the
// panel's own Apply button had ever sent `lora`.
//
// THE BITE: route the sidebar's loadModel() back to `{model}` alone and the
// first test fails.
// ---------------------------------------------------------------------------

const videoLoadCalls: Array<{ id: string; opts: Record<string, unknown> | undefined }> = [];

const LTX: DiffusionModelInfo = {
	id: 'ltx25-distilled-Q4_K_M.gguf',
	path: '/opt/llama/models/gen/ltx2-25-distilled/split/diffusion_models/ltx25-distilled-Q4_K_M.gguf',
	architecture: 'ltxv',
	quantization: 'Q4_K_M',
	size_bytes: 1,
	category: 'video',
	status: 'unloaded'
};
const ADAPTER: DiffusionModelInfo = {
	id: 'ltx25-pattern-smoke-v14.gguf',
	path: '/opt/llama/models/gen/loras/ltx25-pattern-smoke-v14.gguf',
	architecture: 'lora',
	quantization: 'F32',
	size_bytes: 1,
	category: 'lora',
	status: 'unloaded',
	lora_base_arch: 'ltx2.5'
} as DiffusionModelInfo;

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
	frames: { min: 1, max: 2881, valid: [], valid_up_to: 1, recommended: null, model_type: null }
};
// What the server will REPORT as merged after the next load: the mock's stand-in
// for a merge that succeeded (the requested adapter) or failed (none).
let mergeOutcome: { lora: string | null; lora_scale: number | null } = { lora: null, lora_scale: null };

vi.mock('$lib/services/diffusion-models', () => ({
	DiffusionModelsService: {
		list: vi.fn(async () => ({ data: [LTX, ADAPTER] })),
		load: vi.fn(async () => ({ success: true })),
		status: vi.fn(async () => ({ is_loading: false, load_error: null })),
		unload: vi.fn(async () => ({}))
	}
}));

vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: {
		getStatus: vi.fn(async () => videoStatus),
		loadModel: async (id: string, opts?: Record<string, unknown>) => {
			videoLoadCalls.push({ id, opts });
			videoStatus = {
				...videoStatus,
				model_loaded: true,
				model: id,
				model_path: LTX.path,
				lora: mergeOutcome.lora,
				lora_scale: mergeOutcome.lora_scale
			} as VideoGenerationStatus;
			return { object: 'video_model', model_loaded: true };
		},
		generate: vi.fn(),
		fromImage: vi.fn()
	}
}));

const { diffusionModelsStore } = await import('$lib/stores/diffusion-models.svelte');

describe('the video adapter pick rides along on every video load', () => {
	beforeEach(async () => {
		videoLoadCalls.length = 0;
		mergeOutcome = { lora: null, lora_scale: null };
		videoStatus = { ...videoStatus, model_loaded: false, model: null, model_path: null };
		diffusionModelsStore.loadedVideoModel = null;
		diffusionModelsStore.videoLora = null;
		diffusionModelsStore.videoLoraPick = null;
		await diffusionModelsStore.fetchModels();
	});

	it('the model-sidebar load sends the picked adapter and scale', async () => {
		diffusionModelsStore.setVideoLoraPick(ADAPTER.id, 0.7);
		mergeOutcome = { lora: ADAPTER.path, lora_scale: 0.699999988079071 };

		await diffusionModelsStore.loadModel(LTX.id);

		expect(videoLoadCalls).toHaveLength(1);
		expect(videoLoadCalls[0].id).toBe(LTX.id);
		expect(
			videoLoadCalls[0].opts,
			'the sidebar load dropped the picked adapter: the server got {model} alone'
		).toMatchObject({ lora: ADAPTER.id, loraScale: 0.7 });
		expect(diffusionModelsStore.videoLora?.path).toBe(ADAPTER.path);
	});

	it('with nothing picked the sidebar load sends no adapter', async () => {
		await diffusionModelsStore.loadModel(LTX.id);
		expect(videoLoadCalls).toHaveLength(1);
		expect(videoLoadCalls[0].opts?.lora).toBeUndefined();
		expect(videoLoadCalls[0].opts?.loraScale).toBeUndefined();
	});

	it('a load that ends with nothing merged keeps the pick for a retry, and reports none merged', async () => {
		diffusionModelsStore.setVideoLoraPick(ADAPTER.id, 1);
		mergeOutcome = { lora: null, lora_scale: null }; // the merge was refused server-side

		await diffusionModelsStore.loadModel(LTX.id);

		expect(diffusionModelsStore.videoLora).toBeNull();
		expect(diffusionModelsStore.videoLoraPick).toEqual({ id: ADAPTER.id, scale: 1 });
	});

	it('an adapter the server reports merged becomes the pick, at the server scale', async () => {
		mergeOutcome = { lora: ADAPTER.path, lora_scale: 0.5 };
		await diffusionModelsStore.loadModel(LTX.id);
		expect(diffusionModelsStore.videoLoraPick).toEqual({ id: ADAPTER.id, scale: 0.5 });
	});

	it('the panel Apply path sets the pick it merges', async () => {
		mergeOutcome = { lora: ADAPTER.path, lora_scale: 0.8 };
		await diffusionModelsStore.loadVideoModel(LTX.id, { lora: ADAPTER.id, loraScale: 0.8 });
		expect(videoLoadCalls[0].opts).toMatchObject({ lora: ADAPTER.id, loraScale: 0.8 });
		expect(diffusionModelsStore.videoLoraPick).toEqual({ id: ADAPTER.id, scale: 0.8 });
	});

	it('the pick survives a save/restore round trip', () => {
		const store: Record<string, string> = {};
		vi.stubGlobal('localStorage', {
			getItem: (k: string) => store[k] ?? null,
			setItem: (k: string, v: string) => {
				store[k] = v;
			},
			removeItem: (k: string) => {
				delete store[k];
			}
		});
		diffusionModelsStore.setVideoLoraPick(ADAPTER.id, 0.6);
		diffusionModelsStore.videoLoraPick = null;
		diffusionModelsStore.restoreSelections();
		expect(diffusionModelsStore.videoLoraPick).toEqual({ id: ADAPTER.id, scale: 0.6 });
		vi.unstubAllGlobals();
	});
});
