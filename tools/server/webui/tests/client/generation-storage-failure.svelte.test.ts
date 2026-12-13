import { describe, it, expect, vi, beforeEach } from 'vitest';

// ---------------------------------------------------------------------------
// PHASE 1 REVIEW F4 -- `addCompleted` was a floating promise with no error path.
//
// `await GenerationsDB.add(...)` can reject -- QuotaExceededError (the store is
// bounded by COUNT, 50 videos, not by BYTES, and 50 base64 videos is the real
// exposure), private-browsing mode, a corrupt object store. The call site
// neither awaited nor caught it, so the rejection went unhandled and the
// finished render silently never appeared in history: a silent loss of exactly
// the artifact the persistence work exists to preserve.
//
// THE BITE: drop the `await`, or drop the `catch`, and these fail. The
// generation must STILL be on screen -- it is not lost, it is merely not
// durable -- and the user must be told which.
// ---------------------------------------------------------------------------

const add = vi.fn();

vi.mock('$lib/db/generations', () => ({
	GenerationsDB: {
		getAll: vi.fn(async () => []),
		add: (...a: unknown[]) => add(...(a as [])),
		remove: vi.fn(async () => {}),
		clearAll: vi.fn(async () => {}),
		clearByType: vi.fn(async () => {})
	}
}));

const generate = vi.fn();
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
			model_loaded: false
		})),
		getHistory: vi.fn(async () => null),
		loadModel: vi.fn(),
		generate: (...a: unknown[]) => generate(...a)
	}
}));

vi.mock('$lib/services/image-generation', () => ({
	ImageGenerationService: {
		getStatus: vi.fn(async () => ({
			is_generating: false,
			current_step: 0,
			total_steps: 0,
			progress: 0,
			eta_seconds: 0,
			model_loaded: false
		}))
	},
	errorFromResponse: vi.fn()
}));

const { videoStore } = await import('$lib/stores/video-generation.svelte');
const { activityStore } = await import('$lib/stores/generation-activity.svelte');

beforeEach(() => {
	add.mockReset().mockResolvedValue(undefined);
	generate.mockReset().mockResolvedValue({
		created: 1,
		data: [{ b64_json: 'BIGVIDEO', size: '832x480', fps: 24, frames_rendered: 25 }]
	});
	videoStore.generations = [];
	videoStore.error = null;
	videoStore.isGenerating = false;
	activityStore.recentGenerations = [];
	activityStore.activeGeneration = null;
});

describe('F4 — an IndexedDB quota rejection is never silent', () => {
	it('surfaces the failure instead of dropping the artifact', async () => {
		const quota = new Error('QuotaExceededError: the quota has been exceeded');
		quota.name = 'QuotaExceededError';
		add.mockRejectedValueOnce(quota);

		await videoStore.generate({ prompt: 'a paper boat', frames: 25 });

		expect(
			videoStore.error,
			'the storage failure was swallowed; the user was told nothing and the ' +
				'generation vanished from history with no message'
		).not.toBeNull();
		expect(videoStore.error).toContain('could not be saved');
		expect(videoStore.error).toContain('QuotaExceeded');
		// The sentence has to say what to DO, not merely that something broke.
		expect(videoStore.error).toMatch(/refresh/i);
	});

	it('keeps the generation on screen and downloadable', async () => {
		add.mockRejectedValueOnce(new Error('quota'));

		await videoStore.generate({ prompt: 'a paper boat', frames: 25 });

		// The clip is NOT lost. It is in memory with its data, which is what makes
		// "download it now" honest advice rather than a consolation.
		expect(videoStore.generations).toHaveLength(1);
		expect(videoStore.generations[0].videoData).toBe('BIGVIDEO');
	});

	it('does not leave the progress bar pinned after a failed write', async () => {
		add.mockRejectedValueOnce(new Error('quota'));

		await videoStore.generate({ prompt: 'a paper boat', frames: 25 });

		expect(activityStore.activeGeneration).toBeNull();
		expect(videoStore.isGenerating).toBe(false);
	});

	it('records the generation normally when storage works', async () => {
		await videoStore.generate({ prompt: 'a paper boat', frames: 25 });

		expect(add).toHaveBeenCalledTimes(1);
		expect(videoStore.error).toBeNull();
		expect(activityStore.videos).toHaveLength(1);
	});

	it('addCompleted rejects rather than resolving on a storage failure', async () => {
		add.mockRejectedValueOnce(new Error('boom'));

		await expect(
			activityStore.addCompleted({
				id: 'x',
				type: 'video',
				prompt: 'p',
				negative_prompt: '',
				size: '1x1',
				steps: 1,
				cfg_scale: 1,
				seed: 1,
				created: 1
			}),
			'a swallowed rejection here is what made the loss silent'
		).rejects.toThrow('boom');
	});
});
