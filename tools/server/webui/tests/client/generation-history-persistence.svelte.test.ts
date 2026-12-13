import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { tick } from 'svelte';
import type { StoredGeneration } from '$lib/types';

// ---------------------------------------------------------------------------
// P0-5 -- A COMPLETED GENERATION WAS DESTROYED BY A PAGE REFRESH.
//
// Wiring, not absence. `activityStore` is IndexedDB-backed, rehydrates in its
// constructor, and every completed generation is written to it. But the two
// panels that render "Generation History" read the generation stores'
// IN-MEMORY arrays -- `imageGenerations()` and `videoGenerations()` -- which are
// empty on every fresh load. So a three-minute render vanished from its own
// history on F5, and was invisible in a second tab, while the model dropdown was
// faithfully preserved.
//
// The state below is exactly the post-refresh state: the persistent store holds
// the records (as loadFromDB() leaves it), the volatile stores hold nothing.
//
// THE BITE: point either sidebar back at its in-memory list and its test reads
// "No generations yet".
// ---------------------------------------------------------------------------

// Neither sidebar should reach the network; stub the services the stores pull in.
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
		loadModel: vi.fn(),
		generate: vi.fn(),
		fromImage: vi.fn()
	}
}));

vi.mock('$lib/services/image-generation', () => ({
	errorFromResponse: async (r: Response) => new Error(`HTTP ${r.status}`),
	ImageGenerationService: {
		getStatus: vi.fn(async () => ({
			is_generating: false,
			current_step: 0,
			total_steps: 0,
			progress: 0,
			eta_seconds: 0,
			model_loaded: false
		})),
		generate: vi.fn(),
		handleSSEStream: vi.fn()
	}
}));

const { activityStore } = await import('$lib/stores/generation-activity.svelte');
const { imageStore } = await import('$lib/stores/image-generation.svelte');
const { videoStore } = await import('$lib/stores/video-generation.svelte');
const ImageSidebar = (await import('$lib/components/app/image/ImageSidebar/ImageSidebar.svelte'))
	.default;
const VideoSidebar = (await import('$lib/components/app/video/VideoSidebar/VideoSidebar.svelte'))
	.default;

const PERSISTED_IMAGE: StoredGeneration = {
	id: 'img-survives-f5',
	type: 'image',
	prompt: 'a red vintage bicycle leaning on a stone wall, golden hour',
	negative_prompt: '',
	size: '512x512',
	steps: 20,
	cfg_scale: 7,
	seed: -1,
	created: 200,
	images: ['QUFB'],
	thumbnail: 'QUFB'
};

const PERSISTED_VIDEO: StoredGeneration = {
	id: 'vid-survives-f5',
	type: 'video',
	prompt: 'a paper boat floating down a rain gutter, cinematic',
	negative_prompt: '',
	size: '832x480',
	steps: 25,
	cfg_scale: 7,
	seed: -1,
	created: 100,
	videoData: 'QUFB',
	frames: 25,
	fps: 8
};

async function settle(times = 4): Promise<void> {
	for (let i = 0; i < times; i++) {
		await tick();
		await new Promise((r) => setTimeout(r, 0));
	}
}

describe('generation history survives a refresh', () => {
	beforeEach(() => {
		// THE POST-REFRESH STATE, precisely: rehydrated persistent store, empty
		// volatile stores.
		activityStore.recentGenerations = [PERSISTED_IMAGE, PERSISTED_VIDEO];
		imageStore.generations = [];
		videoStore.generations = [];
	});

	afterEach(() => {
		activityStore.recentGenerations = [];
	});

	it('splits the persisted records by type', () => {
		expect(activityStore.images.map((g) => g.id)).toEqual(['img-survives-f5']);
		expect(activityStore.videos.map((g) => g.id)).toEqual(['vid-survives-f5']);
	});

	it('the image sidebar shows a render that exists only in the persistent store', async () => {
		const screen = render(ImageSidebar);
		await settle();
		const text = (screen.container as HTMLElement).textContent ?? '';

		expect(imageStore.generations, 'precondition: nothing is in the volatile store').toHaveLength(
			0
		);
		expect(text).toContain('a red vintage bicycle');
		expect(text).toContain('512x512');
		expect(text).not.toContain('No generations yet');
	});

	it('the video sidebar shows a render that exists only in the persistent store', async () => {
		const screen = render(VideoSidebar);
		await settle();
		const text = (screen.container as HTMLElement).textContent ?? '';

		expect(videoStore.generations).toHaveLength(0);
		expect(text).toContain('a paper boat');
		// The frames/fps line needs fields that were previously DROPPED on the way
		// into IndexedDB, so this also asserts they are persisted.
		expect(text).toContain('25f @ 8fps');
		expect(text).not.toContain('No generations yet');
	});

	it('renders an unknown frame count as unknown rather than inventing one', async () => {
		activityStore.recentGenerations = [{ ...PERSISTED_VIDEO, frames: null, fps: null }];
		const screen = render(VideoSidebar);
		await settle();
		const text = (screen.container as HTMLElement).textContent ?? '';

		expect(text).toContain('?f @ ?fps');
		expect(text).not.toContain('16f');
	});

	it('still says so when there is genuinely nothing', async () => {
		activityStore.recentGenerations = [];
		const screen = render(ImageSidebar);
		await settle();
		expect((screen.container as HTMLElement).textContent).toContain('No generations yet');
	});
});

// ---------------------------------------------------------------------------
// The second half of P0-5: a render that is ALREADY RUNNING when the page loads.
// Refreshing mid-render showed the cold empty state while the GPU was 90 s into
// a 3-minute job, and a second tab showed the same nothing.
// ---------------------------------------------------------------------------
describe('an in-flight render is adopted on load', () => {
	beforeEach(() => {
		activityStore.clearActive();
	});

	it('adopts a video render the server reports in progress', async () => {
		const { VideoGenerationService } = await import('$lib/services/video-generation');
		vi.mocked(VideoGenerationService.getStatus).mockResolvedValue({
			is_generating: true,
			current_frame: 3,
			total_frames: 25,
			current_step: 7,
			total_steps: 25,
			progress: 0.11,
			eta_seconds: 120,
			model_loaded: true
		} as never);

		await activityStore.reconcileWithServer();

		expect(
			activityStore.activeGeneration,
			'the page showed nothing while a render ran'
		).not.toBeNull();
		expect(activityStore.activeGeneration?.type).toBe('video');
		expect(
			activityStore.activeGeneration?.step,
			'a step count of 0 is indistinguishable from the frozen `0% Step 0/0` this replaced'
		).toBeGreaterThan(0);
	});

	it('does not invent an active render when the server is idle', async () => {
		const { VideoGenerationService } = await import('$lib/services/video-generation');
		vi.mocked(VideoGenerationService.getStatus).mockResolvedValue({
			is_generating: false,
			current_frame: 0,
			total_frames: 0,
			current_step: 0,
			total_steps: 0,
			progress: 0,
			eta_seconds: 0,
			model_loaded: true
		} as never);

		await activityStore.reconcileWithServer();

		expect(activityStore.activeGeneration).toBeNull();
	});
});
