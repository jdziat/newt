import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

/**
 * P2-1 — the ELAPSED/ETA wiring in the activity store.
 *
 * `render-eta.test.ts` bites the arithmetic. This bites the three store
 * decisions that no pure function can express:
 *
 *   1. The elapsed clock runs off a LOCAL heartbeat, not off progress updates.
 *      A render that reports no new step for ninety seconds is exactly the case
 *      that used to be indistinguishable from a hang; the clock must keep
 *      moving through it.
 *   2. An ADOPTED render (one already running when the page loaded) reports no
 *      elapsed time at all, because neither status endpoint says when it began.
 *      Counting up from a fresh zero over a three-minute-old job would be a
 *      worse lie than showing nothing.
 *   3. The servers' own `eta_seconds` is NOT fed to the estimator. Both are
 *      hardcoded rates -- `(total - current) * 1.0f` on images and
 *      `remaining_work * 2.0f` on video -- not measurements, and advertising
 *      them as "reported by the server" would launder a constant into evidence.
 *
 * THE BITE on 1: drive `nowMs` from the progress callbacks only and the first
 * test fails. On 2: pass Date.now() for an adopted render and the second fails.
 * On 3: forward `status.eta_seconds` into refreshEta and the third fails.
 */

vi.mock('$lib/db/generations', () => ({
	GenerationsDB: {
		getAll: vi.fn(async () => []),
		add: vi.fn(async () => {}),
		remove: vi.fn(async () => {}),
		clearAll: vi.fn(async () => {}),
		clearByType: vi.fn(async () => {})
	}
}));

const imageStatus = vi.fn(async () => ({
	is_generating: false,
	current_step: 0,
	total_steps: 0,
	progress: 0,
	eta_seconds: 0,
	model_loaded: true
}));
const videoStatus = vi.fn(async () => ({
	is_generating: false,
	current_frame: 0,
	total_frames: 0,
	current_step: 0,
	total_steps: 0,
	progress: 0,
	eta_seconds: 0,
	model_loaded: true
}));

vi.mock('$lib/services/image-generation', () => ({
	ImageGenerationService: { getStatus: () => imageStatus() }
}));
vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: {
		getStatus: () => videoStatus(),
		getHistory: vi.fn(async () => null)
	}
}));
vi.mock('$lib/services/generation-cancel', () => ({
	GenerationCancelService: { cancelImage: vi.fn(), cancelVideo: vi.fn() }
}));

const { activityStore } = await import('$lib/stores/generation-activity.svelte');

beforeEach(() => {
	activityStore.clearActive();
	localStorage.clear();
	vi.useFakeTimers();
});

afterEach(() => {
	vi.useRealTimers();
	activityStore.clearActive();
});

describe('the elapsed clock', () => {
	it('advances on its own heartbeat, with no progress update at all', () => {
		const t0 = Date.now();
		activityStore.setActive('video', 'a clip', { startedAt: t0 });
		expect(activityStore.elapsedMs).toBe(0);

		// Nothing reports progress. This is the stretch that used to look
		// identical to a hang.
		vi.advanceTimersByTime(45_000);

		expect(
			activityStore.elapsedMs,
			'the elapsed clock froze because no progress event arrived'
		).toBeGreaterThanOrEqual(44_000);
	});

	it('reports NULL, not zero, for a render adopted from the server', () => {
		activityStore.setActive('video', 'orphan', { startedAt: 0 });
		expect(
			activityStore.elapsedMs,
			'an adopted render was given a fabricated 0:00 start time'
		).toBeNull();
	});

	it('stops the heartbeat when nothing is rendering', () => {
		activityStore.setActive('image', 'x');
		activityStore.clearActive();
		const before = activityStore.nowMs;
		vi.advanceTimersByTime(10_000);
		expect(activityStore.nowMs, 'the heartbeat kept ticking after the render ended').toBe(before);
	});
});

describe('the ETA band', () => {
	it('is absent until there is evidence, rather than guessed', () => {
		activityStore.setActive('image', 'x');
		expect(activityStore.currentEta).toBeNull();
	});

	it('appears from a rate learned on a previous render of the same model', () => {
		// One completed render teaches the rate.
		localStorage.setItem(
			'llama:render-rates:v2',
			JSON.stringify({ 'image|sd15-q8_0.gguf': [0.5] })
		);
		activityStore.setActive('image', 'x', { units: 100, modelKey: 'image|sd15-q8_0.gguf' });
		activityStore.updateImageProgress({ step: 0, total_steps: 20, progress: 0 });

		const band = activityStore.currentEta;
		expect(band, 'no estimate was offered despite a stored rate for this model').not.toBeNull();
		expect(band!.basis).toBe('history');
		// 0.5 s/unit x 100 units = 50 s.
		expect(band!.highSeconds).toBeGreaterThan(50);
		expect(band!.lowSeconds).toBeLessThan(50);
	});

	it('counts down between progress updates, without a new estimate arriving', () => {
		localStorage.setItem('llama:render-rates:v2', JSON.stringify({ 'image|m': [1] }));
		activityStore.setActive('image', 'x', { units: 200, modelKey: 'image|m' });
		activityStore.updateImageProgress({ step: 0, total_steps: 20, progress: 0 });

		const first = activityStore.currentEta!;
		vi.advanceTimersByTime(20_000);
		const later = activityStore.currentEta!;

		expect(
			later.highSeconds,
			'the countdown did not move; the band is being re-rendered rather than counted down'
		).toBeLessThan(first.highSeconds);
		expect(first.highSeconds - later.highSeconds).toBeGreaterThanOrEqual(19);
	});

	it('keeps video progress aligned with denoising when output frame progress is unavailable', () => {
		activityStore.setActive('video', 'x', { units: 2, modelKey: 'video|wan' });
		const status = {
			is_generating: true, current_frame: 0, total_frames: 5,
			current_step: 2, total_steps: 2, progress: 1,
			frame_progress_available: false, phase: 'finishing', model_loaded: true
		} as Parameters<typeof activityStore.updateVideoProgress>[0];
		activityStore.updateVideoProgress(status);
		expect(activityStore.activeGeneration?.progress).toBe(1);
		activityStore.updateVideoProgress({ ...status, current_step: 1, progress: undefined } as unknown as typeof status);
		expect(activityStore.activeGeneration?.progress).toBe(0.5);
	});

	it('never launders the endpoint constant onto the record or the screen', () => {
		activityStore.setActive('video', 'x', { units: 100, modelKey: 'video|wan' });
		// A status carrying the endpoint's hardcoded `remaining_work * 2.0f`.
		activityStore.updateVideoProgress({
			is_generating: true,
			current_frame: 2,
			total_frames: 8,
			current_step: 5,
			total_steps: 10,
			progress: 0.2,
			eta_seconds: 999,
			model_loaded: true
			// eslint-disable-next-line @typescript-eslint/no-explicit-any
		} as any);

		// Phase 3 review, finding 3. The 'server' basis is gone from the type, and
		// the value no longer reaches the active record either -- a globally
		// mounted GenerationActivityBar was reading it and rendering it as a
		// precise unlabelled figure beside the honest band.
		const band = activityStore.currentEta;
		if (band) {
			expect(band.basis).not.toBe('server');
		}
		expect(
			(activityStore.activeGeneration as unknown as Record<string, unknown>).eta,
			"the endpoint's hardcoded 2 s/step constant is still on the record, where the " +
				'global activity bar can find it'
		).toBeUndefined();
	});

	it('never renders NaN, even from an SSE frame with no progress field', () => {
		localStorage.setItem('llama:render-rates:v2', JSON.stringify({ 'image|m': [1] }));
		activityStore.setActive('image', 'x', { units: 60, modelKey: 'image|m' });
		// The field the server does sometimes omit.
		activityStore.updateImageProgress({
			step: 3,
			total_steps: 20
			// eslint-disable-next-line @typescript-eslint/no-explicit-any
		} as any);
		const band = activityStore.currentEta;
		if (band) {
			expect(Number.isFinite(band.lowSeconds), 'band low is NaN').toBe(true);
			expect(Number.isFinite(band.highSeconds), 'band high is NaN').toBe(true);
		}
		expect(Number.isFinite(activityStore.activeGeneration!.progress)).toBe(true);
	});
});

describe('the learned rate', () => {
	it('is written when a render completes, so the NEXT one opens with an estimate', async () => {
		activityStore.setActive('image', 'x', { units: 50, modelKey: 'image|sd15' });
		vi.advanceTimersByTime(100_000);
		await activityStore.addCompleted({
			id: 'g1',
			type: 'image',
			prompt: 'x',
			negative_prompt: '',
			size: '512x512',
			steps: 20,
			cfg_scale: 7,
			seed: -1,
			created: Date.now(),
			images: []
			// eslint-disable-next-line @typescript-eslint/no-explicit-any
		} as any);

		const table = JSON.parse(localStorage.getItem('llama:render-rates:v2') ?? '{}');
		expect(table['image|sd15'], 'no rate was learned from a completed render').toBeTruthy();
		// 100 s over 50 units.
		expect(table['image|sd15'][0]).toBeCloseTo(2, 1);
	});
});
