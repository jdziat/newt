import { describe, it, expect, vi, beforeEach } from 'vitest';

// ---------------------------------------------------------------------------
// PHASE-5 REVIEW FINDINGS 5 AND 6 -- the store behind the Gallery, at scale
// and under concurrency.
//
// FINDING 5 (MEDIUM). The 200/50 cap lived only in `addCompleted`. `loadFromDB`
// took the whole table and `loadServerHistory` appended with no slice, so the
// real ceiling was ~350 rows -- a number nothing stated, rendered by an
// unwindowed keyed `{#each}`, under a counter that implied it was everything.
//
// FINDING 6 (MEDIUM). `loadServerHistory` has three uncoordinated callers (the
// store constructor, `stopFollowing`, and the Gallery's Refresh button) and
// snapshots its `seen` set BEFORE two awaited fetches while appending after.
// Two overlapping calls both admit the same rows and both append them; the grid
// is keyed on `generation.id`, so a duplicate id raises Svelte's
// `each_key_duplicate` -- a blank screen, not a cosmetic double.
//
// THE BITE: remove the cap from either load path and the ceiling assertions
// fail. Remove the in-flight guard and the duplicate-id assertion fails.
// ---------------------------------------------------------------------------

const getHistory = vi.fn();

vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: {
		getStatus: vi.fn(async () => ({ is_generating: false, model_loaded: false })),
		getHistory: (...a: unknown[]) => getHistory(...(a as [])),
		loadModel: vi.fn(),
		generate: vi.fn()
	}
}));

vi.mock('$lib/services/image-generation', () => ({
	ImageGenerationService: { getStatus: vi.fn(async () => ({ is_generating: false })) },
	errorFromResponse: vi.fn()
}));

const dbRows: unknown[] = [];
vi.mock('$lib/db/generations', () => ({
	GenerationsDB: {
		getAll: vi.fn(async () => dbRows),
		add: vi.fn(async () => {}),
		remove: vi.fn(async () => {}),
		clearAll: vi.fn(async () => {}),
		clearByType: vi.fn(async () => {})
	}
}));

const { activityStore } = await import('$lib/stores/generation-activity.svelte');

function historyRow(id: string, type: 'image' | 'video', created: number) {
	return {
		id,
		type,
		model: 'm',
		status: 'completed',
		created_at: created,
		prompt: `prompt ${id}`,
		params: { steps: 20, cfg_scale: 7, seed: 1 }
	};
}

beforeEach(() => {
	getHistory.mockReset();
	dbRows.length = 0;
	activityStore.recentGenerations = [];
	activityStore.truncated = false;
	activityStore.historyError = null;
	activityStore.serverHistoryAvailable = null;
});

describe('finding 5 — the cap is a fact about the store, not about one method', () => {
	it('caps server history at 200 images and 50 videos', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'images'
				? Array.from({ length: 400 }, (_, i) => historyRow(`i${i}`, 'image', 100000 - i))
				: Array.from({ length: 300 }, (_, i) => historyRow(`v${i}`, 'video', 100000 - i))
		);

		await activityStore.loadServerHistory();

		expect(activityStore.images.length, 'the image cap must apply to the LOAD path').toBe(200);
		expect(activityStore.videos.length, 'the video cap must apply to the LOAD path').toBe(50);
		expect(activityStore.recentGenerations.length).toBe(250);
	});

	it('keeps the MOST RECENT rows, not an arbitrary 200', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'images'
				? Array.from({ length: 400 }, (_, i) => historyRow(`i${i}`, 'image', i))
				: []
		);

		await activityStore.loadServerHistory();

		const oldest = Math.min(...activityStore.images.map((g) => g.created));
		expect(oldest, 'a cap that drops the newest rows is worse than no cap').toBe(200);
	});

	it('reports that it truncated, so the counter can say so', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'images'
				? Array.from({ length: 400 }, (_, i) => historyRow(`i${i}`, 'image', 100000 - i))
				: []
		);

		expect(activityStore.truncated).toBe(false);
		await activityStore.loadServerHistory();
		expect(activityStore.truncated, 'a silent truncation is the finding').toBe(true);
	});

	it('does NOT claim truncation when everything fits', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'images' ? [historyRow('i0', 'image', 1)] : []
		);
		await activityStore.loadServerHistory();
		expect(activityStore.truncated).toBe(false);
	});
});

describe('finding 6 — loadServerHistory is single-flight', () => {
	it('two overlapping callers do not double-append', async () => {
		let resolveFetch: () => void = () => {};
		const gate = new Promise<void>((r) => {
			resolveFetch = r;
		});

		getHistory.mockImplementation(async (kind: string) => {
			await gate;
			return kind === 'images' ? [historyRow('img-1', 'image', 500)] : [];
		});

		// Both start before either resolves — the exact race: Refresh pressed
		// while an adopted render finishes.
		const first = activityStore.loadServerHistory();
		const second = activityStore.loadServerHistory();
		resolveFetch();
		await Promise.all([first, second]);

		expect(activityStore.recentGenerations.length).toBe(1);
	});

	it('never produces two rows with the same id — the each_key_duplicate trigger', async () => {
		let release: () => void = () => {};
		const gate = new Promise<void>((r) => {
			release = r;
		});
		getHistory.mockImplementation(async (kind: string) => {
			await gate;
			return kind === 'videos'
				? [historyRow('vid-dup', 'video', 900), historyRow('vid-other', 'video', 800)]
				: [];
		});

		const calls = [
			activityStore.loadServerHistory(),
			activityStore.loadServerHistory(),
			activityStore.loadServerHistory()
		];
		release();
		await Promise.all(calls);

		const ids = activityStore.recentGenerations.map((g) => g.id);
		expect(
			new Set(ids).size,
			'a duplicated key blanks the keyed grid, it is not a cosmetic double'
		).toBe(ids.length);
	});

	it('only fetches once for three overlapping callers', async () => {
		let release: () => void = () => {};
		const gate = new Promise<void>((r) => {
			release = r;
		});
		getHistory.mockImplementation(async () => {
			await gate;
			return [];
		});

		const calls = [
			activityStore.loadServerHistory(),
			activityStore.loadServerHistory(),
			activityStore.loadServerHistory()
		];
		release();
		await Promise.all(calls);

		// Two kinds, one round.
		expect(getHistory).toHaveBeenCalledTimes(2);
	});

	it('releases the guard so a later refresh still works', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'images' ? [historyRow('a', 'image', 1)] : []
		);
		await activityStore.loadServerHistory();
		expect(getHistory).toHaveBeenCalledTimes(2);

		await activityStore.loadServerHistory();
		expect(getHistory, 'the in-flight guard must not become a once-guard').toHaveBeenCalledTimes(4);
	});

	it('releases the guard after a rejected fetch', async () => {
		getHistory.mockImplementation(async () => {
			throw new Error('boom');
		});
		await activityStore.loadServerHistory();
		expect(activityStore.historyError).toBe('boom');

		getHistory.mockImplementation(async () => []);
		await activityStore.loadServerHistory();
		expect(activityStore.historyError).toBeNull();
	});
});
