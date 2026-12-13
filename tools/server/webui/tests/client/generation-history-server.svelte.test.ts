import { describe, it, expect, vi, beforeEach } from 'vitest';

// ---------------------------------------------------------------------------
// PHASE 2 AC 10 and AC 12 -- history from the DB-backed endpoints, and crash
// rows reconciled.
//
// P1-12. `GET /v1/images/history` and `GET /v1/videos/history` have existed,
// DB-backed via db_generations_list, since they were written -- and the webui
// referenced NEITHER (zero hits for `history` in tools/server/webui/src). So
// "history" meant one browser's IndexedDB: clear site data and a fleet's worth
// of renders was gone, and a second machine saw an empty panel.
//
// P1-14. A generation row is INSERTed 'pending' and only leaves that state in
// the request handler, after the render. A process that dies mid-render leaves
// it 'pending' forever, and /history reads those rows -- so every crash
// permanently poisoned the Library with a generation claiming to still run. The
// server now sweeps them at startup; the UI must render the swept state as
// terminal rather than as in-progress.
//
// THE BITE: stop calling getHistory, or admit a server row over a local one, or
// render a 'failed' row as anything but failed, and these fail.
// ---------------------------------------------------------------------------

const getHistory = vi.fn();
const deleteVideoGeneration = vi.fn(async (_id: string) => {});
const deleteAllVideoHistory = vi.fn(async () => 0);
const deleteAllImageHistory = vi.fn(async () => 0);
const deleteImageGeneration = vi.fn(async (_id: string) => {});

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
		getHistory: (...a: unknown[]) => getHistory(...(a as [])),
		deleteGeneration: (id: string) => deleteVideoGeneration(id),
		deleteAllHistory: () => deleteAllVideoHistory(),
		loadModel: vi.fn(),
		generate: vi.fn()
	}
}));

vi.mock('$lib/services/image-generation', () => ({
	ImageGenerationService: {
		deleteAllHistory: () => deleteAllImageHistory(),
		deleteGeneration: (id: string) => deleteImageGeneration(id),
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

const stored: unknown[] = [];
vi.mock('$lib/db/generations', () => ({
	GenerationsDB: {
		getAll: vi.fn(async () => stored),
		add: vi.fn(async () => {}),
		remove: vi.fn(async () => {}),
		clearAll: vi.fn(async () => {}),
		// Returns what it deleted and what it kept: pinned rows survive a clear
		// (b712eb441), so the store needs the ids to prune its own list.
		clearByType: vi.fn(async () => ({ deleted: [], kept: 0 }))
	}
}));

const { activityStore, historyRowToStored } = await import(
	'$lib/stores/generation-activity.svelte'
);

beforeEach(() => {
	getHistory.mockReset();
	deleteVideoGeneration.mockClear();
	deleteAllVideoHistory.mockClear();
	deleteAllImageHistory.mockClear();
	deleteImageGeneration.mockClear();
	activityStore.recentGenerations = [];
	activityStore.historyError = null;
	activityStore.serverHistoryAvailable = null;
});

describe('AC 10 — history is populated from the server after browser storage is cleared', () => {
	it('admits server rows when IndexedDB is empty', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'videos'
				? [
						{
							id: 'vid-abc',
							type: 'video',
							model: 'ltx2.gguf',
							status: 'completed',
							created_at: 1000,
							prompt: 'a paper boat',
							params: { steps: 30, cfg_scale: 3, seed: 7 },
							frame_count: 25,
							fps: 24
						}
					]
				: []
		);

		expect(activityStore.recentGenerations).toHaveLength(0);
		await activityStore.loadServerHistory();

		expect(getHistory).toHaveBeenCalledWith('images');
		expect(getHistory).toHaveBeenCalledWith('videos');
		expect(activityStore.videos).toHaveLength(1);

		const row = activityStore.videos[0];
		expect(row.prompt).toBe('a paper boat');
		expect(row.frames).toBe(25);
		expect(row.fps).toBe(24);
		expect(row.fromServer).toBe(true);
		// The server persists the ROW, never the artifact bytes. A fabricated
		// thumbnail would render as a still-loading image rather than an absent
		// one.
		expect(row.thumbnail).toBeUndefined();
		expect(row.videoData).toBeUndefined();
	});

	it('does NOT duplicate a generation this browser already holds', async () => {
		// The local record's `created` is copied verbatim from the same `created`
		// the handler wrote into the row's `created_at`, in the same request, so
		// (type, created, prompt) is an exact key rather than a heuristic.
		activityStore.recentGenerations = [
			{
				id: 'local-uuid',
				type: 'video',
				prompt: 'a paper boat',
				negative_prompt: '',
				size: '832x480',
				steps: 30,
				cfg_scale: 3,
				seed: 7,
				created: 1000,
				videoData: 'REALBYTES'
			}
		];

		getHistory.mockImplementation(async (kind: string) =>
			kind === 'videos'
				? [
						{
							id: 'vid-abc',
							type: 'video',
							model: 'ltx2.gguf',
							status: 'completed',
							created_at: 1000,
							prompt: 'a paper boat',
							params: {},
							frame_count: 25,
							fps: 24
						}
					]
				: []
		);

		await activityStore.loadServerHistory();

		expect(activityStore.videos).toHaveLength(1);
		// The LOCAL one wins: it is the only one holding the pixels.
		expect(activityStore.videos[0].videoData).toBe('REALBYTES');
		expect(activityStore.videos[0].fromServer).toBeUndefined();
	});

	it('treats 501 as "no database", not as a failure', async () => {
		getHistory.mockResolvedValue(null);

		await activityStore.loadServerHistory();

		expect(activityStore.serverHistoryAvailable).toBe(false);
		expect(
			activityStore.historyError,
			'a supported configuration was reported to the user as an error'
		).toBeNull();
	});

	it('reports a real failure instead of swallowing it', async () => {
		getHistory.mockRejectedValue(new Error('502 Bad Gateway'));

		await activityStore.loadServerHistory();

		expect(activityStore.historyError).toContain('502');
		// Local history still renders; the failure is never fatal.
		expect(activityStore.recentGenerations).toEqual([]);
	});
});

describe('AC 12 — a crash row arrives in a terminal failed state', () => {
	it('carries status and the sweep’s reason through to the record', () => {
		const record = historyRowToStored(
			{
				id: 'vid-dead',
				type: 'video',
				model: 'wan.gguf',
				status: 'failed',
				created_at: 500,
				prompt: 'interrupted',
				params: {},
				error: 'Interrupted: the server process ended while this generation was still running.'
			},
			'video'
		);

		expect(record.status).toBe('failed');
		expect(record.error).toContain('ended while this generation was still running');
		// Not 'pending', which is what every crash left behind before P1-14.
		expect(record.status).not.toBe('pending');
	});

	it('distinguishes a genuinely in-flight row from a swept one', () => {
		const live = historyRowToStored(
			{ id: 'v', type: 'video', model: 'm', status: 'pending', created_at: 1, params: {} },
			'video'
		);
		expect(live.status).toBe('pending');
		expect(live.error).toBeUndefined();
	});

	it('invents nothing for a row the server left incomplete', () => {
		const record = historyRowToStored(
			{
				id: 'v',
				type: 'video',
				model: 'm',
				status: 'failed',
				created_at: 1,
				params: {},
				frame_count: null,
				fps: null
			},
			'video'
		);

		expect(record.frames).toBeNull();
		expect(record.fps).toBeNull();
		expect(record.size).toBe('');
		expect(record.steps).toBe(0);
	});
});

it('hydrates ancestral sampler and explicit zero eta/seed from server history', async () => {
	getHistory.mockImplementation(async (kind: string) =>
		kind === 'images'
			? [
					{
						id: 'ancestral-row',
						type: 'image',
						model: 'krea.gguf',
						status: 'completed',
						created_at: 2000,
						prompt: 'flow',
						params: { sampler: 'euler_ancestral', eta: 0, seed: 0 }
					}
				]
			: []
	);
	await activityStore.loadServerHistory();
	expect(activityStore.images.find((row) => row.id === 'ancestral-row')).toMatchObject({
		sampler: 'euler_ancestral',
		eta: 0,
		seed: 0
	});
});

describe('retained image history uses exact generation identity', () => {
	const image = (id: string) => ({
		id,
		type: 'image',
		model: 'm',
		status: 'completed',
		created_at: 100,
		prompt: 'identical prompt',
		params: { lora: { path: '/models/adapter.gguf', scale: 0.7 } },
		retention: { status: 'retained' as const },
		artifacts: [
			{
				index: 0,
				url: `./v1/images/generations/${id}/artifacts/0`,
				mime: 'image/png' as const,
				bytes: 100
			}
		]
	});

	it('keeps same-second same-prompt images distinct and carries remote descriptors', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'images' ? [image('img-a'), image('img-b')] : []
		);
		await activityStore.loadServerHistory();
		expect(activityStore.images.map((r) => r.id).sort()).toEqual(['img-a', 'img-b']);
		expect(activityStore.images[0].artifacts).toEqual(image('img-a').artifacts);
		expect(activityStore.images[0].images).toBeUndefined();
	});

	it('refreshes pending retention and merges exact local IDs without losing local pixels', async () => {
		const saved = historyRowToStored(image('img-a'), 'image');
		activityStore.recentGenerations = [
			{
				...saved,
				fromServer: false,
				images: ['LOCAL'],
				model: 'browser-model-alias',
				lora: { name: 'adapter.gguf', scale: 0.7 },
				retention: { status: 'pending' },
				artifacts: []
			}
		];
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'images' ? [image('img-a')] : []
		);
		await activityStore.loadServerHistory();
		expect(activityStore.images).toHaveLength(1);
		expect(activityStore.images[0].retention?.status).toBe('retained');
		expect(activityStore.images[0].artifacts).toEqual(image('img-a').artifacts);
		expect(activityStore.images[0].images).toEqual(['LOCAL']);
		expect(activityStore.images[0].model).toBe('m');
		expect(activityStore.images[0].lora).toEqual({ path: '/models/adapter.gguf', scale: 0.7 });
		await activityStore.addCompleted({ ...saved, images: ['NEW'] });
		expect(activityStore.images).toHaveLength(1);
		expect(activityStore.images[0].images).toEqual(['NEW']);
	});
});

describe('the video sidebar\'s "Clear all" clears the SERVER too', () => {
	// 2026-09-14: clearByType('video') emptied IndexedDB and memory only, so
	// every video row came back from /v1/videos/history on reload.
	// 2026-09-15: the per-row delete that replaced it could not work either. A
	// clip rendered in this browser carries a client-side UUID while the server
	// keyed the same render as `vid-...`; the route refused the UUID with
	// "Invalid video generation ID" and the clear aborted. Videos now clear in
	// ONE call (DELETE /v1/videos/history).
	// THE BITE: go back to per-row deletes and the first two cases fail.
	it('clears videos with one server call, whatever ids the rows carry', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'videos'
				? [{ id: 'vid-aaa', type: 'video', model: 'ltx', status: 'completed', created_at: 1, prompt: 'a', params: {} }]
				: []
		);
		await activityStore.loadServerHistory();
		// A locally rendered clip: a UUID, which the server route refuses.
		activityStore.recentGenerations = [
			...activityStore.recentGenerations,
			{ id: '0f9e6c2a-1d3b-4c5e-8a7f-2b6d9e4c1a30', type: 'video', prompt: 'local', negative_prompt: '', size: '', steps: 8, cfg_scale: 1, seed: 1, created: 5, model: 'ltx' }
		];
		expect(activityStore.recentGenerations.filter((g) => g.type === 'video')).toHaveLength(2);

		await activityStore.clearByType('video');

		expect(deleteAllVideoHistory, 'the bulk route is what reaches rows the browser cannot name').toHaveBeenCalledTimes(1);
		expect(deleteVideoGeneration, 'no per-row delete: a client UUID is a 400 there').not.toHaveBeenCalled();
		expect(activityStore.recentGenerations.filter((g) => g.type === 'video')).toHaveLength(0);
	});

	it('does not touch image rows when clearing videos', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'images'
				? [{ id: 'img-' + 'x'.repeat(32), type: 'image', model: 'sd', status: 'completed', created_at: 1, prompt: 'a', params: {} }]
				: [{ id: 'vid-ddd', type: 'video', model: 'ltx', status: 'completed', created_at: 1, prompt: 'a', params: {} }]
		);
		await activityStore.loadServerHistory();
		await activityStore.clearByType('video');
		expect(activityStore.recentGenerations.filter((g) => g.type === 'image')).toHaveLength(1);
		expect(activityStore.recentGenerations.filter((g) => g.type === 'video')).toHaveLength(0);
	});

	it('deleting ONE video only calls the server for an id the server issued', async () => {
		activityStore.recentGenerations = [
			{ id: 'vid-server1', type: 'video', prompt: 'a', negative_prompt: '', size: '', steps: 8, cfg_scale: 1, seed: 1, created: 1, model: 'ltx' },
			{ id: '0f9e6c2a-1d3b-4c5e-8a7f-2b6d9e4c1a30', type: 'video', prompt: 'b', negative_prompt: '', size: '', steps: 8, cfg_scale: 1, seed: 1, created: 2, model: 'ltx' }
		];
		await activityStore.deleteGeneration('0f9e6c2a-1d3b-4c5e-8a7f-2b6d9e4c1a30');
		expect(deleteVideoGeneration, 'a client UUID is not a server id').not.toHaveBeenCalled();
		await activityStore.deleteGeneration('vid-server1');
		expect(deleteVideoGeneration).toHaveBeenCalledWith('vid-server1');
		expect(activityStore.recentGenerations.filter((g) => g.type === 'video')).toHaveLength(0);
	});
});

describe('clearing IMAGES also goes through one server call', () => {
	// 2026-09-15: "Image generation not found". The per-row delete 404'd on a
	// row whose artifacts were gone (another host's row, or an evicted one) and
	// the clear aborted; a successful artifact delete still left the history
	// row, so cleared images came back on reload.
	// THE BITE: go back to per-row deletes and this fails.
	it('clears images with one call and no per-row delete', async () => {
		getHistory.mockImplementation(async (kind: string) =>
			kind === 'images'
				? [
						{ id: 'img-' + 'a'.repeat(32), type: 'image', model: 'sd', status: 'completed', created_at: 1, prompt: 'a', params: {} },
						{ id: 'img-' + 'b'.repeat(32), type: 'image', model: 'sd', status: 'completed', created_at: 2, prompt: 'b', params: {} }
					]
				: []
		);
		await activityStore.loadServerHistory();
		expect(activityStore.recentGenerations.filter((g) => g.type === 'image')).toHaveLength(2);

		await activityStore.clearByType('image');

		expect(deleteAllImageHistory).toHaveBeenCalledTimes(1);
		expect(deleteImageGeneration).not.toHaveBeenCalled();
		expect(activityStore.recentGenerations.filter((g) => g.type === 'image')).toHaveLength(0);
	});
});
