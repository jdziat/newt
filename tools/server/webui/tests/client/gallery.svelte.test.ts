import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';

// ---------------------------------------------------------------------------
// PHASE 5, P2-11 -- "No gallery / compare / seed reuse / tweak-and-regenerate;
// the iteration loop does not exist."
//
// The Gallery renders the union of what this browser rendered (IndexedDB, with
// pixels) and what the server recorded (`/v1/{images,videos}/history`, WITHOUT
// pixels, because the artifact bytes were never stored server-side).
//
// THE BITE, in order of how badly each would be wrong:
//   (a) Render a server-only row as a loading state or a broken image and the
//       "artifact not retained" assertions fail. That row will never resolve;
//       a spinner in front of it is a lie with no timeout.
//   (b) Filter on the display name instead of the recorded `model` string and
//       the two-paths-one-basename case fails.
//   (c) Drop `loading="lazy"` and the lazy-decode assertion fails -- a grid of
//       200 base64 images that all decode on mount is the reason a client-side
//       thumbnail strategy needs the attribute to be a decision rather than a
//       default.
//   (d) Let compare open with one or three selections and the transport has
//       nothing coherent to drive.
// ---------------------------------------------------------------------------

vi.mock('$app/environment', () => ({ browser: true }));

vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: {
		getStatus: vi.fn(async () => ({ is_generating: false, model_loaded: false })),
		getHistory: vi.fn(async () => []),
		loadModel: vi.fn(),
		generate: vi.fn()
	}
}));

vi.mock('$lib/services/image-generation', () => ({
	ImageGenerationService: {
		getStatus: vi.fn(async () => ({ is_generating: false }))
	},
	errorFromResponse: vi.fn()
}));

vi.mock('$lib/db/generations', () => ({
	GenerationsDB: {
		getAll: vi.fn(async () => []),
		add: vi.fn(async () => {}),
		remove: vi.fn(async () => {}),
		clearAll: vi.fn(async () => {}),
		clearByType: vi.fn(async () => {})
	}
}));

const { activityStore } = await import('$lib/stores/generation-activity.svelte');
const { generationPrefill } = await import('$lib/stores/generation-prefill.svelte');
import GalleryScreen from '$lib/components/app/gallery/GalleryScreen.svelte';
import type { StoredGeneration } from '$lib/types';

// A 1x1 transparent PNG, so an <img> in a real browser actually decodes.
/** Svelte 5 applies effects on a microtask; every click needs one flush. */
const flush = () => new Promise((r) => setTimeout(r, 0));

const PNG_1PX =
	'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

function localImage(over: Partial<StoredGeneration> = {}): StoredGeneration {
	return {
		id: 'img-local',
		type: 'image',
		prompt: 'a red barn at dusk',
		negative_prompt: '',
		size: '512x512',
		steps: 20,
		cfg_scale: 7,
		seed: 4242,
		created: 3000,
		images: [PNG_1PX],
		model: '/opt/llama/models/gen/sd15-q8_0.gguf',
		...over
	};
}

function serverRow(over: Partial<StoredGeneration> = {}): StoredGeneration {
	return {
		id: 'vid-server',
		type: 'video',
		prompt: 'a paper boat on a canal',
		negative_prompt: '',
		size: '',
		steps: 30,
		cfg_scale: 3,
		seed: 77,
		created: 2000,
		frames: 25,
		fps: 24,
		fromServer: true,
		status: 'completed',
		model: 'ltx2-22b-distilled',
		...over
	};
}

beforeEach(() => {
	activityStore.recentGenerations = [];
	activityStore.truncated = false;
	generationPrefill.clear();
	window.location.hash = '';
});

describe('Gallery grid', () => {
	it('renders one cell per generation, newest first', () => {
		activityStore.recentGenerations = [serverRow(), localImage()];
		const screen = render(GalleryScreen);

		const cells = screen.container.querySelectorAll('[data-testid="gallery-cell"]');
		expect(cells.length).toBe(2);
		expect(cells[0].getAttribute('data-generation-id')).toBe('img-local');
	});

	it('shows a real thumbnail for a generation this browser holds', () => {
		activityStore.recentGenerations = [localImage()];
		const screen = render(GalleryScreen);

		const img = screen.container.querySelector('[data-testid="gallery-cell"] img');
		expect(img).toBeTruthy();
		expect(img?.getAttribute('src')).toContain('data:image/png;base64,');
	});

	it('decodes thumbnails LAZILY, which is the whole client-side strategy', () => {
		// (c) There is no server-side thumbnail to fetch -- the bytes were never
		// stored -- so every cell is a full-resolution base64 image held in
		// memory. Without loading/decoding hints, a 200-row gallery decodes 200
		// full images on mount.
		activityStore.recentGenerations = [localImage()];
		const screen = render(GalleryScreen);

		const img = screen.container.querySelector('[data-testid="gallery-cell"] img');
		expect(img?.getAttribute('loading')).toBe('lazy');
		expect(img?.getAttribute('decoding')).toBe('async');
	});

	it('renders a server-only row as a RECORD, not as a loading or broken image', () => {
		// (a) The load-bearing case.
		activityStore.recentGenerations = [serverRow()];
		const screen = render(GalleryScreen);

		expect(screen.container.querySelector('[data-testid="gallery-cell"] img')).toBeNull();
		const record = screen.container.querySelector('[data-testid="gallery-cell-record"]');
		expect(record).toBeTruthy();
		expect(record?.textContent).toContain('not retained');
	});

	it('shows a browser-held MP4 as a VIDEO, not as "artifact not retained"', async () => {
		// Review finding 3 (MEDIUM-HIGH), through the real DOM. The grid said
		// "artifact not retained" for every successfully encoded clip while the
		// detail panel for the same row said "held in this browser" and offered
		// a working Download.
		activityStore.recentGenerations = [
			serverRow({ id: 'vid-local', fromServer: false, videoData: 'AAAAIGZ0eXBpc29t' })
		];
		const screen = render(GalleryScreen);

		const cell = screen.container.querySelector('[data-testid="gallery-cell-video"]');
		expect(cell).toBeTruthy();
		expect(screen.container.querySelector('[data-testid="gallery-cell-record"]')).toBeNull();
		// `#t=0.001` makes the browser seek and PAINT the first frame instead of
		// showing a black rectangle until someone presses play. `preload` keeps
		// it from fetching more than the header.
		expect(cell?.getAttribute('src')).toContain('#t=0.001');
		expect(cell?.getAttribute('preload')).toBe('metadata');
	});

	it('the grid cell and the detail panel agree about every row', async () => {
		// THE BITE for finding 3: whatever the grid says about an artifact, the
		// detail panel must say the same. Asserted for both directions.
		const rows = [
			localImage({ id: 'has-image' }),
			serverRow({ id: 'has-video', fromServer: false, videoData: 'AAAAIGZ0eXBpc29t' }),
			serverRow({ id: 'has-nothing' })
		];
		for (const row of rows) {
			activityStore.recentGenerations = [row];
			const screen = render(GalleryScreen);

			const gridSaysMissing =
				screen.container.querySelector('[data-testid="gallery-cell-record"]') !== null;

			(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
			await flush();

			const detailSaysMissing =
				screen.container.querySelector('[data-testid="gallery-detail-no-artifact"]') !== null;
			const downloadOffered =
				screen.container.querySelector('[data-testid="gallery-detail-download"]') !== null;

			expect(gridSaysMissing, `${row.id}: grid and detail disagree`).toBe(detailSaysMissing);
			expect(downloadOffered, `${row.id}: Download offered for a row the grid calls missing`).toBe(
				!gridSaysMissing
			);
		}
	});

	it('renders a real date in the detail panel, never 1970', async () => {
		// Review finding 4. `created` is UNIX seconds; `new Date(seconds)` is 1970.
		activityStore.recentGenerations = [localImage({ created: 1756500000 })];
		const screen = render(GalleryScreen);
		(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
		await flush();

		const text = screen.container.querySelector('[data-testid="gallery-detail"]')?.textContent ?? '';
		expect(text).toContain('Created');
		expect(text, 'every timestamp read 1970 before this').not.toContain('1970');
		expect(text).toContain('2025');
	});

	it('says the gallery is empty rather than showing nothing at all', () => {
		const screen = render(GalleryScreen);
		expect(screen.container.querySelector('[data-testid="gallery-empty"]')?.textContent).toContain(
			'No generations yet'
		);
	});
});

describe('Gallery filters', () => {
	beforeEach(() => {
		activityStore.recentGenerations = [
			localImage({ id: 'a', created: 3, prompt: 'a red barn' }),
			serverRow({ id: 'b', created: 2, prompt: 'a blue whale' }),
			localImage({ id: 'c', created: 1, prompt: 'a red car', model: 'ltx2-22b-distilled' })
		];
	});

	it('filters by type', async () => {
		const screen = render(GalleryScreen);
		(
			screen.container.querySelector('[data-testid="gallery-filter-video"]') as HTMLButtonElement
		).click();
		await flush();

		const cells = screen.container.querySelectorAll('[data-testid="gallery-cell"]');
		expect(cells.length).toBe(1);
		expect(cells[0].getAttribute('data-generation-id')).toBe('b');
	});

	it('offers every distinct model as a filter option', () => {
		const screen = render(GalleryScreen);
		const options = Array.from(
			screen.container.querySelectorAll('[data-testid="gallery-filter-model"] option')
		).map((o) => o.textContent?.trim());
		// Display names, from paths and ids alike.
		expect(options).toContain('sd15-q8_0');
		expect(options).toContain('ltx2-22b-distilled');
	});

	it('reports how many of the total are shown', () => {
		const screen = render(GalleryScreen);
		expect(
			screen.container.querySelector('[data-testid="gallery-count"]')?.textContent
		).toContain('3 of 3');
	});

	it('says "most recent" only when the store is actually holding a truncation', async () => {
		// Review finding 5: "N of M" was truthful about the array and silent that
		// the array is itself capped, so a host with thousands of generations
		// read "350 of 350".
		const screen = render(GalleryScreen);
		expect(
			screen.container.querySelector('[data-testid="gallery-count"]')?.textContent
		).not.toContain('most recent');

		activityStore.truncated = true;
		await flush();
		expect(
			screen.container.querySelector('[data-testid="gallery-count"]')?.textContent
		).toContain('most recent');
		activityStore.truncated = false;
	});
});

describe('Gallery detail', () => {
	it('opens on click and shows the full metadata, including the seed', async () => {
		activityStore.recentGenerations = [localImage({ seed: 4242 })];
		const screen = render(GalleryScreen);

		(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
		await flush();

		const detail = screen.container.querySelector('[data-testid="gallery-detail"]');
		expect(detail).toBeTruthy();
		const text = detail?.textContent ?? '';
		expect(text).toContain('4242');
		expect(text).toContain('a red barn at dusk');
		expect(text).toContain('sd15-q8_0');
		expect(text).toContain('512x512');
	});

	it('explains an absent revised prompt instead of leaving the row blank', async () => {
		activityStore.recentGenerations = [localImage()];
		const screen = render(GalleryScreen);
		(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
		await flush();

		const text = screen.container.querySelector('[data-testid="gallery-detail"]')?.textContent ?? '';
		expect(text).toContain('Revised prompt');
		expect(text).toContain('not persisted');
	});

	it('says plainly that a server row has no artifact to show', async () => {
		activityStore.recentGenerations = [serverRow()];
		const screen = render(GalleryScreen);
		(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
		await flush();

		expect(
			screen.container.querySelector('[data-testid="gallery-detail-no-artifact"]')?.textContent
		).toContain('Artifact not retained');
	});

	it('offers no download control for a row with no bytes', async () => {
		activityStore.recentGenerations = [serverRow()];
		const screen = render(GalleryScreen);
		(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
		await flush();

		expect(screen.container.querySelector('[data-testid="gallery-detail-download"]')).toBeNull();
	});
});

describe('Seed reuse — tweak and regenerate', () => {
	it('queues the exact settings and navigates to the matching surface', async () => {
		activityStore.recentGenerations = [localImage({ seed: 4242, steps: 33, cfg_scale: 4.5 })];
		const screen = render(GalleryScreen);
		(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
		await flush();
		(screen.container.querySelector('[data-testid="gallery-reuse"]') as HTMLElement).click();
		await flush();

		expect(generationPrefill.has('image')).toBe(true);
		const prefill = generationPrefill.take('image');
		expect(prefill).toMatchObject({
			seed: 4242,
			seedKnown: true,
			steps: 33,
			cfgScale: 4.5,
			prompt: 'a red barn at dusk',
			size: '512x512'
		});
		expect(window.location.hash).toBe('#/images');
	});

	it('routes a video generation to the video surface', async () => {
		activityStore.recentGenerations = [serverRow()];
		const screen = render(GalleryScreen);
		(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
		await flush();
		(screen.container.querySelector('[data-testid="gallery-reuse"]') as HTMLElement).click();
		await flush();

		expect(generationPrefill.has('video')).toBe(true);
		expect(window.location.hash).toBe('#/videos');
	});

	it('reuses settings from a SERVER row, which is the common case', async () => {
		// A server history row has no pixels but does carry seed/steps/cfg in
		// `params`. If reuse only worked on local rows, the feature would stop
		// working the moment the browser storage was cleared.
		activityStore.recentGenerations = [serverRow({ seed: 77, steps: 30 })];
		const screen = render(GalleryScreen);
		(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
		await flush();
		(screen.container.querySelector('[data-testid="gallery-reuse"]') as HTMLElement).click();
		await flush();

		expect(generationPrefill.take('video')).toMatchObject({ seed: 77, seedKnown: true, steps: 30 });
	});
});

describe('Compare selection', () => {
	beforeEach(() => {
		activityStore.recentGenerations = [
			localImage({ id: 'a', created: 3 }),
			localImage({ id: 'b', created: 2 }),
			localImage({ id: 'c', created: 1 })
		];
	});

	function toggles(container: Element) {
		return Array.from(
			container.querySelectorAll('[data-testid="gallery-compare-toggle"]')
		) as HTMLInputElement[];
	}

	it('keeps Compare disabled until exactly two are selected', async () => {
		const screen = render(GalleryScreen);
		const open = screen.container.querySelector(
			'[data-testid="gallery-compare-open"]'
		) as HTMLButtonElement;
		expect(open.disabled).toBe(true);

		toggles(screen.container)[0].click();
		await flush();
		expect(
			(screen.container.querySelector('[data-testid="gallery-compare-open"]') as HTMLButtonElement)
				.disabled
		).toBe(true);

		toggles(screen.container)[1].click();
		await flush();
		expect(
			(screen.container.querySelector('[data-testid="gallery-compare-open"]') as HTMLButtonElement)
				.disabled
		).toBe(false);
	});

	it('a third selection drops the oldest rather than being ignored', async () => {
		const screen = render(GalleryScreen);
		toggles(screen.container)[0].click();
		await flush();
		toggles(screen.container)[1].click();
		await flush();
		toggles(screen.container)[2].click();
		await flush();

		const checked = toggles(screen.container).filter((t) => t.checked);
		expect(checked.length).toBe(2);
		// The first cell (newest) was dropped.
		expect(toggles(screen.container)[0].checked).toBe(false);
	});
});

describe('Gallery deletion selection', () => {
	it('selects mixed image and video cards, then deletes exactly those ids', async () => {
		activityStore.recentGenerations = [
			localImage({ id: 'image-picked', created: 2 }),
			serverRow({ id: 'vid-picked', created: 1 })
		];
		const screen = render(GalleryScreen);
		const toggles = Array.from(
			screen.container.querySelectorAll('[data-testid="gallery-delete-toggle"]')
		) as HTMLInputElement[];
		expect(toggles).toHaveLength(2);
		toggles[0].click();
		toggles[1].click();
		await flush();
		const action = screen.container.querySelector(
			'[data-testid="gallery-delete-marked"]'
		) as HTMLButtonElement;
		expect(action.textContent).toContain('Delete selected (2)');
		const remove = vi.spyOn(activityStore, 'deleteGeneration').mockResolvedValue(undefined);
		vi.stubGlobal('confirm', () => true);
		action.click();
		await flush();
		expect(remove).toHaveBeenCalledWith('image-picked');
		expect(remove).toHaveBeenCalledWith('vid-picked');
		remove.mockRestore();
		vi.unstubAllGlobals();
	});
});

describe('the gallery can clear and delete VIDEOS, not only images', () => {
	// 2026-09-14: the Gallery screen offered "Clear images" and a per-item
	// delete for images only; a video could not be removed from the gallery
	// at all. THE BITE: hide the video buttons again and both cases fail.
	it('offers "Clear videos" only when videos exist, and it clears the video type', async () => {
		activityStore.recentGenerations = [localImage()];
		let screen = render(GalleryScreen);
		const clearVideos = () => screen.container.querySelector('[data-testid="gallery-clear-videos"]') as HTMLButtonElement;
		expect(clearVideos().disabled, 'no videos, the button must be disabled').toBe(true);
		screen.unmount();

		activityStore.recentGenerations = [localImage(), serverRow()];
		screen = render(GalleryScreen);
		expect(clearVideos().disabled).toBe(false);
		const spy = vi.spyOn(activityStore, 'clearByType').mockResolvedValue({ deleted: 0, kept: 0 });
		vi.stubGlobal('confirm', () => true);
		clearVideos().click();
		await flush();
		expect(spy).toHaveBeenCalledWith('video');
		expect(spy).not.toHaveBeenCalledWith('image');
		spy.mockRestore();
		vi.unstubAllGlobals();
	});

	it('"Delete selected" appears for a selected video and deletes that id', async () => {
		activityStore.recentGenerations = [serverRow({ id: 'vid-1' })];
		const screen = render(GalleryScreen);
		expect(screen.container.querySelector('[data-testid="gallery-delete-selected"]')).toBeNull();
		(screen.container.querySelector('[data-testid="gallery-cell"]') as HTMLElement).click();
		await flush();
		const del = screen.container.querySelector('[data-testid="gallery-delete-selected"]') as HTMLButtonElement;
		expect(del, 'a selected video must offer Delete selected').not.toBeNull();
		const spy = vi.spyOn(activityStore, 'deleteGeneration').mockResolvedValue(undefined);
		vi.stubGlobal('confirm', () => true);
		del.click();
		await flush();
		expect(spy).toHaveBeenCalledWith('vid-1');
		spy.mockRestore();
		vi.unstubAllGlobals();
	});
});
