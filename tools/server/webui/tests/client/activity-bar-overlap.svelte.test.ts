import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';

// ---------------------------------------------------------------------------
// USER REPORT: "in the web ui settings is hidden by the bottom bar when it's
// present."
//
// The Settings button is the LAST control in the app rail's footer zone
// (AppRail.svelte), and the rail fills the viewport height. The generation
// activity bar is `fixed inset-x-0 bottom-0 z-50` and spans the full viewport
// width -- the rail included -- so while a render is running (or recent) the
// bar sits exactly on top of the Settings button. The rail is in normal flow
// with no stacking context of its own, so the fixed bar wins: the button is
// both invisible and unclickable.
//
// THE BITE, in order:
//   (a) Geometry. With the bar on screen the Settings button must lie entirely
//       above the bar's top edge -- in BOTH the collapsed and the expanded
//       state, because expanding adds up to 40vh of gallery.
//   (b) Hit testing. Geometry can be satisfied while something else covers the
//       button, so `elementFromPoint` at the button's centre must land inside
//       the button. This is the assertion that says "clickable", not "drawn".
//   (c) No permanent gap. With the bar gone the reservation must collapse to
//       zero, or every screen loses a strip of height forever.
//   (d) The real shell. This file renders a harness, so it also reads
//       `+layout.svelte` and asserts the production shell carries the
//       `data-app-shell` hook the reservation keys off, and that the bar keeps
//       clear of the mobile bottom nav (which is the ONLY way to reach
//       Settings on a phone).
// ---------------------------------------------------------------------------

vi.mock('$app/environment', () => ({ browser: true }));

vi.mock('mode-watcher', () => ({
	mode: { current: 'light' },
	toggleMode: vi.fn(),
	ModeWatcher: vi.fn()
}));

vi.mock('$lib/stores/server.svelte', () => ({
	supportsImageWorkspace: vi.fn().mockReturnValue(true),
	supportsVideoWorkspace: vi.fn().mockReturnValue(true),
	hasLoraSupport: vi.fn().mockReturnValue(false),
	isRouterMode: vi.fn().mockReturnValue(false),
	serverStore: { props: null, fetch: vi.fn() }
}));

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
		getStatus: vi.fn(async () => ({ is_generating: false })),
		getHistory: vi.fn(async () => [])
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

// The real stylesheet: the reservation is a CSS rule, so a test that does not
// load the stylesheet would prove nothing either way.
import '../../src/app.css';

const { activityStore } = await import('$lib/stores/generation-activity.svelte');
import Harness from './fixtures/ActivityBarShellHarness.svelte';
import type { StoredGeneration } from '$lib/types';

/** Svelte 5 applies effects on a microtask; geometry needs a frame after that. */
const flush = async () => {
	await new Promise((r) => setTimeout(r, 0));
	await new Promise((r) => requestAnimationFrame(() => r(null)));
};

const PNG_1PX =
	'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

function storedImage(id: string): StoredGeneration {
	return {
		id,
		type: 'image',
		prompt: 'a red barn at dusk',
		negative_prompt: '',
		size: '512x512',
		steps: 20,
		cfg_scale: 7,
		seed: 4242,
		created: 3000,
		images: [PNG_1PX],
		model: '/opt/llama/models/gen/sd15-q8_0.gguf'
	};
}

beforeEach(async () => {
	// AppRail is desktop-only (`{#if isDesktop}` in +layout.svelte), so the rail
	// overlap is a desktop-width story. The default browser viewport is narrower
	// than the `md` breakpoint, where the bar deliberately sits above the mobile
	// bottom nav instead.
	await page.viewport(1280, 900);
	activityStore.activeGeneration = null;
	activityStore.recentGenerations = [];
	activityStore.isBarVisible = false;
	activityStore.isExpanded = false;
	document.documentElement.style.removeProperty('--activity-bar-height');
});

function settingsButton(): HTMLElement {
	const el = document.querySelector<HTMLElement>('button[aria-label="Settings"]');
	if (!el) throw new Error('the rail has no Settings button');
	return el;
}

function activityBar(): HTMLElement {
	const el = document.querySelector<HTMLElement>('[data-testid="generation-activity-bar"]');
	if (!el) throw new Error('the activity bar is not on screen');
	return el;
}

describe('the generation activity bar never covers the rail Settings button', () => {
	it('collapsed bar: Settings sits above the bar and is hittable', async () => {
		render(Harness);
		activityStore.recentGenerations = [storedImage('img-1')];
		activityStore.isBarVisible = true;
		await flush();

		const bar = activityBar().getBoundingClientRect();
		const btn = settingsButton().getBoundingClientRect();

		expect(bar.height, 'the bar must actually occupy height to be a real test').toBeGreaterThan(0);
		expect(
			btn.bottom,
			`Settings (bottom ${btn.bottom}) is under the activity bar (top ${bar.top})`
		).toBeLessThanOrEqual(bar.top);

		const hit = document.elementFromPoint(btn.left + btn.width / 2, btn.top + btn.height / 2);
		expect(
			hit && settingsButton().contains(hit),
			'the point at the centre of Settings does not hit Settings'
		).toBe(true);
	});

	it('expanded bar: Settings is still above the bar and still hittable', async () => {
		render(Harness);
		activityStore.recentGenerations = [storedImage('img-1'), storedImage('img-2')];
		activityStore.isBarVisible = true;
		activityStore.isExpanded = true;
		await flush();

		const bar = activityBar().getBoundingClientRect();
		const btn = settingsButton().getBoundingClientRect();

		expect(
			bar.height,
			'the expanded bar must be taller than the collapsed one for this to test anything'
		).toBeGreaterThan(60);
		expect(
			btn.bottom,
			`Settings (bottom ${btn.bottom}) is under the expanded activity bar (top ${bar.top})`
		).toBeLessThanOrEqual(bar.top);

		const hit = document.elementFromPoint(btn.left + btn.width / 2, btn.top + btn.height / 2);
		expect(
			hit && settingsButton().contains(hit),
			'the point at the centre of Settings does not hit Settings while the bar is expanded'
		).toBe(true);
	});

	it('no bar: the shell reserves nothing and Settings keeps the viewport floor', async () => {
		render(Harness);
		await flush();

		expect(document.querySelector('[data-testid="generation-activity-bar"]')).toBeNull();

		const reserved = getComputedStyle(document.documentElement).getPropertyValue(
			'--activity-bar-height'
		);
		expect(
			reserved.trim(),
			'an absent bar must reserve no space at all, or every screen loses a strip forever'
		).toBe('0px');

		const shell = document.querySelector<HTMLElement>('[data-app-shell]')!;
		const btn = settingsButton().getBoundingClientRect();
		expect(
			shell.getBoundingClientRect().bottom - btn.bottom,
			'Settings drifted away from the bottom of the shell with no bar present'
		).toBeLessThan(16);
	});

	it('the shell reservation collapses again when the bar is dismissed', async () => {
		render(Harness);
		activityStore.recentGenerations = [storedImage('img-1')];
		activityStore.isBarVisible = true;
		await flush();
		const withBar = settingsButton().getBoundingClientRect().bottom;

		activityStore.isBarVisible = false;
		activityStore.isExpanded = false;
		await flush();
		const withoutBar = settingsButton().getBoundingClientRect().bottom;

		expect(withoutBar, 'dismissing the bar did not give the reserved strip back').toBeGreaterThan(
			withBar
		);
		expect(
			getComputedStyle(document.documentElement).getPropertyValue('--activity-bar-height').trim()
		).toBe('0px');
	});
});

// ── The harness stands in for the real shell, so check the real shell ────────
describe('the production layout carries the hooks the harness stands in for', () => {
	const sources = import.meta.glob(
		'/src/{routes/+layout.svelte,app.css,lib/components/app/generation/GenerationActivityBar.svelte}',
		{ query: '?raw', import: 'default', eager: true }
	) as Record<string, string>;

	const read = (suffix: string) => {
		const key = Object.keys(sources).find((k) => k.endsWith(suffix));
		if (!key) throw new Error(`no source for ${suffix} (globbed: ${Object.keys(sources)})`);
		return sources[key];
	};

	it('+layout.svelte marks its full-viewport shell with data-app-shell', () => {
		expect(read('routes/+layout.svelte')).toContain('data-app-shell');
	});

	it('app.css reserves the bar height on that shell', () => {
		const css = read('app.css');
		expect(css).toContain('--activity-bar-height');
		expect(css).toMatch(/\[data-app-shell\]\s*\{[^}]*--activity-bar-height/);
	});

	it('the bar keeps clear of the mobile bottom nav', () => {
		// AppRailMobile is `fixed inset-x-0 bottom-0 z-50 h-14 md:hidden`, and it
		// is the only route to Settings on a phone. Same z-index, rendered first,
		// so a bar at bottom-0 covers it outright.
		expect(read('GenerationActivityBar.svelte')).toContain('bottom-14');
		expect(read('GenerationActivityBar.svelte')).toContain('md:bottom-0');
	});
});
