/**
 * ApiDocsView + AppRail API tab
 *
 * Tests:
 * (a) ApiDocsView mounts with an iframe whose src contains /docs?theme=
 * (b) AppRail contains the API link (href="#/api-docs", aria-label="API")
 */
import { describe, it, expect, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

// ── Mock mode-watcher ─────────────────────────────────────────────────────────
vi.mock('mode-watcher', () => ({
	mode: { current: 'light' },
	toggleMode: vi.fn(),
	ModeWatcher: vi.fn()
}));

// ── Mock $app/environment ─────────────────────────────────────────────────────
vi.mock('$app/environment', () => ({
	browser: true
}));

// ── Mock server store (needed by ModeNav via imports) ─────────────────────────
vi.mock('$lib/stores/server.svelte', () => ({
	hasImageGeneration: vi.fn().mockReturnValue(false),
	hasVideoGeneration: vi.fn().mockReturnValue(false)
}));

import ApiDocsView from '$lib/components/app/docs/ApiDocsView.svelte';
import AppRail from './fixtures/AppRailHarness.svelte';

describe('ApiDocsView', () => {
	it('renders without throwing', () => {
		expect(() => render(ApiDocsView)).not.toThrow();
	});

	it('renders an iframe with src containing /docs?theme=', async () => {
		const screen = render(ApiDocsView);
		const iframe = screen.container.querySelector('iframe');
		expect(iframe).toBeTruthy();
		expect(iframe?.getAttribute('src')).toMatch(/\/docs\?theme=/);
	});

	it('renders a fallback link to /openapi.json', async () => {
		const screen = render(ApiDocsView);
		const link = screen.container.querySelector('a[href="/openapi.json"]');
		expect(link).toBeTruthy();
	});
});

describe('AppRail API tab', () => {
	it('contains an API navigation link', async () => {
		const screen = render(AppRail, { currentMode: 'chat' });
		const link = screen.container.querySelector('a[href="#/api-docs"]');
		expect(link).toBeTruthy();
	});

	// P3-1 CHANGED THIS DELIBERATELY, so the assertion was rewritten rather than
	// deleted. The rail now renders a visible text label under every icon, and it
	// has to be short enough to fit a 68px rail without truncating -- so the
	// on-screen word is "API" while the ACCESSIBLE name is the full destination.
	// A screen-reader user hearing "API" alone learns less than one hearing "API
	// Reference", so the two are allowed to differ; what must hold is that the
	// visible label is a prefix of the accessible one, or the accessible name
	// stops matching what the user can see and read out.
	it('API link shows "API" and is named "API Reference"', async () => {
		const screen = render(AppRail, { currentMode: 'chat' });
		const link = screen.container.querySelector('a[href="#/api-docs"]');
		const accessible = link?.getAttribute('aria-label');
		const visible = link?.querySelector('[data-testid="rail-label"]')?.textContent?.trim();

		expect(visible, 'the rail is icon-only again — P3-1 regressed').toBe('API');
		expect(accessible).toBe('API Reference');
		expect(
			accessible?.startsWith(visible ?? ''),
			'the accessible name must start with the words on screen, or the two describe different things'
		).toBe(true);
	});
});
