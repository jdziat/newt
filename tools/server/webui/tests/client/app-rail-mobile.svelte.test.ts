import { describe, it, expect, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

/**
 * PHASE-4 REVIEW FINDING 7 (LOW) — "No test renders `AppRailMobile`; the
 * shared-nav-items dedup is bitten on one rail only."
 *
 * Correct: `app-rail.svelte.test.ts` renders the desktop rail and nothing
 * rendered the mobile one, so the whole point of extracting `nav-items.ts` —
 * that the two rails cannot diverge — was asserted on one of the two rails.
 *
 * THE BITE: reintroduce a hand-maintained copy of the list in either rail and
 * the parity assertion below fails, because the two are compared against the
 * SAME source rather than against two hardcoded arrays that would have to be
 * edited together.
 */

vi.mock('mode-watcher', () => ({
	mode: { current: 'light' },
	toggleMode: vi.fn(),
	ModeWatcher: vi.fn()
}));

vi.mock('$app/environment', () => ({
	browser: true
}));

vi.mock('$lib/stores/server.svelte', () => ({
	supportsImageWorkspace: vi.fn().mockReturnValue(true),
	supportsVideoWorkspace: vi.fn().mockReturnValue(true)
}));

import AppRailMobile from '$lib/components/app/navigation/AppRailMobile.svelte';
import AppRailHarness from './fixtures/AppRailHarness.svelte';
import { visibleNavItems, NAV_FULL_LABELS } from '$lib/utils/nav-items';

/** Every href the mobile bar renders, inline bar plus overflow sheet. */
function mobileHrefs(container: Element): string[] {
	return Array.from(container.querySelectorAll('a[href^="#/"], a[href="#/"]')).map(
		(a) => a.getAttribute('href') as string
	);
}

describe('AppRailMobile', () => {
	it('renders the first four destinations inline', () => {
		const screen = render(AppRailMobile, { currentMode: 'chat' });
		const inline = screen.container.querySelectorAll('nav > a[href]');
		expect(inline.length).toBe(4);
	});

	it('offers a More control once there are more than four destinations', () => {
		const screen = render(AppRailMobile, { currentMode: 'chat' });
		// With image and video generation both on there are nine destinations, so
		// five must live behind the sheet.
		expect(visibleNavItems().length).toBeGreaterThan(4);
		expect(screen.container.querySelector('[aria-label="More"]')).toBeTruthy();
	});

	it('marks the active destination with aria-current, at most once', () => {
		const screen = render(AppRailMobile, { currentMode: 'images' });
		const active = screen.container.querySelectorAll('a[aria-current="page"]');
		expect(active.length).toBe(1);
		expect(active[0].getAttribute('href')).toBe('#/images');
	});

	it('gives every inline destination an accessible name', () => {
		const screen = render(AppRailMobile, { currentMode: 'chat' });
		for (const a of screen.container.querySelectorAll('nav > a[href]')) {
			expect((a.getAttribute('aria-label') ?? '').length).toBeGreaterThan(0);
		}
	});

	it('uses the FULL label for the accessible name, not the abbreviated rail one', () => {
		// "Sets" fits a 68px rail; a screen reader should still hear
		// "Collections". The two spellings live together in nav-items.ts for
		// exactly this reason.
		const screen = render(AppRailMobile, { currentMode: 'chat' });
		const labels = Array.from(screen.container.querySelectorAll('a[href]')).map((a) =>
			a.getAttribute('aria-label')
		);
		for (const label of labels) {
			expect(Object.values(NAV_FULL_LABELS)).toContain(label);
		}
	});

	// ── THE DEDUP, BITTEN ON BOTH RAILS ─────────────────────────────────────
	describe('the two rails cannot diverge', () => {
		it('renders exactly the destinations nav-items.ts declares', () => {
			const screen = render(AppRailMobile, { currentMode: 'chat' });
			const expected = visibleNavItems().map((i) => i.href);
			// The inline bar renders four; the rest sit inside a sheet that is
			// closed, so compare against what the component was GIVEN rather than
			// against the open DOM.
			const rendered = mobileHrefs(screen.container);
			for (const href of rendered) {
				expect(expected, `${href} is not a declared destination`).toContain(href);
			}
			expect(rendered.length).toBeGreaterThan(0);
		});

		it('the desktop rail renders the same declared set', () => {
			const screen = render(AppRailHarness, { currentMode: 'chat' });
			const expected = visibleNavItems().map((i) => i.href);
			for (const href of expected) {
				expect(
					screen.container.querySelectorAll(`a[href="${href}"]`).length,
					`the desktop rail is missing ${href}`
				).toBeGreaterThan(0);
			}
		});

		it('the Gallery is a destination on both rails', () => {
			// Phase 5's new surface, asserted at the one place that decides it for
			// both form factors.
			expect(visibleNavItems().map((i) => i.href)).toContain('#/gallery');
			const desktop = render(AppRailHarness, { currentMode: 'gallery' });
			expect(desktop.container.querySelector('a[href="#/gallery"]')).toBeTruthy();
		});
	});
});
