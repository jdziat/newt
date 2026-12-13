import { describe, it, expect, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

// ── Mock mode-watcher (theme toggle button) ───────────────────────────────────
vi.mock('mode-watcher', () => ({
	mode: { current: 'light' },
	toggleMode: vi.fn(),
	ModeWatcher: vi.fn()
}));

// ── Mock $app/environment ─────────────────────────────────────────────────────
vi.mock('$app/environment', () => ({
	browser: true
}));

// ── Mock server store — both generation modes enabled ─────────────────────────
vi.mock('$lib/stores/server.svelte', () => ({
	supportsImageWorkspace: vi.fn().mockReturnValue(true),
	supportsVideoWorkspace: vi.fn().mockReturnValue(true)
}));

import AppRail from './fixtures/AppRailHarness.svelte';

const EXPECTED_HREFS = [
	'#/',
	'#/images',
	'#/videos',
	'#/gallery',
	'#/training',
	'#/forecast',
	'#/collections',
	'#/api-docs',
	'#/models'
];

describe('AppRail', () => {
	it('renders every enabled nav destination', () => {
		const screen = render(AppRail, { currentMode: 'forecast' });
		for (const href of EXPECTED_HREFS) {
			// Brand link also points at #/, so check at least one match per href.
			const links = screen.container.querySelectorAll(`a[href="${href}"]`);
			expect(links.length, `expected a rail link for ${href}`).toBeGreaterThan(0);
		}
	});

	it('marks the active route with aria-current="page" (exactly one)', () => {
		const screen = render(AppRail, { currentMode: 'forecast' });
		const active = screen.container.querySelectorAll('a[aria-current="page"]');
		expect(active.length).toBe(1);
		expect(active[0].getAttribute('href')).toBe('#/forecast');
	});

	it('renders a labelled Settings and theme toggle in the footer', () => {
		const screen = render(AppRail, { currentMode: 'chat' });
		expect(screen.container.querySelector('button[aria-label="Settings"]')).toBeTruthy();
		expect(screen.container.querySelector('button[aria-label="Toggle theme"]')).toBeTruthy();
	});
	// ── P3-1: THE LABEL MUST BE ON THE PAGE, NOT IN THE HOVER ────────────────
	//
	// Both reviews flagged the rail as icon-only. The accessible names were
	// already correct, so this was never a screen-reader defect -- it was a
	// touch-device defect: a tooltip needs a hover and a phone has none, so on a
	// tablet the eight destinations were eight unlabelled glyphs.
	//
	// THE BITE: delete the <span> and the first assertion fails. Restore the
	// tooltip-only arrangement by making the label `sr-only` and it fails too,
	// because an invisible label is exactly the state being fixed.
	describe('P3-1 — every destination carries a visible label', () => {
		it('renders text under every nav icon', () => {
			const screen = render(AppRail, { currentMode: 'chat' });
			const links = Array.from(
				screen.container.querySelectorAll('a[href^="#/"], a[href="#/"]')
			).filter((a) => a.querySelector('svg'));

			const labelled = links.filter((a) => {
				const span = a.querySelector('[data-testid="rail-label"]');
				return span !== null && (span.textContent ?? '').trim().length > 0;
			});

			// Every rail destination, plus the brand link which is deliberately
			// icon-only (it is a duplicate of Chat, not a ninth destination).
			expect(labelled.length, 'the rail is icon-only').toBe(EXPECTED_HREFS.length);
		});

		it('labels are never hidden from sight', () => {
			const screen = render(AppRail, { currentMode: 'chat' });
			for (const span of screen.container.querySelectorAll('[data-testid="rail-label"]')) {
				expect(span.className, 'a visually-hidden label is the defect, not the fix').not.toMatch(
					/sr-only|hidden/
				);
			}
		});

		it('labels the footer controls too', () => {
			const screen = render(AppRail, { currentMode: 'chat' });
			const text = Array.from(screen.container.querySelectorAll('[data-testid="rail-label"]')).map(
				(n) => (n.textContent ?? '').trim()
			);
			expect(text).toContain('Theme');
			expect(text).toContain('Settings');
		});

		it('every visible label fits the rail without truncating', () => {
			// The rail is 68px wide with padding; a label longer than about ten
			// characters at 10px would clip, and a clipped label reads as a bug.
			const screen = render(AppRail, { currentMode: 'chat' });
			for (const span of screen.container.querySelectorAll('[data-testid="rail-label"]')) {
				const label = (span.textContent ?? '').trim();
				expect(label.length, `"${label}" is too long for the rail`).toBeLessThanOrEqual(10);
				expect(label).not.toContain(' ');
			}
		});
	});
});
