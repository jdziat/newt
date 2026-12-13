/**
 * Task 5: ForecastWorkbench collapsible sidebar + header Run + Cmd/Ctrl+Enter
 *
 * Tests:
 * (a) chevron button toggles sidebar (aria-expanded + w-80 panel hidden when collapsed)
 * (b) collapsed state persists via localStorage key `forecast.sidebar`
 * (c) when collapsed, header Run button appears and calls the same handler
 * (d) Ctrl+Enter triggers run once, but NOT while isForecasting()
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { tick } from 'svelte';

// ── Hoisted mock handles ───────────────────────────────────────────────────────
const h = vi.hoisted(() => ({
	isForecasting: vi.fn().mockReturnValue(false),
	chronosModelLoaded: vi.fn().mockReturnValue(false),
	forecastFn: vi.fn().mockResolvedValue(undefined)
}));

// ── Mock forecast store ────────────────────────────────────────────────────────
vi.mock('$lib/stores/forecast.svelte', () => ({
	isForecasting: h.isForecasting,
	chronosModelLoaded: h.chronosModelLoaded,
	forecastStore: {
		forecast: h.forecastFn,
		cancel: vi.fn(),
		clearComparison: vi.fn(),
		forecasts: null,
		isForecasting: false,
		error: null,
		errorKind: null,
		phase: null,
		lastRequest: null,
		baseForecasts: null,
		latencyMs: null,
		baseLatencyMs: null,
		compareError: null
	},
	forecastModelsStore: {
		fetchStatus: vi.fn(),
		load: vi.fn(),
		unload: vi.fn(),
		lastPath: '',
		error: null,
		modelLoaded: false,
		loadedModel: null,
		loading: false,
		status: null
	},
	forecasts: vi.fn().mockReturnValue(null),
	baseForecasts: vi.fn().mockReturnValue(null),
	forecastError: vi.fn().mockReturnValue(null),
	forecastErrorKind: vi.fn().mockReturnValue(null),
	forecastPhase: vi.fn().mockReturnValue(null),
	forecastLastRequest: vi.fn().mockReturnValue(null),
	forecastLatencyMs: vi.fn().mockReturnValue(null),
	forecastBaseLatencyMs: vi.fn().mockReturnValue(null),
	forecastCompareError: vi.fn().mockReturnValue(null),
	chronosLoadedModel: vi.fn().mockReturnValue(null),
	isChronosLoading: vi.fn().mockReturnValue(false),
	chronosError: vi.fn().mockReturnValue(null),
	chronosLastPath: vi.fn().mockReturnValue(''),
	chronosStatus: vi.fn().mockReturnValue(null)
}));

// ── Mock collections service (used by ForecastControls.onMount) ────────────────
vi.mock('$lib/services/collections', () => ({
	CollectionsService: {
		listCollections: vi.fn().mockResolvedValue([]),
		streamJobEvents: vi.fn()
	},
	CollectionsHttpError: class CollectionsHttpError extends Error {
		status: number;
		constructor(message: string, status: number) {
			super(message);
			this.name = 'CollectionsHttpError';
			this.status = status;
		}
	}
}));

// ── Mock collections store (consumePendingForecast used by ForecastControls) ──
vi.mock('$lib/stores/collections.svelte', () => ({
	collectionsStore: {
		collections: [],
		activeId: null,
		pendingForecastCollectionId: null
	},
	consumePendingForecast: vi.fn().mockReturnValue(null)
}));

// ── Mock forecast validate to allow canRun=true when model loaded ──────────────
vi.mock('$lib/utils/forecast-validate', () => ({
	validateForecastInput: vi.fn().mockReturnValue({ ok: true, errors: [] })
}));

const LS_KEY = 'forecast.sidebar';

import ForecastWorkbench from '$lib/components/app/forecast/ForecastWorkbench/ForecastWorkbench.svelte';

// ── Helpers ────────────────────────────────────────────────────────────────────

async function clickToggle(container: Element) {
	const btn = container.querySelector('[data-testid="sidebar-toggle"]') as HTMLElement;
	expect(btn).toBeTruthy();
	btn.click();
	await tick();
}

// ── Test suites ────────────────────────────────────────────────────────────────

describe('ForecastWorkbench — sidebar collapse (Task 5)', () => {
	beforeEach(() => {
		localStorage.removeItem(LS_KEY);
		h.isForecasting.mockReturnValue(false);
		h.chronosModelLoaded.mockReturnValue(false);
		h.forecastFn.mockReset().mockResolvedValue(undefined);
	});

	afterEach(() => {
		localStorage.removeItem(LS_KEY);
	});

	// ── (a) Toggle ────────────────────────────────────────────────────────────────

	describe('(a) chevron toggle', () => {
		it('chevron button is present in the results header', async () => {
			const { container } = render(ForecastWorkbench);
			await tick();
			const toggle = container.querySelector('[data-testid="sidebar-toggle"]');
			expect(toggle).toBeTruthy();
		});

		it('sidebar panel is in DOM when expanded (default)', async () => {
			const { container } = render(ForecastWorkbench);
			await tick();
			const sidebar = container.querySelector('[data-testid="forecast-sidebar"]');
			expect(sidebar).toBeTruthy();
		});

		it('toggle button has aria-expanded=true when sidebar is open', async () => {
			const { container } = render(ForecastWorkbench);
			await tick();
			const toggle = container.querySelector('[data-testid="sidebar-toggle"]') as HTMLElement;
			expect(toggle.getAttribute('aria-expanded')).toBe('true');
		});

		it('clicking toggle hides the w-80 sidebar panel (CSS hidden, still in DOM)', async () => {
			// The panel must remain in the DOM so ForecastControls stays mounted and
			// form state survives the toggle.  Visibility is the product requirement.
			const { container } = render(ForecastWorkbench);
			await tick();
			await clickToggle(container);
			const sidebar = container.querySelector('[data-testid="forecast-sidebar"]') as HTMLElement;
			expect(sidebar).toBeTruthy();
			expect(sidebar.classList.contains('hidden')).toBe(true);
		});

		it('toggle button has aria-expanded=false after collapsing', async () => {
			const { container } = render(ForecastWorkbench);
			await tick();
			await clickToggle(container);
			const toggle = container.querySelector('[data-testid="sidebar-toggle"]') as HTMLElement;
			expect(toggle.getAttribute('aria-expanded')).toBe('false');
		});

		it('clicking toggle again re-expands the sidebar', async () => {
			const { container } = render(ForecastWorkbench);
			await tick();
			await clickToggle(container);
			await clickToggle(container);
			const sidebar = container.querySelector('[data-testid="forecast-sidebar"]') as HTMLElement;
			expect(sidebar).toBeTruthy();
			expect(sidebar.classList.contains('hidden')).toBe(false);
		});

		it('form state survives sidebar collapse → expand cycle (T5 reviewer finding 2)', async () => {
			// This test FAILS against the old two-placement structure: collapsing
			// previously destroyed the sidebar ForecastControls and recreated a fresh
			// sr-only instance (blank state), then expanding created yet another fresh
			// instance — state was gone.  The CSS-hidden approach keeps the single
			// instance mounted, so state is preserved across any number of toggles.
			const { container } = render(ForecastWorkbench);
			await tick();

			// Locate the Series ID input inside the always-mounted ForecastControls
			const seriesIdInput = container.querySelector('#series-id-input') as HTMLInputElement;
			expect(seriesIdInput).toBeTruthy();

			// Mutate a piece of form state via the DOM (simulates user typing)
			seriesIdInput.value = 'state-survival-marker';
			seriesIdInput.dispatchEvent(new Event('input', { bubbles: true }));
			await tick();

			// Verify the mutation is visible before toggling
			expect(
				(container.querySelector('#series-id-input') as HTMLInputElement)?.value
			).toBe('state-survival-marker');

			// Collapse then re-expand — ForecastControls must stay mounted throughout
			await clickToggle(container); // collapse
			await clickToggle(container); // expand

			// State must have survived
			const inputAfter = container.querySelector('#series-id-input') as HTMLInputElement;
			expect(inputAfter?.value).toBe('state-survival-marker');
		});
	});

	// ── (b) localStorage persistence ──────────────────────────────────────────────

	describe('(b) localStorage persistence', () => {
		it('writes "collapsed" to localStorage when sidebar is collapsed', async () => {
			const { container } = render(ForecastWorkbench);
			await tick();
			await clickToggle(container);
			expect(localStorage.getItem(LS_KEY)).toBe('collapsed');
		});

		it('removes the key from localStorage when sidebar is re-expanded', async () => {
			const { container } = render(ForecastWorkbench);
			await tick();
			await clickToggle(container); // collapse → writes key
			await clickToggle(container); // expand → removes key
			expect(localStorage.getItem(LS_KEY)).toBeNull();
		});

		it('starts collapsed when localStorage key is "collapsed" on mount', async () => {
			// Sidebar is hidden via CSS (display:none), not absent from DOM
			localStorage.setItem(LS_KEY, 'collapsed');
			const { container } = render(ForecastWorkbench);
			await tick();
			const sidebar = container.querySelector('[data-testid="forecast-sidebar"]') as HTMLElement;
			expect(sidebar).toBeTruthy();
			expect(sidebar.classList.contains('hidden')).toBe(true);
		});

		it('starts expanded when localStorage key is absent on mount', async () => {
			// Key is absent (cleared in beforeEach)
			const { container } = render(ForecastWorkbench);
			await tick();
			const sidebar = container.querySelector('[data-testid="forecast-sidebar"]');
			expect(sidebar).toBeTruthy();
		});

		it('toggle button aria-expanded reflects persisted "collapsed" state on mount', async () => {
			localStorage.setItem(LS_KEY, 'collapsed');
			const { container } = render(ForecastWorkbench);
			await tick();
			const toggle = container.querySelector('[data-testid="sidebar-toggle"]') as HTMLElement;
			expect(toggle.getAttribute('aria-expanded')).toBe('false');
		});
	});

	// ── (c) Header Run button when collapsed ──────────────────────────────────────

	describe('(c) header Run button when collapsed', () => {
		it('header Run button is absent when sidebar is expanded', async () => {
			const { container } = render(ForecastWorkbench);
			await tick();
			const btn = container.querySelector('[data-testid="header-run-btn"]');
			expect(btn).toBeNull();
		});

		it('header Run button appears when sidebar is collapsed', async () => {
			const { container } = render(ForecastWorkbench);
			await tick();
			await clickToggle(container);
			const btn = container.querySelector('[data-testid="header-run-btn"]');
			expect(btn).toBeTruthy();
		});

		it('header Run button appears when sidebar starts collapsed (localStorage)', async () => {
			localStorage.setItem(LS_KEY, 'collapsed');
			const { container } = render(ForecastWorkbench);
			await tick();
			const btn = container.querySelector('[data-testid="header-run-btn"]');
			expect(btn).toBeTruthy();
		});

		it('clicking header Run button triggers forecastStore.forecast when canRun is true', async () => {
			// Enable canRun by mocking model loaded (validate is already mocked to ok:true)
			h.chronosModelLoaded.mockReturnValue(true);
			h.isForecasting.mockReturnValue(false);

			const { container } = render(ForecastWorkbench);
			await tick();
			await clickToggle(container); // collapse → header Run appears
			await tick();

			const btn = container.querySelector('[data-testid="header-run-btn"]') as HTMLButtonElement;
			expect(btn).toBeTruthy();

			btn.click();
			await tick();

			// run() → runForecast() → forecastStore.forecast()
			expect(h.forecastFn).toHaveBeenCalledTimes(1);
		});

		it('header Run button is disabled when canRun is false (no model)', async () => {
			h.chronosModelLoaded.mockReturnValue(false);
			const { container } = render(ForecastWorkbench);
			await tick();
			await clickToggle(container);
			await tick();

			const btn = container.querySelector('[data-testid="header-run-btn"]') as HTMLButtonElement;
			expect(btn).toBeTruthy();
			expect(btn.disabled).toBe(true);
		});
	});

	// ── (d) Ctrl+Enter shortcut ───────────────────────────────────────────────────

	describe('(d) Cmd/Ctrl+Enter keyboard shortcut', () => {
		it('Ctrl+Enter does NOT trigger run while isForecasting() is true', async () => {
			h.chronosModelLoaded.mockReturnValue(true);
			h.isForecasting.mockReturnValue(true); // guard

			render(ForecastWorkbench);
			await tick();

			window.dispatchEvent(
				new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true })
			);
			await tick();

			expect(h.forecastFn).not.toHaveBeenCalled();
		});

		it('Meta+Enter does NOT trigger run while isForecasting() is true', async () => {
			h.chronosModelLoaded.mockReturnValue(true);
			h.isForecasting.mockReturnValue(true);

			render(ForecastWorkbench);
			await tick();

			window.dispatchEvent(
				new KeyboardEvent('keydown', { key: 'Enter', metaKey: true, bubbles: true })
			);
			await tick();

			expect(h.forecastFn).not.toHaveBeenCalled();
		});

		it('Ctrl+Enter triggers run once when not forecasting and canRun is true', async () => {
			h.chronosModelLoaded.mockReturnValue(true);
			h.isForecasting.mockReturnValue(false);

			render(ForecastWorkbench);
			await tick();

			window.dispatchEvent(
				new KeyboardEvent('keydown', {
					key: 'Enter',
					ctrlKey: true,
					bubbles: true,
					cancelable: true
				})
			);
			await tick();

			expect(h.forecastFn).toHaveBeenCalledTimes(1);
		});

		it('plain Enter without Ctrl/Meta does not trigger run', async () => {
			h.chronosModelLoaded.mockReturnValue(true);
			h.isForecasting.mockReturnValue(false);

			render(ForecastWorkbench);
			await tick();

			window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
			await tick();

			expect(h.forecastFn).not.toHaveBeenCalled();
		});

		it('Ctrl+Enter is ignored (no run called) when canRun is false', async () => {
			h.chronosModelLoaded.mockReturnValue(false); // canRun = false
			h.isForecasting.mockReturnValue(false);

			render(ForecastWorkbench);
			await tick();

			window.dispatchEvent(
				new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true })
			);
			await tick();

			expect(h.forecastFn).not.toHaveBeenCalled();
		});
	});
});
