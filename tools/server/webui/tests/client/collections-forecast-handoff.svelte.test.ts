import { forecastWorkspace } from '$lib/stores/forecast-workspace.svelte';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import {
	collectionsStore,
	setPendingForecast,
	consumePendingForecast
} from '$lib/stores/collections.svelte';
import ForecastControls from '$lib/components/app/forecast/ForecastControls.svelte';
import { toast } from 'svelte-sonner';
import { forecastStore, chronosModelLoaded } from '$lib/stores/forecast.svelte';

// ── Mock services ─────────────────────────────────────────────────────────────

vi.mock('$lib/services/collections', () => ({
	CollectionsService: {
		listCollections: vi.fn().mockResolvedValue([
			{
				id: 'col-abc',
				name: 'My Collection',
				base_model: 'chronos2-bolt',
				created_at: '2024-01-01T00:00:00Z'
			},
			{
				id: 'col-def',
				name: 'Other Collection',
				base_model: 'chronos2-bolt',
				created_at: '2024-01-02T00:00:00Z'
			}
		])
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

vi.mock('$lib/stores/forecast.svelte', () => ({
	forecastStore: { forecast: vi.fn(), cancel: vi.fn(), forecasts: null, clearComparison: vi.fn() },
	forecastModelsStore: {
		fetchStatus: vi.fn(),
		load: vi.fn(),
		unload: vi.fn(),
		lastPath: '',
		error: null
	},
	chronosModelLoaded: vi.fn().mockReturnValue(false),
	isForecasting: vi.fn().mockReturnValue(false),
	forecastError: vi.fn().mockReturnValue(null),
	chronosLoadedModel: vi.fn().mockReturnValue(null),
	isChronosLoading: vi.fn().mockReturnValue(false)
}));

// Mock svelte-sonner to capture toast calls without side effects.
// NOTE: vi.mock is hoisted so we can't reference external variables in the factory.
// Instead, we mock with vi.fn() and import the mocked module to spy on calls.
vi.mock('svelte-sonner', () => ({
	toast: {
		warning: vi.fn(),
		error: vi.fn(),
		success: vi.fn()
	}
}));

// ── Signal unit tests ─────────────────────────────────────────────────────────

describe('setPendingForecast / consumePendingForecast — one-shot signal', () => {
	beforeEach(() => {
		forecastWorkspace.replaceDraft();
		// Reset the store signal between tests
		collectionsStore.pendingForecastCollectionId = null;
	});

	it('returns null when nothing has been set', () => {
		expect(consumePendingForecast()).toBeNull();
	});

	it('set → consume returns the id', () => {
		setPendingForecast('col-abc');
		expect(consumePendingForecast()).toBe('col-abc');
	});

	it('is one-shot: second consume returns null', () => {
		setPendingForecast('col-abc');
		consumePendingForecast(); // first consume
		expect(consumePendingForecast()).toBeNull(); // second is null
	});

	it('overwriting with a new id works correctly', () => {
		setPendingForecast('col-abc');
		setPendingForecast('col-def'); // overwrite
		expect(consumePendingForecast()).toBe('col-def');
		expect(consumePendingForecast()).toBeNull();
	});
});

// ── Component integration test ────────────────────────────────────────────────

describe('ForecastControls — preselects collection on mount when pending id is set', () => {
	beforeEach(() => {
		forecastWorkspace.replaceDraft();
		collectionsStore.pendingForecastCollectionId = null;
		vi.clearAllMocks();
	});

	it('renders without throwing', () => {
		expect(() => render(ForecastControls)).not.toThrow();
	});

	it('preselects the collection that matches the pending id after mount', async () => {
		// Set a pending id before mounting
		setPendingForecast('col-abc');

		render(ForecastControls);

		// Wait for onMount async to complete (listCollections mock resolves immediately)
		// After mount the signal should have been consumed (reset to null)
		await vi.waitFor(
			() => {
				expect(collectionsStore.pendingForecastCollectionId).toBeNull();
			},
			{ timeout: 2000 }
		);
	});

	it('model-select has the preselected collection id after mount', async () => {
		setPendingForecast('col-abc');

		const screen = render(ForecastControls);

		// The <select data-testid="model-select"> value is set after await loadCollections().
		// We wait for it reactively rather than waiting on the consumed signal
		// (which is cleared BEFORE the fetch, so could resolve too early).
		const select = screen.getByTestId('model-select');
		await vi.waitFor(
			() => {
				expect((select.element() as HTMLSelectElement).value).toBe('col-abc');
			},
			{ timeout: 2000 }
		);
	});

	it('does not preselect when pending id is not in the collections list', async () => {
		setPendingForecast('col-unknown');

		render(ForecastControls);

		// After mount the signal should still be consumed (even when id not found)
		await vi.waitFor(
			() => {
				expect(collectionsStore.pendingForecastCollectionId).toBeNull();
			},
			{ timeout: 2000 }
		);
	});

	it('shows a warning toast when pending id is not found in collections list', async () => {
		setPendingForecast('col-unknown');

		render(ForecastControls);

		// Wait for toast.warning to be called (fires after await loadCollections())
		await vi.waitFor(
			() => {
				expect(vi.mocked(toast.warning)).toHaveBeenCalledOnce();
			},
			{ timeout: 2000 }
		);
	});

	it('does not consume on a plain visit (no pending id set)', async () => {
		// No setPendingForecast call — signal starts null
		render(ForecastControls);

		// Signal should remain null
		await new Promise((r) => setTimeout(r, 100));
		expect(collectionsStore.pendingForecastCollectionId).toBeNull();
		// No toast warning
		expect(vi.mocked(toast.warning)).not.toHaveBeenCalled();
	});
});

// ── Base-model fallback warning toast ─────────────────────────────────────────

/**
 * These tests verify that `runForecast()` emits a toast.warning when the user
 * selected a collection but the server silently fell back to the base model
 * (served_model === 'base').  Three cases must pass:
 *   1. collection selected + served_model='base'  → toast fires
 *   2. no collection selected + served_model='base' → no toast
 *   3. collection selected + served_model='collection:…' → no toast
 */
describe('ForecastControls — base-model fallback warning toast', () => {
	beforeEach(() => {
		forecastWorkspace.replaceDraft();
		collectionsStore.pendingForecastCollectionId = null;
		vi.clearAllMocks();
		// Restore sensible defaults so each toast test starts clean
		vi.mocked(chronosModelLoaded).mockReturnValue(false);
		(forecastStore as unknown as { forecasts: unknown }).forecasts = null;
	});

	it('emits warning toast when collection selected and served_model is base', async () => {
		// Model is loaded so canRun can become true
		vi.mocked(chronosModelLoaded).mockReturnValue(true);
		// Forecast resolves and server reports it used the base model
		vi.mocked(forecastStore.forecast).mockImplementation(async () => {
			(forecastStore as unknown as { forecasts: unknown }).forecasts = {
				served_model: 'base',
				forecasts: [],
				horizon: 16,
				quantile_levels: [0.5]
			};
		});

		// Pre-select a collection via the one-shot signal
		setPendingForecast('col-abc');
		const screen = render(ForecastControls);

		// Wait for the collection to be preselected in the <select>
		const select = screen.getByTestId('model-select');
		await vi.waitFor(
			() => {
				expect((select.element() as HTMLSelectElement).value).toBe('col-abc');
			},
			{ timeout: 2000 }
		);

		// Populate series via the exported applySample() so clientValidation passes
		// eslint-disable-next-line @typescript-eslint/no-explicit-any
		(screen.component as any).applySample({
			targetValues: [1, 2, 3, 4, 5],
			targetId: 'series-1',
			horizon: 16
		});

		// Wait for the Run button to become enabled (canRun = true)
		const btn = screen.getByText(/Run forecast/i);
		await vi.waitFor(
			() => {
				expect((btn.element() as HTMLButtonElement).disabled).toBe(false);
			},
			{ timeout: 2000 }
		);

		// Click Run and wait for the async forecast + toast
		await btn.click();

		await vi.waitFor(
			() => {
				expect(vi.mocked(toast.warning)).toHaveBeenCalledWith(
					expect.stringContaining("collection 'My Collection'")
				);
			},
			{ timeout: 2000 }
		);
	});

	it('does NOT emit warning when no collection selected and served_model is base', async () => {
		vi.mocked(chronosModelLoaded).mockReturnValue(true);
		vi.mocked(forecastStore.forecast).mockImplementation(async () => {
			(forecastStore as unknown as { forecasts: unknown }).forecasts = {
				served_model: 'base',
				forecasts: [],
				horizon: 16,
				quantile_levels: [0.5]
			};
		});

		// No collection preselected — the <select> stays on '' (Base model)
		const screen = render(ForecastControls);

		// eslint-disable-next-line @typescript-eslint/no-explicit-any
		(screen.component as any).applySample({
			targetValues: [1, 2, 3, 4, 5],
			targetId: 'series-1',
			horizon: 16
		});

		const btn = screen.getByText(/Run forecast/i);
		await vi.waitFor(
			() => {
				expect((btn.element() as HTMLButtonElement).disabled).toBe(false);
			},
			{ timeout: 2000 }
		);

		await btn.click();

		// Small settling delay then assert no base-model toast
		await new Promise((r) => setTimeout(r, 200));
		expect(vi.mocked(toast.warning)).not.toHaveBeenCalled();
	});

	it('does NOT emit warning when collection selected and served_model matches collection', async () => {
		vi.mocked(chronosModelLoaded).mockReturnValue(true);
		vi.mocked(forecastStore.forecast).mockImplementation(async () => {
			(forecastStore as unknown as { forecasts: unknown }).forecasts = {
				served_model: 'collection:col-abc',
				forecasts: [],
				horizon: 16,
				quantile_levels: [0.5]
			};
		});

		setPendingForecast('col-abc');
		const screen = render(ForecastControls);

		const select = screen.getByTestId('model-select');
		await vi.waitFor(
			() => {
				expect((select.element() as HTMLSelectElement).value).toBe('col-abc');
			},
			{ timeout: 2000 }
		);

		// eslint-disable-next-line @typescript-eslint/no-explicit-any
		(screen.component as any).applySample({
			targetValues: [1, 2, 3, 4, 5],
			targetId: 'series-1',
			horizon: 16
		});

		const btn = screen.getByText(/Run forecast/i);
		await vi.waitFor(
			() => {
				expect((btn.element() as HTMLButtonElement).disabled).toBe(false);
			},
			{ timeout: 2000 }
		);

		await btn.click();

		await new Promise((r) => setTimeout(r, 200));
		expect(vi.mocked(toast.warning)).not.toHaveBeenCalled();
	});
});
