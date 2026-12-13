import { describe, it, expect, vi, beforeEach } from 'vitest';
import { forecastStore, forecastModelsStore } from '$lib/stores/forecast.svelte';
import type { ForecastResponse } from '$lib/types/forecast';

// ── Mock ForecastService so comparison tests don't hit the network ────────────
// vi.mock is hoisted; the factory runs before imports.  The existing initial-state
// tests never call ForecastService so mocking it here is safe for them.
vi.mock('$lib/services/forecast', () => ({
	ForecastService: {
		forecast: vi.fn()
	},
	ForecastModelsService: {
		getStatus: vi.fn(),
		load: vi.fn(),
		unload: vi.fn()
	},
	ForecastHttpError: class ForecastHttpError extends Error {
		status: number;
		constructor(message: string, status: number) {
			super(message);
			this.name = 'ForecastHttpError';
			this.status = status;
		}
	}
}));

import { ForecastService } from '$lib/services/forecast';

// Helper to reset all ForecastStore fields between tests
function resetForecastStore() {
	type W = Record<string, unknown>;
	const s = forecastStore as unknown as W;
	s.isForecasting = false;
	s.forecasts = null;
	s.error = null;
	s.errorKind = null;
	s.phase = null;
	s.lastRequest = null;
	s.baseForecasts = null;
	s.latencyMs = null;
	s.baseLatencyMs = null;
	s.compareError = null;
}

const SIMPLE_REQ = {
	horizon: 4,
	series: [{ id: 's1', role: 'target' as const, values: [1, 2, 3, 4, 5] }]
};

const PRIMARY_RESP: ForecastResponse = {
	horizon: 4,
	quantile_levels: [0.1, 0.5, 0.9],
	forecasts: [{ id: 's1', quantiles: { '0.1': [1, 2, 3, 4], '0.5': [2, 3, 4, 5], '0.9': [3, 4, 5, 6] }, mean: [2, 3, 4, 5] }],
	served_model: 'collection:col-1'
};

const BASE_RESP: ForecastResponse = {
	horizon: 4,
	quantile_levels: [0.1, 0.5, 0.9],
	forecasts: [{ id: 's1', quantiles: { '0.1': [0, 1, 2, 3], '0.5': [1, 2, 3, 4], '0.9': [2, 3, 4, 5] }, mean: [1, 2, 3, 4] }],
	served_model: 'base'
};

// ─── Existing initial-state tests ──────────────────────────────────────────────

describe('ForecastStore — initial state', () => {
	it('starts with null forecasts', () => {
		expect(forecastStore.forecasts).toBeNull();
	});

	it('starts with isForecasting = false', () => {
		expect(forecastStore.isForecasting).toBe(false);
	});

	it('starts with null error', () => {
		expect(forecastStore.error).toBeNull();
	});

	it('starts with null phase', () => {
		expect(forecastStore.phase).toBeNull();
	});

	it('starts with null lastRequest', () => {
		expect(forecastStore.lastRequest).toBeNull();
	});

	it('ignores concurrent forecast() call (single-flight)', async () => {
		// Manually flip isForecasting to simulate an in-flight request
		(forecastStore as unknown as { isForecasting: boolean }).isForecasting = true;
		// A second call should return immediately without error
		await forecastStore.forecast({
			horizon: 1,
			series: [{ id: 's1', role: 'target', values: [1] }]
		});
		// If we get here without error and isForecasting is still true, single-flight worked
		expect(forecastStore.isForecasting).toBe(true);
		// Reset
		(forecastStore as unknown as { isForecasting: boolean }).isForecasting = false;
	});
});

// ─── New comparison / latency fields ──────────────────────────────────────────

describe('ForecastStore — compare-with-base + latency', () => {
	beforeEach(() => {
		vi.mocked(ForecastService.forecast).mockReset();
		resetForecastStore();
	});

	it('(a) compareWithBase + collection → 2 sequential calls; baseForecasts populated', async () => {
		vi.mocked(ForecastService.forecast)
			.mockResolvedValueOnce(PRIMARY_RESP)
			.mockResolvedValueOnce(BASE_RESP);

		const req = { ...SIMPLE_REQ, collection: 'col-1' };
		await forecastStore.forecast(req, { compareWithBase: true });

		expect(ForecastService.forecast).toHaveBeenCalledTimes(2);
		// First call must include the collection
		const firstCall = vi.mocked(ForecastService.forecast).mock.calls[0][0];
		expect(firstCall.collection).toBe('col-1');
		// Second call must NOT have collection
		const secondCall = vi.mocked(ForecastService.forecast).mock.calls[1][0];
		expect(secondCall.collection).toBeUndefined();
		// Primary + base results set
		expect(forecastStore.forecasts).toEqual(PRIMARY_RESP);
		expect(forecastStore.baseForecasts).toEqual(BASE_RESP);
	});

	it('(b) base-call rejection → primary kept; compareError set; no throw', async () => {
		vi.mocked(ForecastService.forecast)
			.mockResolvedValueOnce(PRIMARY_RESP)
			.mockRejectedValueOnce(new Error('base timed out'));

		const req = { ...SIMPLE_REQ, collection: 'col-1' };
		// Must not throw
		await expect(forecastStore.forecast(req, { compareWithBase: true })).resolves.toBeUndefined();

		expect(forecastStore.forecasts).toEqual(PRIMARY_RESP);  // primary intact
		expect(forecastStore.baseForecasts).toBeNull();          // base not set
		expect(forecastStore.compareError).toBe('base timed out');
	});

	it('(c) compareWithBase without collection → single call only; baseForecasts stays null', async () => {
		vi.mocked(ForecastService.forecast).mockResolvedValueOnce(PRIMARY_RESP);

		// No collection in req
		await forecastStore.forecast(SIMPLE_REQ, { compareWithBase: true });

		expect(ForecastService.forecast).toHaveBeenCalledTimes(1);
		expect(forecastStore.baseForecasts).toBeNull();
	});

	it('(d) clearComparison() nulls base fields without touching primary', async () => {
		vi.mocked(ForecastService.forecast)
			.mockResolvedValueOnce(PRIMARY_RESP)
			.mockResolvedValueOnce(BASE_RESP);

		await forecastStore.forecast({ ...SIMPLE_REQ, collection: 'col-1' }, { compareWithBase: true });
		expect(forecastStore.baseForecasts).not.toBeNull();

		forecastStore.clearComparison();

		expect(forecastStore.baseForecasts).toBeNull();
		expect(forecastStore.baseLatencyMs).toBeNull();
		expect(forecastStore.compareError).toBeNull();
		// Primary still intact
		expect(forecastStore.forecasts).toEqual(PRIMARY_RESP);
	});

	it('(e) latencyMs is a non-negative number after a successful run', async () => {
		vi.mocked(ForecastService.forecast).mockResolvedValueOnce(PRIMARY_RESP);

		await forecastStore.forecast(SIMPLE_REQ);

		expect(typeof forecastStore.latencyMs).toBe('number');
		expect(forecastStore.latencyMs).toBeGreaterThanOrEqual(0);
	});

	it('(f) run-with-compare then run-without-compare → baseForecasts null after second run', async () => {
		// First run: compare enabled with a collection → baseForecasts populated
		vi.mocked(ForecastService.forecast)
			.mockResolvedValueOnce(PRIMARY_RESP)
			.mockResolvedValueOnce(BASE_RESP);

		await forecastStore.forecast({ ...SIMPLE_REQ, collection: 'col-1' }, { compareWithBase: true });
		expect(forecastStore.baseForecasts).toEqual(BASE_RESP);

		// Second run: no compareWithBase option → clearComparison fires at start → stale base gone
		vi.mocked(ForecastService.forecast).mockResolvedValueOnce(PRIMARY_RESP);
		await forecastStore.forecast(SIMPLE_REQ);

		expect(forecastStore.baseForecasts).toBeNull();
		expect(forecastStore.compareError).toBeNull();
		expect(forecastStore.baseLatencyMs).toBeNull();
	});

	it('(g) abort during base call → compareError null, baseForecasts null', async () => {
		// Primary resolves, base rejects with AbortError (mimics signal abort)
		vi.mocked(ForecastService.forecast)
			.mockResolvedValueOnce(PRIMARY_RESP)
			.mockRejectedValueOnce(new DOMException('The operation was aborted', 'AbortError'));

		const req = { ...SIMPLE_REQ, collection: 'col-1' };
		// Must not throw
		await expect(forecastStore.forecast(req, { compareWithBase: true })).resolves.toBeUndefined();

		// Primary result is kept
		expect(forecastStore.forecasts).toEqual(PRIMARY_RESP);
		// Abort is silent: no error, no stale base data
		expect(forecastStore.compareError).toBeNull();
		expect(forecastStore.baseForecasts).toBeNull();
	});
});

// ─── Existing models-store initial-state tests ────────────────────────────────

describe('ForecastModelsStore — initial state', () => {
	it('starts with modelLoaded = false', () => {
		expect(forecastModelsStore.modelLoaded).toBe(false);
	});

	it('starts with null loadedModel', () => {
		expect(forecastModelsStore.loadedModel).toBeNull();
	});

	it('starts with loading = false', () => {
		expect(forecastModelsStore.loading).toBe(false);
	});

	it('starts with null status', () => {
		expect(forecastModelsStore.status).toBeNull();
	});

	it('starts with null error', () => {
		expect(forecastModelsStore.error).toBeNull();
	});

	it('lastPath is a string (from localStorage or empty)', () => {
		expect(typeof forecastModelsStore.lastPath).toBe('string');
	});
});
