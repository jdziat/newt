/**
 * Tests for ForecastKpiStrip and ForecastFanChart base-overlay (Task 4).
 *
 * Fixture:  levels [0.1, 0.5, 0.9], horizon 4, one target series.
 *   p10 = [1, 2, 3, 4]   p90 = [3, 4, 5, 6]
 *   spread at each step  = [2, 2, 2, 2]
 *   mean spread          = 2
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { tick } from 'svelte';
import type { ForecastResponse, ForecastResult } from '$lib/types/forecast';

// ── Mock stores ───────────────────────────────────────────────────────────────
// We mock the entire forecast store module so the KPI strip component picks up
// fixture values without needing a running Chronos server.
vi.mock('$lib/stores/forecast.svelte', () => ({
	forecasts: vi.fn().mockReturnValue(null),
	isForecasting: vi.fn().mockReturnValue(false),
	baseForecasts: vi.fn().mockReturnValue(null),
	forecastLatencyMs: vi.fn().mockReturnValue(null),
	forecastBaseLatencyMs: vi.fn().mockReturnValue(null),
	forecastCompareError: vi.fn().mockReturnValue(null),
	forecastStore: { clearComparison: vi.fn() },
	// Remaining exports used by other components that may be imported indirectly
	forecastModelsStore: { fetchStatus: vi.fn(), load: vi.fn(), unload: vi.fn(), lastPath: '', error: null },
	chronosModelLoaded: vi.fn().mockReturnValue(false),
	forecastError: vi.fn().mockReturnValue(null),
	forecastErrorKind: vi.fn().mockReturnValue(null),
	forecastPhase: vi.fn().mockReturnValue(null),
	forecastLastRequest: vi.fn().mockReturnValue(null),
	chronosLoadedModel: vi.fn().mockReturnValue(null),
	isChronosLoading: vi.fn().mockReturnValue(false),
	chronosError: vi.fn().mockReturnValue(null),
	chronosLastPath: vi.fn().mockReturnValue(''),
	chronosStatus: vi.fn().mockReturnValue(null),
}));

vi.mock('$lib/services/collections', () => ({
	CollectionsService: {
		listCollections: vi.fn().mockResolvedValue([
			{ id: 'col-abc', name: 'My Collection', base_model: 'chronos2', created_at: '2024-01-01T00:00:00Z' }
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

import {
	forecasts,
	isForecasting,
	baseForecasts,
	forecastLatencyMs,
	forecastCompareError
} from '$lib/stores/forecast.svelte';

// ── Fixtures ──────────────────────────────────────────────────────────────────

const levels = [0.1, 0.5, 0.9];
const horizon = 4;

const PRIMARY_RESPONSE: ForecastResponse = {
	horizon,
	quantile_levels: levels,
	forecasts: [
		{
			id: 'series-1',
			quantiles: {
				'0.1': [1, 2, 3, 4],
				'0.5': [2, 3, 4, 5],
				'0.9': [3, 4, 5, 6]
			},
			mean: [2, 3, 4, 5]
		}
	],
	served_model: 'collection:col-abc'
};

// Expected spread = mean of (p90[i] - p10[i]) = mean of [2,2,2,2] = 2
const EXPECTED_SPREAD = 2;

const BASE_RESPONSE: ForecastResponse = {
	horizon,
	quantile_levels: levels,
	forecasts: [
		{
			id: 'series-1',
			quantiles: {
				'0.1': [0, 1, 2, 3],
				'0.5': [1, 2, 3, 4],
				'0.9': [2, 3, 4, 5]
			},
			mean: [1, 2, 3, 4]
		}
	],
	served_model: 'base'
};

const historyValues = [1, 2, 3, 4, 5, 6, 7, 8];
const forecastResult: ForecastResult = PRIMARY_RESPONSE.forecasts[0];

// ── ForecastKpiStrip tests ────────────────────────────────────────────────────

describe('ForecastKpiStrip', () => {
	beforeEach(() => {
		vi.mocked(forecasts).mockReturnValue(null);
		vi.mocked(isForecasting).mockReturnValue(false);
		vi.mocked(baseForecasts).mockReturnValue(null);
		vi.mocked(forecastLatencyMs).mockReturnValue(null);
		vi.mocked(forecastCompareError).mockReturnValue(null);
	});

	it('(kpi-a) absent when forecasts() is null and not forecasting', async () => {
		const { default: ForecastKpiStrip } = await import(
			'$lib/components/app/forecast/ForecastKpiStrip.svelte'
		);
		render(ForecastKpiStrip);
		// The strip element should not be present (or should be empty)
		const strip = document.querySelector('[data-testid="kpi-strip"]');
		expect(strip).toBeNull();
	});

	it('(kpi-b) shows skeleton row while isForecasting', async () => {
		vi.mocked(isForecasting).mockReturnValue(true);

		const { default: ForecastKpiStrip } = await import(
			'$lib/components/app/forecast/ForecastKpiStrip.svelte'
		);
		render(ForecastKpiStrip);
		await tick();

		const skeleton = document.querySelector('[data-testid="kpi-skeleton"]');
		expect(skeleton).not.toBeNull();
	});

	it('(kpi-c) renders Horizon, Series, Latency KPIs from fixture', async () => {
		vi.mocked(forecasts).mockReturnValue(PRIMARY_RESPONSE);
		vi.mocked(forecastLatencyMs).mockReturnValue(123);

		const { default: ForecastKpiStrip } = await import(
			'$lib/components/app/forecast/ForecastKpiStrip.svelte'
		);
		render(ForecastKpiStrip);
		await tick();

		const strip = document.querySelector('[data-testid="kpi-strip"]');
		expect(strip).not.toBeNull();

		// Horizon
		const horizonKpi = document.querySelector('[data-testid="kpi-horizon"]');
		expect(horizonKpi?.textContent).toContain('4');

		// Series count
		const seriesKpi = document.querySelector('[data-testid="kpi-series"]');
		expect(seriesKpi?.textContent).toContain('1');

		// Latency
		const latKpi = document.querySelector('[data-testid="kpi-latency"]');
		expect(latKpi?.textContent).toContain('123');
	});

	it('(kpi-d) Spread value matches hand-computed fixture (expect 2)', async () => {
		vi.mocked(forecasts).mockReturnValue(PRIMARY_RESPONSE);

		const { default: ForecastKpiStrip } = await import(
			'$lib/components/app/forecast/ForecastKpiStrip.svelte'
		);
		render(ForecastKpiStrip);
		await tick();

		const spreadKpi = document.querySelector('[data-testid="kpi-spread"]');
		// Compact format of 2 → "2" (or "2.00", but Intl compact trims trailing zeros)
		expect(spreadKpi?.textContent).toContain(EXPECTED_SPREAD.toString());
	});

	it('(kpi-e) Served label resolves collection id → friendly name', async () => {
		vi.mocked(forecasts).mockReturnValue(PRIMARY_RESPONSE); // served_model = 'collection:col-abc'

		const { default: ForecastKpiStrip } = await import(
			'$lib/components/app/forecast/ForecastKpiStrip.svelte'
		);
		render(ForecastKpiStrip);
		// Wait for async collection fetch
		await vi.waitFor(() => {
			const servedKpi = document.querySelector('[data-testid="kpi-served"]');
			expect(servedKpi?.textContent).toContain('My Collection');
		}, { timeout: 2000 });
	});

	it('(kpi-f) comparison KPIs appear when baseForecasts() is set', async () => {
		vi.mocked(forecasts).mockReturnValue(PRIMARY_RESPONSE);
		vi.mocked(baseForecasts).mockReturnValue(BASE_RESPONSE);

		const { default: ForecastKpiStrip } = await import(
			'$lib/components/app/forecast/ForecastKpiStrip.svelte'
		);
		render(ForecastKpiStrip);
		await tick();

		const baseSpread = document.querySelector('[data-testid="kpi-base-spread"]');
		expect(baseSpread).not.toBeNull();
	});
});

// ── ForecastFanChart — base overlay tests ────────────────────────────────────

describe('ForecastFanChart — base overlay (compare chip)', () => {
	it('(chart-a) no compare path when baseResult is not provided', async () => {
		const { default: ForecastFanChart } = await import(
			'$lib/components/app/forecast/ForecastFanChart.svelte'
		);
		render(ForecastFanChart, {
			historyValues,
			forecastResult,
			quantileLevels: levels,
			horizon
		});
		await tick();

		expect(document.querySelector('[data-testid="base-median-path"]')).toBeNull();
		expect(document.querySelector('[data-chip="compare"]')).toBeNull();
	});

	it('(chart-b) dashed compare path appears when baseResult is provided', async () => {
		const { default: ForecastFanChart } = await import(
			'$lib/components/app/forecast/ForecastFanChart.svelte'
		);
		render(ForecastFanChart, {
			historyValues,
			forecastResult,
			quantileLevels: levels,
			horizon,
			baseResult: BASE_RESPONSE
		});
		await tick();

		const path = document.querySelector('[data-testid="base-median-path"]');
		expect(path).not.toBeNull();
		// Must be dashed
		expect(path?.getAttribute('stroke-dasharray')).toBeTruthy();
		// Must use COMPARE color (var(--chart-2))
		expect(path?.getAttribute('stroke')).toBe('var(--chart-2)');
	});

	it('(chart-c) compare chip present and default on when baseResult provided', async () => {
		const { default: ForecastFanChart } = await import(
			'$lib/components/app/forecast/ForecastFanChart.svelte'
		);
		render(ForecastFanChart, {
			historyValues,
			forecastResult,
			quantileLevels: levels,
			horizon,
			baseResult: BASE_RESPONSE
		});
		await tick();

		const chip = document.querySelector('[data-chip="compare"]');
		expect(chip).not.toBeNull();
		expect(chip?.getAttribute('aria-pressed')).toBe('true');
	});

	it('(chart-d) clicking compare chip hides the base-median path', async () => {
		const { default: ForecastFanChart } = await import(
			'$lib/components/app/forecast/ForecastFanChart.svelte'
		);
		render(ForecastFanChart, {
			historyValues,
			forecastResult,
			quantileLevels: levels,
			horizon,
			baseResult: BASE_RESPONSE
		});
		await tick();

		// Path present initially
		expect(document.querySelector('[data-testid="base-median-path"]')).not.toBeNull();

		// Toggle the compare chip off
		const chip = document.querySelector('[data-chip="compare"]') as HTMLElement;
		chip.click();
		await tick();

		// Path must be gone
		expect(document.querySelector('[data-testid="base-median-path"]')).toBeNull();
		expect(chip.getAttribute('aria-pressed')).toBe('false');
	});
});
