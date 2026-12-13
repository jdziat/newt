import { describe, it, expect, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { tick } from 'svelte';
import ForecastChartGrid from '$lib/components/app/forecast/ForecastChartGrid.svelte';
import type { ForecastResult, ForecastResponse } from '$lib/types/forecast';

const levels = [0.1, 0.5, 0.9];
const horizon = 3;

function makeResult(id: string, vals: (number | null)[]): ForecastResult {
	return {
		id,
		quantiles: {
			'0.1': vals.map((v) => (v != null ? v - 1 : null)),
			'0.5': vals,
			'0.9': vals.map((v) => (v != null ? v + 1 : null)),
		},
		mean: vals,
	};
}

const results: ForecastResponse = {
	horizon,
	quantile_levels: levels,
	forecasts: [
		makeResult('series-a', [1, 2, 3]),
		makeResult('series-b', [4, 5, 6]),
		makeResult('series-c', [7, 8, 9]),
	],
};

const historyBySeries: Record<string, (number | null)[]> = {
	'series-a': [0, 1, 2],
	'series-b': [3, 4, 5],
	'series-c': [6, 7, 8],
};

describe('ForecastChartGrid', () => {
	it('(f) 3-series fixture renders 3 cells with data-series-color attrs', async () => {
		const onExpand = vi.fn();
		render(ForecastChartGrid, { results, historyBySeries, quantileLevels: levels, horizon, onExpand });
		await tick();
		const cells = document.querySelectorAll('[data-series-color]');
		expect(cells.length).toBe(3);
	});

	it('(f) cells have distinct data-series-color attrs', async () => {
		const onExpand = vi.fn();
		render(ForecastChartGrid, { results, historyBySeries, quantileLevels: levels, horizon, onExpand });
		await tick();
		const colors = Array.from(document.querySelectorAll('[data-series-color]')).map((c) =>
			c.getAttribute('data-series-color')
		);
		expect(new Set(colors).size).toBe(3);
	});

	it('(f) cell click calls onExpand with the series id', async () => {
		const onExpand = vi.fn();
		render(ForecastChartGrid, { results, historyBySeries, quantileLevels: levels, horizon, onExpand });
		await tick();
		const cells = document.querySelectorAll('[data-series-color]');
		(cells[0] as HTMLElement).click();
		await tick();
		expect(onExpand).toHaveBeenCalledWith('series-a');
	});

	it('(g) all-NaN series cell shows "no data" text', async () => {
		const onExpand = vi.fn();
		const nanResults: ForecastResponse = {
			...results,
			forecasts: [
				results.forecasts[0],
				results.forecasts[1],
				makeResult('series-nan', [null, null, null]),
			],
		};
		const nanHistory = { ...historyBySeries, 'series-nan': [null, null, null] };
		render(ForecastChartGrid, {
			results: nanResults,
			historyBySeries: nanHistory,
			quantileLevels: levels,
			horizon,
			onExpand,
		});
		await tick();
		expect(document.body.textContent?.toLowerCase()).toContain('no data');
	});
});
