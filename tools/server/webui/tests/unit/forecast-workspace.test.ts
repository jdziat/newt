import { describe, expect, it } from 'vitest';
import {
	emptyForecastDraft,
	readForecastWorkspace,
	writeForecastWorkspace,
	type SavedForecast
} from '$lib/services/forecast-workspace';
const run: SavedForecast = {
	id: 'one',
	createdAt: '2026-09-11T00:00:00Z',
	draft: { ...emptyForecastDraft(), seriesValues: [1, null, 3] },
	request: { horizon: 1, series: [{ id: 'sales', role: 'target', values: [1, null, 3] }] },
	response: {
		horizon: 1,
		quantile_levels: [0.5],
		forecasts: [{ id: 'sales', mean: [4], quantiles: { '0.5': [4] } }]
	},
	baseResponse: null,
	latencyMs: 10,
	baseLatencyMs: null,
	compareError: null,
	modelPath: '/models/chronos.gguf'
};
describe('forecast workspace storage', () => {
	it('round trips missing values and full forecast provenance', () => {
		let value = '';
		expect(
			writeForecastWorkspace(
				{
					setItem: (_k, v) => {
						value = v;
					}
				},
				{ version: 1, draft: run.draft, runs: [run] }
			)
		).toBe(true);
		expect(readForecastWorkspace({ getItem: () => value })).toEqual({
			version: 1,
			draft: run.draft,
			runs: [run]
		});
	});
	it('recovers independently from corrupt drafts and malformed saved responses', () => {
		const data = readForecastWorkspace({
			getItem: () =>
				JSON.stringify({
					version: 1,
					draft: { seriesValues: 'bad' },
					runs: [{ ...run, response: { forecasts: [null] } }, run]
				})
		});
		expect(data.draft).toEqual(emptyForecastDraft());
		expect(data.runs).toEqual([run]);
	});
	it('handles inaccessible, invalid and quota-exhausted storage', () => {
		expect(
			readForecastWorkspace({
				getItem: () => {
					throw Error('blocked');
				}
			}).runs
		).toEqual([]);
		expect(readForecastWorkspace({ getItem: () => '{not json' }).draft).toEqual(
			emptyForecastDraft()
		);
		expect(
			writeForecastWorkspace(
				{
					setItem: () => {
						throw Error('quota');
					}
				},
				{ version: 1, draft: run.draft, runs: [run] }
			)
		).toBe(false);
	});
	it('bounds saved history without modifying stored quantiles', () => {
		const data = readForecastWorkspace({
			getItem: () =>
				JSON.stringify({
					version: 1,
					draft: run.draft,
					runs: Array.from({ length: 30 }, (_, i) => ({ ...run, id: String(i) }))
				})
		});
		expect(data.runs).toHaveLength(20);
		expect(data.runs[0].response).toEqual(run.response);
	});
});
