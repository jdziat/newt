import { describe, it, expect } from 'vitest';

// We import the pure function from the chart's <script module> block.
// Svelte 5 module exports are importable in node via the standard path.
import { buildQuantileBands } from '$lib/components/app/forecast/ForecastFanChart.svelte';

const Q3 = {
	'0.1': [1, 2, 3],
	'0.5': [5, 6, 7],
	'0.9': [9, 10, 11]
};

const Q5 = {
	'0.1': [1, 2],
	'0.25': [3, 4],
	'0.5': [5, 6],
	'0.75': [7, 8],
	'0.9': [9, 10]
};

const Q2 = {
	'0.1': [1, 2],
	'0.9': [9, 10]
};

const Q1 = {
	'0.5': [5, 6]
};

describe('buildQuantileBands', () => {
	it('returns 1 band for 3 levels (outer pair, median is line)', () => {
		const bands = buildQuantileBands(Q3, [0.1, 0.5, 0.9]);
		expect(bands).toHaveLength(1);
		expect(bands[0].lowerLevel).toBeCloseTo(0.1);
		expect(bands[0].upperLevel).toBeCloseTo(0.9);
	});

	it('returns 2 bands for 5 levels, ordered outer→inner', () => {
		const bands = buildQuantileBands(Q5, [0.1, 0.25, 0.5, 0.75, 0.9]);
		expect(bands).toHaveLength(2);
		// Outer band
		expect(bands[0].lowerLevel).toBeCloseTo(0.1);
		expect(bands[0].upperLevel).toBeCloseTo(0.9);
		// Inner band
		expect(bands[1].lowerLevel).toBeCloseTo(0.25);
		expect(bands[1].upperLevel).toBeCloseTo(0.75);
	});

	it('outer band is less opaque than inner band', () => {
		const bands = buildQuantileBands(Q5, [0.1, 0.25, 0.5, 0.75, 0.9]);
		expect(bands[0].opacity).toBeLessThan(bands[1].opacity);
	});

	it('returns 1 band for 2 levels', () => {
		const bands = buildQuantileBands(Q2, [0.1, 0.9]);
		expect(bands).toHaveLength(1);
		expect(bands[0].lowerLevel).toBeCloseTo(0.1);
		expect(bands[0].upperLevel).toBeCloseTo(0.9);
	});

	it('returns 0 bands for a single level (no pairing possible)', () => {
		const bands = buildQuantileBands(Q1, [0.5]);
		expect(bands).toHaveLength(0);
	});

	it('populates upper/lower arrays from the quantiles record', () => {
		const bands = buildQuantileBands(Q3, [0.1, 0.5, 0.9]);
		expect(bands[0].upper).toEqual([9, 10, 11]);
		expect(bands[0].lower).toEqual([1, 2, 3]);
	});

	it('handles unsorted input levels', () => {
		const bands = buildQuantileBands(Q3, [0.9, 0.1, 0.5]);
		expect(bands).toHaveLength(1);
		expect(bands[0].lowerLevel).toBeCloseTo(0.1);
		expect(bands[0].upperLevel).toBeCloseTo(0.9);
	});

	it('returns [] for empty levels', () => {
		const bands = buildQuantileBands({}, []);
		expect(bands).toHaveLength(0);
	});

	it('all opacities in [0,1]', () => {
		const bands = buildQuantileBands(Q5, [0.1, 0.25, 0.5, 0.75, 0.9]);
		for (const b of bands) {
			expect(b.opacity).toBeGreaterThan(0);
			expect(b.opacity).toBeLessThanOrEqual(1);
		}
	});
});
