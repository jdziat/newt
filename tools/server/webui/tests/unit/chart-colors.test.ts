import { describe, it, expect } from 'vitest';
import {
	CHART_PALETTE,
	seriesColor,
	PRIMARY,
	COMPARE,
	EVAL_COLOR,
	HISTORY,
	GRID,
	AXIS_TEXT,
	POPOVER_BG,
	POPOVER_BORDER,
	BAND_OPACITY_OUTER,
	BAND_OPACITY_INNER,
	MEDIAN_STROKE_WIDTH
} from '$lib/utils/chart-colors';

describe('chart-colors contract', () => {
	it('seriesColor(0) === var(--chart-1)', () => {
		expect(seriesColor(0)).toBe('var(--chart-1)');
	});

	it('seriesColor(5) cycles back to var(--chart-1)', () => {
		expect(seriesColor(5)).toBe('var(--chart-1)');
	});

	it('seriesColor(1) === var(--chart-2)', () => {
		expect(seriesColor(1)).toBe('var(--chart-2)');
	});

	it('seriesColor(4) === var(--chart-5)', () => {
		expect(seriesColor(4)).toBe('var(--chart-5)');
	});

	it('CHART_PALETTE has 5 entries', () => {
		expect(CHART_PALETTE).toHaveLength(5);
	});

	it('every CHART_PALETTE entry starts with var(-- and contains no hsl(', () => {
		for (const color of CHART_PALETTE) {
			expect(color).toMatch(/^var\(--/);
			expect(color).not.toContain('hsl(');
		}
	});

	it('PRIMARY is CHART_PALETTE[0]', () => {
		expect(PRIMARY).toBe(CHART_PALETTE[0]);
		expect(PRIMARY).toBe('var(--chart-1)');
	});

	it('COMPARE is CHART_PALETTE[1]', () => {
		expect(COMPARE).toBe(CHART_PALETTE[1]);
		expect(COMPARE).toBe('var(--chart-2)');
	});

	it('EVAL_COLOR is CHART_PALETTE[3]', () => {
		expect(EVAL_COLOR).toBe(CHART_PALETTE[3]);
		expect(EVAL_COLOR).toBe('var(--chart-4)');
	});

	it('HISTORY uses var(--foreground)', () => {
		expect(HISTORY).toBe('var(--foreground)');
		expect(HISTORY).not.toContain('hsl(');
	});

	it('GRID uses var(--border)', () => {
		expect(GRID).toBe('var(--border)');
		expect(GRID).not.toContain('hsl(');
	});

	it('AXIS_TEXT uses var(--muted-foreground)', () => {
		expect(AXIS_TEXT).toBe('var(--muted-foreground)');
		expect(AXIS_TEXT).not.toContain('hsl(');
	});

	it('POPOVER_BG uses var(--popover)', () => {
		expect(POPOVER_BG).toBe('var(--popover)');
		expect(POPOVER_BG).not.toContain('hsl(');
	});

	it('POPOVER_BORDER uses var(--border)', () => {
		expect(POPOVER_BORDER).toBe('var(--border)');
		expect(POPOVER_BORDER).not.toContain('hsl(');
	});

	it('BAND_OPACITY_OUTER is 0.15', () => {
		expect(BAND_OPACITY_OUTER).toBe(0.15);
	});

	it('BAND_OPACITY_INNER is 0.28', () => {
		expect(BAND_OPACITY_INNER).toBe(0.28);
	});

	it('MEDIAN_STROKE_WIDTH is 2', () => {
		expect(MEDIAN_STROKE_WIDTH).toBe(2);
	});

	it('no export contains hsl( prefix', () => {
		const stringExports = [HISTORY, GRID, AXIS_TEXT, POPOVER_BG, POPOVER_BORDER];
		for (const val of stringExports) {
			expect(val).not.toContain('hsl(');
		}
	});
});
