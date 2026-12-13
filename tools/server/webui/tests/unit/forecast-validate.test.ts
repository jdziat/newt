import { describe, it, expect } from 'vitest';
import { validateForecastInput } from '$lib/utils/forecast-validate';
import type { ForecastRequest } from '$lib/types/forecast';

function minimalReq(overrides: Partial<ForecastRequest> = {}): ForecastRequest {
	return {
		horizon: 12,
		series: [{ id: 's1', role: 'target', values: [1, 2, 3, 4, 5] }],
		...overrides
	};
}

describe('validateForecastInput — valid inputs', () => {
	it('accepts a minimal valid request', () => {
		const r = validateForecastInput(minimalReq());
		expect(r.ok).toBe(true);
		expect(r.errors).toHaveLength(0);
	});

	it('accepts horizon = 1 (minimum)', () => {
		expect(validateForecastInput(minimalReq({ horizon: 1 })).ok).toBe(true);
	});

	it('accepts horizon = 1024 (maximum)', () => {
		expect(validateForecastInput(minimalReq({ horizon: 1024 })).ok).toBe(true);
	});

	it('accepts context_length = 8192 (maximum)', () => {
		expect(validateForecastInput(minimalReq({ context_length: 8192 })).ok).toBe(true);
	});

	it('accepts null values in series (missing data)', () => {
		const r = validateForecastInput(
			minimalReq({ series: [{ id: 's1', role: 'target', values: [1, null, 3] }] })
		);
		expect(r.ok).toBe(true);
	});

	it('accepts quantile_levels with valid values', () => {
		const r = validateForecastInput(minimalReq({ quantile_levels: [0.1, 0.5, 0.9] }));
		expect(r.ok).toBe(true);
	});

	it('accepts quantile_levels with 1 level', () => {
		expect(validateForecastInput(minimalReq({ quantile_levels: [0.5] })).ok).toBe(true);
	});

	it('accepts quantile_levels with 21 levels (maximum)', () => {
		const levels = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
			0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99];
		expect(validateForecastInput(minimalReq({ quantile_levels: levels })).ok).toBe(true);
	});

	it('accepts future_covariate with matching horizon', () => {
		const r = validateForecastInput({
			horizon: 3,
			series: [
				{ id: 'target', role: 'target', values: [1, 2, 3] },
				{ id: 'cov', role: 'future_covariate', values: [0, 0, 0], future: [1, 0, 1] }
			]
		});
		expect(r.ok).toBe(true);
	});
});

describe('validateForecastInput — horizon bounds', () => {
	it('rejects horizon = 0', () => {
		const r = validateForecastInput(minimalReq({ horizon: 0 }));
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.toLowerCase().includes('horizon'))).toBe(true);
	});

	it('rejects horizon = 1025 (above max)', () => {
		const r = validateForecastInput(minimalReq({ horizon: 1025 }));
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.includes('1025'))).toBe(true);
	});

	it('rejects horizon = 99999', () => {
		const r = validateForecastInput(minimalReq({ horizon: 99999 }));
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.toLowerCase().includes('horizon') || e.includes('99999'))).toBe(true);
	});

	it('rejects horizon = -1', () => {
		const r = validateForecastInput(minimalReq({ horizon: -1 }));
		expect(r.ok).toBe(false);
	});

	it('rejects non-integer horizon', () => {
		const r = validateForecastInput(minimalReq({ horizon: 1.5 }));
		expect(r.ok).toBe(false);
	});
});

describe('validateForecastInput — series validation', () => {
	it('rejects empty series array', () => {
		const r = validateForecastInput({ horizon: 12, series: [] });
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.includes('series'))).toBe(true);
	});

	it('rejects when no target series', () => {
		const r = validateForecastInput({
			horizon: 5,
			series: [{ id: 'cov', role: 'past_covariate', values: [1, 2, 3] }]
		});
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.toLowerCase().includes('target'))).toBe(true);
	});

	it('rejects NaN values in series', () => {
		const r = validateForecastInput(
			minimalReq({ series: [{ id: 's1', role: 'target', values: [1, NaN, 3] }] })
		);
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.toLowerCase().includes('nan') || e.toLowerCase().includes('infinity'))).toBe(true);
	});

	it('rejects Infinity values in series', () => {
		const r = validateForecastInput(
			minimalReq({ series: [{ id: 's1', role: 'target', values: [1, Infinity, 3] }] })
		);
		expect(r.ok).toBe(false);
	});

	it('rejects too many series (> MAX_SERIES = 64)', () => {
		const series = Array.from({ length: 65 }, (_, i) => ({
			id: `s${i}`,
			role: 'target' as const,
			values: [i]
		}));
		const r = validateForecastInput({ horizon: 1, series });
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.includes('64') || e.toLowerCase().includes('series'))).toBe(true);
	});

	it('rejects total cells > MAX_TOTAL_CELLS = 200000', () => {
		// One series with 200001 values
		const series = [{ id: 's1', role: 'target' as const, values: new Array(200001).fill(1) }];
		const r = validateForecastInput({ horizon: 1, series });
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.includes('200'))).toBe(true);
	});
});

describe('validateForecastInput — context_length', () => {
	it('rejects context_length = 0', () => {
		const r = validateForecastInput(minimalReq({ context_length: 0 }));
		expect(r.ok).toBe(false);
	});

	it('rejects context_length > 8192', () => {
		const r = validateForecastInput(minimalReq({ context_length: 8193 }));
		expect(r.ok).toBe(false);
	});
});

describe('validateForecastInput — quantile_levels', () => {
	it('rejects quantile_levels with more than 21 levels', () => {
		const levels = Array.from({ length: 22 }, (_, i) => (i + 1) / 23);
		const r = validateForecastInput(minimalReq({ quantile_levels: levels }));
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.includes('21'))).toBe(true);
	});

	it('rejects quantile 0 (out of range)', () => {
		const r = validateForecastInput(minimalReq({ quantile_levels: [0] }));
		expect(r.ok).toBe(false);
	});

	it('rejects quantile > 1 (out of range)', () => {
		const r = validateForecastInput(minimalReq({ quantile_levels: [0.5, 1.1] }));
		expect(r.ok).toBe(false);
	});

	it('rejects NaN quantile', () => {
		const r = validateForecastInput(minimalReq({ quantile_levels: [NaN] }));
		expect(r.ok).toBe(false);
	});

	it('accepts omitted quantile_levels (native 21)', () => {
		const r = validateForecastInput(minimalReq({ quantile_levels: undefined }));
		expect(r.ok).toBe(true);
	});
});

describe('validateForecastInput — future_covariate', () => {
	it('rejects future_covariate missing future array', () => {
		const r = validateForecastInput({
			horizon: 5,
			series: [
				{ id: 'target', role: 'target', values: [1, 2, 3] },
				{ id: 'cov', role: 'future_covariate', values: [0, 0, 0] }
			]
		});
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.toLowerCase().includes('future'))).toBe(true);
	});

	it('rejects future[] length != horizon', () => {
		const r = validateForecastInput({
			horizon: 5,
			series: [
				{ id: 'target', role: 'target', values: [1, 2, 3] },
				{ id: 'cov', role: 'future_covariate', values: [0, 0, 0], future: [1, 0] }
			]
		});
		expect(r.ok).toBe(false);
		expect(r.errors.some(e => e.includes('2') && e.includes('5'))).toBe(true);
	});
});
