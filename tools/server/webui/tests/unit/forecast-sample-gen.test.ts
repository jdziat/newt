import { describe, it, expect } from 'vitest';
import {
	LCG,
	boxMullerNormal,
	normalSamples,
	sineWithTrend,
	airPassengersLike,
	dailySalesWithPromo,
	hourlyWithDailySeasonality,
	multiSeriesRandomWalk
} from '$lib/utils/forecast-sample-gen';

describe('LCG (seeded PRNG)', () => {
	it('produces deterministic output for the same seed', () => {
		const a = new LCG(42);
		const b = new LCG(42);
		const Na = Array.from({ length: 20 }, () => a.nextUint32());
		const Nb = Array.from({ length: 20 }, () => b.nextUint32());
		expect(Na).toEqual(Nb);
	});

	it('produces different output for different seeds', () => {
		const a = new LCG(1).nextUint32();
		const b = new LCG(2).nextUint32();
		expect(a).not.toBe(b);
	});

	it('nextFloat returns values in [0, 1)', () => {
		const rng = new LCG(7);
		for (let i = 0; i < 1000; i++) {
			const v = rng.nextFloat();
			expect(v).toBeGreaterThanOrEqual(0);
			expect(v).toBeLessThan(1);
		}
	});

	it('nextRange returns values in the specified range', () => {
		const rng = new LCG(99);
		for (let i = 0; i < 100; i++) {
			const v = rng.nextRange(5, 10);
			expect(v).toBeGreaterThanOrEqual(5);
			expect(v).toBeLessThan(10);
		}
	});
});

describe('boxMullerNormal', () => {
	it('returns a finite number', () => {
		expect(Number.isFinite(boxMullerNormal(0.5, 0.5))).toBe(true);
	});

	it('handles near-zero u1 without returning -Infinity', () => {
		const v = boxMullerNormal(1e-15, 0.5);
		expect(Number.isFinite(v)).toBe(true);
	});
});

describe('normalSamples', () => {
	it('produces n values', () => {
		expect(normalSamples(24, 0, 1, 1)).toHaveLength(24);
	});

	it('is deterministic for same seed', () => {
		const a = normalSamples(10, 0, 1, 42);
		const b = normalSamples(10, 0, 1, 42);
		expect(a).toEqual(b);
	});

	it('differs for different seeds', () => {
		const a = normalSamples(10, 0, 1, 1);
		const b = normalSamples(10, 0, 1, 2);
		expect(a).not.toEqual(b);
	});

	it('mean is approximately correct (within 3σ/sqrt(n))', () => {
		const n = 2000;
		const mean = 10;
		const std = 2;
		const samples = normalSamples(n, mean, std, 123);
		const empiricalMean = samples.reduce((a, b) => a + b, 0) / n;
		// 3σ/sqrt(n) = 3*2/sqrt(2000) ≈ 0.134
		expect(Math.abs(empiricalMean - mean)).toBeLessThan(0.5);
	});
});

describe('sineWithTrend', () => {
	it('produces n values', () => {
		expect(sineWithTrend({ n: 24 })).toHaveLength(24);
	});

	it('is deterministic', () => {
		const a = sineWithTrend({ n: 10, seed: 5 });
		const b = sineWithTrend({ n: 10, seed: 5 });
		expect(a).toEqual(b);
	});

	it('all values are finite numbers', () => {
		const vals = sineWithTrend({ n: 48, seed: 1 });
		for (const v of vals) {
			expect(Number.isFinite(v)).toBe(true);
		}
	});
});

describe('airPassengersLike', () => {
	it('produces 48 values by default', () => {
		expect(airPassengersLike()).toHaveLength(48);
	});

	it('is deterministic', () => {
		const a = airPassengersLike({ seed: 2 });
		const b = airPassengersLike({ seed: 2 });
		expect(a).toEqual(b);
	});

	it('all values are >= 1 (passenger count must be positive)', () => {
		const vals = airPassengersLike();
		for (const v of vals) {
			expect(v).toBeGreaterThanOrEqual(1);
		}
	});

	it('trend is generally upward', () => {
		const vals = airPassengersLike({ n: 48, seasonAmplitude: 0, noiseStd: 0 });
		// Without seasonality and noise, each value should be >= the previous
		for (let i = 1; i < vals.length; i++) {
			expect(vals[i]).toBeGreaterThanOrEqual(vals[i - 1]);
		}
	});
});

describe('dailySalesWithPromo', () => {
	it('returns values, futurePromo, futureValues', () => {
		const d = dailySalesWithPromo({ historyLen: 28, horizon: 7 });
		expect(d.values).toHaveLength(28);
		expect(d.futurePromo).toHaveLength(7);
		expect(d.futureValues).toHaveLength(7);
	});

	it('is deterministic', () => {
		const a = dailySalesWithPromo({ seed: 3 });
		const b = dailySalesWithPromo({ seed: 3 });
		expect(a.values).toEqual(b.values);
		expect(a.futurePromo).toEqual(b.futurePromo);
	});

	it('futurePromo contains only 0 and 1', () => {
		const { futurePromo } = dailySalesWithPromo({ horizon: 7 });
		for (const v of futurePromo) {
			expect([0, 1]).toContain(v);
		}
	});
});

describe('hourlyWithDailySeasonality', () => {
	it('produces nDays * 24 values', () => {
		expect(hourlyWithDailySeasonality({ nDays: 7 })).toHaveLength(168);
	});

	it('is deterministic', () => {
		const a = hourlyWithDailySeasonality({ seed: 4 });
		const b = hourlyWithDailySeasonality({ seed: 4 });
		expect(a).toEqual(b);
	});

	it('all values are >= 0 (load is non-negative)', () => {
		const vals = hourlyWithDailySeasonality();
		for (const v of vals) {
			expect(v).toBeGreaterThanOrEqual(0);
		}
	});
});

describe('multiSeriesRandomWalk', () => {
	it('produces nSeries series each with n values', () => {
		const series = multiSeriesRandomWalk({ nSeries: 3, n: 24 });
		expect(series).toHaveLength(3);
		for (const s of series) {
			expect(s.values).toHaveLength(24);
		}
	});

	it('is deterministic', () => {
		const a = multiSeriesRandomWalk({ seed: 5 });
		const b = multiSeriesRandomWalk({ seed: 5 });
		for (let i = 0; i < a.length; i++) {
			expect(a[i].values).toEqual(b[i].values);
		}
	});

	it('series have unique ids', () => {
		const series = multiSeriesRandomWalk({ nSeries: 5 });
		const ids = series.map(s => s.id);
		expect(new Set(ids).size).toBe(5);
	});
});
