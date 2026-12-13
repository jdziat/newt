/**
 * Seeded deterministic pseudo-random generators for forecast samples.
 *
 * Uses a Linear Congruential Generator (LCG) as the base PRNG so samples are
 * deterministic (no Math.random()) and license-clean (no external libraries).
 * Box-Muller transform provides normally-distributed variates.
 *
 * LCG parameters: same as Numerical Recipes / glibc:
 *   X_{n+1} = (a * X_n + c) mod m
 *   a = 1664525, c = 1013904223, m = 2^32
 */

export class LCG {
	private state: number;

	constructor(seed: number = 42) {
		// Ensure seed is a positive 32-bit integer
		this.state = (seed >>> 0) || 1;
	}

	/** Returns the next 32-bit unsigned integer */
	nextUint32(): number {
		this.state = ((1664525 * this.state + 1013904223) >>> 0);
		return this.state;
	}

	/** Returns a float in [0, 1) */
	nextFloat(): number {
		return this.nextUint32() / 0x100000000;
	}

	/** Returns a float in [lo, hi) */
	nextRange(lo: number, hi: number): number {
		return lo + this.nextFloat() * (hi - lo);
	}
}

/**
 * Box-Muller transform: converts two uniform [0,1) samples to two
 * independent standard-normal samples. Returns only the first (z0).
 */
export function boxMullerNormal(u1: number, u2: number): number {
	// Avoid log(0)
	const safeU1 = Math.max(u1, 1e-10);
	return Math.sqrt(-2 * Math.log(safeU1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Generate n normally-distributed values from a seeded LCG.
 */
export function normalSamples(n: number, mean: number, std: number, seed: number): number[] {
	const rng = new LCG(seed);
	const result: number[] = [];
	for (let i = 0; i < n; i++) {
		const u1 = rng.nextFloat();
		const u2 = rng.nextFloat();
		result.push(mean + std * boxMullerNormal(u1, u2));
	}
	return result;
}

/**
 * Generate a sine+trend+noise series.
 *
 * value(t) = base + slope*t + amplitude*sin(2π*t/period) + noise
 */
export function sineWithTrend(opts: {
	n: number;
	base?: number;
	slope?: number;
	amplitude?: number;
	period?: number;
	noiseStd?: number;
	seed?: number;
}): number[] {
	const { n, base = 10, slope = 0.1, amplitude = 5, period = 12, noiseStd = 0.5, seed = 1 } = opts;
	const rng = new LCG(seed);
	return Array.from({ length: n }, (_, t) => {
		const u1 = rng.nextFloat();
		const u2 = rng.nextFloat();
		const noise = noiseStd * boxMullerNormal(u1, u2);
		return +(base + slope * t + amplitude * Math.sin((2 * Math.PI * t) / period) + noise).toFixed(3);
	});
}

/**
 * Generate an air-passengers-like multiplicative seasonal+trend series.
 * Monthly; base grows exponentially; seasonal multiplier applied.
 */
export function airPassengersLike(opts: {
	n?: number;
	startBase?: number;
	growthRate?: number;
	seasonAmplitude?: number;
	noiseStd?: number;
	seed?: number;
} = {}): number[] {
	const {
		n = 48,
		startBase = 100,
		growthRate = 0.02,
		seasonAmplitude = 0.3,
		noiseStd = 3,
		seed = 2
	} = opts;
	const rng = new LCG(seed);
	return Array.from({ length: n }, (_, t) => {
		const trend = startBase * Math.pow(1 + growthRate, t);
		const seasonal = 1 + seasonAmplitude * Math.sin((2 * Math.PI * t) / 12);
		const u1 = rng.nextFloat();
		const u2 = rng.nextFloat();
		const noise = noiseStd * boxMullerNormal(u1, u2);
		return Math.max(1, +(trend * seasonal + noise).toFixed(1));
	});
}

/**
 * Generate a daily sales series with a known promo pattern.
 * Returns { values, futurePromo } where futurePromo is a 0/1 indicator
 * for the forecast horizon.
 */
export function dailySalesWithPromo(opts: {
	historyLen?: number;
	horizon?: number;
	baseDaily?: number;
	weeklyAmplitude?: number;
	promoLift?: number;
	noiseStd?: number;
	seed?: number;
}): { values: number[]; historyPromo: number[]; futurePromo: number[]; futureValues: number[] } {
	const {
		historyLen = 28,
		horizon = 7,
		baseDaily = 50,
		weeklyAmplitude = 10,
		promoLift = 20,
		noiseStd = 3,
		seed = 3
	} = opts;

	const rng = new LCG(seed);

	// Weekly pattern (day 5 and 6 are weekends — lower)
	const weekPattern = [1.0, 1.1, 1.05, 1.08, 0.9, 0.8, 0.85];
	// Promo schedule for history: promo every ~7 days
	const historyPromo: number[] = Array.from({ length: historyLen }, (_, i) =>
		i % 7 === 4 ? 1 : 0
	);

	const values: number[] = Array.from({ length: historyLen }, (_, i) => {
		const weekly = weeklyAmplitude * weekPattern[i % 7];
		const promo = historyPromo[i] * promoLift;
		const u1 = rng.nextFloat();
		const u2 = rng.nextFloat();
		const noise = noiseStd * boxMullerNormal(u1, u2);
		return Math.max(0, +(baseDaily + weekly + promo + noise).toFixed(1));
	});

	// Future promo: known in advance (this is a future_covariate)
	const futurePromo: number[] = Array.from({ length: horizon }, (_, i) => (i === 4 ? 1 : 0));

	// Future values (actual, for holdout demonstration)
	const futureValues: number[] = Array.from({ length: horizon }, (_, i) => {
		const weekly = weeklyAmplitude * weekPattern[(historyLen + i) % 7];
		const promo = futurePromo[i] * promoLift;
		const u1 = rng.nextFloat();
		const u2 = rng.nextFloat();
		const noise = noiseStd * boxMullerNormal(u1, u2);
		return Math.max(0, +(baseDaily + weekly + promo + noise).toFixed(1));
	});

	return { values, historyPromo, futurePromo, futureValues };
}

/**
 * Generate an hourly series with daily seasonality.
 * Pattern: low at night, peak mid-day, noise.
 */
export function hourlyWithDailySeasonality(opts: {
	nDays?: number;
	baseMean?: number;
	peakAmplitude?: number;
	noiseStd?: number;
	seed?: number;
} = {}): number[] {
	const { nDays = 7, baseMean = 20, peakAmplitude = 15, noiseStd = 1.5, seed = 4 } = opts;
	const rng = new LCG(seed);
	const n = nDays * 24;
	return Array.from({ length: n }, (_, t) => {
		const hour = t % 24;
		// Peak at 14:00 (hour 14)
		const daily = peakAmplitude * Math.sin((Math.PI * (hour - 6)) / 12) * (hour >= 6 && hour <= 22 ? 1 : 0);
		const u1 = rng.nextFloat();
		const u2 = rng.nextFloat();
		const noise = noiseStd * boxMullerNormal(u1, u2);
		return Math.max(0, +(baseMean + daily + noise).toFixed(2));
	});
}

/**
 * Generate n independent random-walk-like series for cross-learning demo.
 */
export function multiSeriesRandomWalk(opts: {
	nSeries?: number;
	n?: number;
	startBase?: number;
	stepStd?: number;
	seed?: number;
}): { id: string; values: number[] }[] {
	const { nSeries = 3, n = 24, startBase = 100, stepStd = 2, seed = 5 } = opts;
	const rng = new LCG(seed);
	return Array.from({ length: nSeries }, (_, s) => {
		let v = startBase + s * 20;
		const values: number[] = [];
		for (let i = 0; i < n; i++) {
			const u1 = rng.nextFloat();
			const u2 = rng.nextFloat();
			v += stepStd * boxMullerNormal(u1, u2);
			values.push(+v.toFixed(2));
		}
		return { id: `series-${s + 1}`, values };
	});
}
