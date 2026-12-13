/**
 * Pre-built forecast sample datasets.
 *
 * Each sample contains enough data to run a meaningful Chronos-2 forecast
 * out of the box. All values are generated deterministically via the seeded
 * generators in forecast-sample-gen.ts (no Math.random()).
 *
 * Samples are designed to showcase different aspects of the forecasting UI:
 *   (a) simple univariate seasonal+trend
 *   (b) air-passengers-like multiplicative growth
 *   (c) daily sales with a known future promo covariate
 *   (d) hourly series with 24-hour daily seasonality
 *   (e) multi-series cross-learning group
 */

import type { ForecastSeries } from '$lib/types/forecast';
import {
	sineWithTrend,
	airPassengersLike,
	dailySalesWithPromo,
	hourlyWithDailySeasonality,
	multiSeriesRandomWalk
} from '$lib/utils/forecast-sample-gen';

export interface ForecastSampleEntry {
	/** Short display name */
	name: string;
	/** One-line description shown in the card */
	description: string;
	/** The primary target series + any covariates */
	series: ForecastSeries[];
	/** Suggested forecast horizon */
	horizon: number;
	/** Whether cross-learning should be enabled */
	crossLearning: boolean;
	/** Optional explicit quantile_levels (null = native 21) */
	quantileLevels: number[] | null;
	/** Optional context length override */
	contextLength?: number;
	/**
	 * Optional holdout: the last N values of `series[0].values` are ground-truth
	 * for the first N forecast steps (for visual forecast-vs-actual comparison).
	 * Set to 0 if no holdout is available.
	 */
	holdoutSteps: number;
	/** Card icon emoji for visual variety */
	icon: string;
}

// ── (a) Sine + trend, univariate ─────────────────────────────────────────────
const SINE_VALUES = sineWithTrend({ n: 48, base: 10, slope: 0.15, amplitude: 6, period: 12, noiseStd: 0.8, seed: 1 });

// ── (b) Air-passengers-like synthetic monthly ─────────────────────────────────
const AIR_VALUES = airPassengersLike({ n: 48, startBase: 100, growthRate: 0.025, seasonAmplitude: 0.35, noiseStd: 4, seed: 2 });

// ── (c) Daily sales with known future promo covariate ─────────────────────────
// historyPromo: real past promo schedule (0/1) that was used to generate PROMO_DATA.values.
// Sending zeros would strip the signal the model needs to learn the promo effect.
const PROMO_DATA = dailySalesWithPromo({ historyLen: 28, horizon: 7, seed: 3 });

// ── (d) Hourly series with daily seasonality ─────────────────────────────────
const HOURLY_VALUES = hourlyWithDailySeasonality({ nDays: 7, baseMean: 20, peakAmplitude: 15, noiseStd: 1.5, seed: 4 });

// ── (e) Multi-series cross-learning group ─────────────────────────────────────
const MULTI_SERIES = multiSeriesRandomWalk({ nSeries: 3, n: 24, startBase: 100, stepStd: 2, seed: 5 });

// ── (f) Daily sales + categorical weekday covariate ──────────────────────────
// 28-day numeric target sales + a "weekday" future_covariate of STRING labels.
// This exercises the categorical-string-over-HTTP path end-to-end.
const WEEKDAY_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
const CAT_HORIZON = 7;
const CAT_HISTORY_LEN = 28;
// Target: deterministic daily sales with a weekend dip
const CAT_TARGET_VALUES: number[] = Array.from({ length: CAT_HISTORY_LEN }, (_, i) => {
	const dow = i % 7; // 0=Mon, 6=Sun
	const base = 80;
	const weekend = dow >= 5 ? -25 : 0;
	// Simple deterministic pattern — no RNG needed for categorical demo
	return +(base + weekend + Math.sin((2 * Math.PI * i) / 7) * 8).toFixed(1);
});
// Past weekday labels (historical)
const CAT_PAST_WEEKDAYS: string[] = Array.from(
	{ length: CAT_HISTORY_LEN },
	(_, i) => WEEKDAY_NAMES[i % 7]
);
// Future weekday labels (for the 7-step horizon)
const CAT_FUTURE_WEEKDAYS: string[] = Array.from(
	{ length: CAT_HORIZON },
	(_, i) => WEEKDAY_NAMES[(CAT_HISTORY_LEN + i) % 7]
);

export const FORECAST_SAMPLES: ForecastSampleEntry[] = [
	// (a) Sine + trend
	{
		name: 'Sine + trend',
		description: 'Synthetic 48-point monthly series with seasonal oscillation and linear trend',
		icon: '〜',
		series: [
			{
				id: 'sine-series',
				role: 'target',
				dtype: 'numeric',
				values: SINE_VALUES
			}
		],
		horizon: 12,
		crossLearning: false,
		quantileLevels: null,
		holdoutSteps: 0
	},

	// (b) Air-passengers-like
	{
		name: 'Air-passengers-like',
		description: 'Synthetic multiplicative seasonal+growth series (monthly, 48 pts)',
		icon: '✈',
		series: [
			{
				id: 'air-passengers',
				role: 'target',
				dtype: 'numeric',
				values: AIR_VALUES
			}
		],
		horizon: 12,
		crossLearning: false,
		quantileLevels: null,
		holdoutSteps: 0
	},

	// (c) Daily sales with future promo covariate
	{
		name: 'Daily sales + promo',
		description: '28-day sales history with real past+future promo indicator covariate',
		icon: '🏷',
		series: [
			{
				id: 'daily-sales',
				role: 'target',
				dtype: 'numeric',
				values: PROMO_DATA.values
			},
			{
				id: 'promo-indicator',
				role: 'future_covariate',
				dtype: 'numeric',
				// Use the real historical promo schedule so the covariate carries signal.
				// Sending zeros would hide the promo effect from the model.
				values: PROMO_DATA.historyPromo,
				future: PROMO_DATA.futurePromo
			}
		],
		horizon: 7,
		// A covariate only informs the target through shared-group (cross-series) attention.
		// With crossLearning:false each series is its own group and the covariate is masked out
		// (zero effect), so this MUST be true for the promo covariate to influence the forecast.
		crossLearning: true,
		quantileLevels: null,
		holdoutSteps: 7
	},

	// (d) Hourly with daily seasonality
	{
		name: 'Hourly load',
		description: '7-day hourly series with 24-hour daily seasonality pattern',
		icon: '⏱',
		series: [
			{
				id: 'hourly-load',
				role: 'target',
				dtype: 'numeric',
				values: HOURLY_VALUES
			}
		],
		horizon: 24,
		crossLearning: false,
		quantileLevels: [0.1, 0.5, 0.9],
		holdoutSteps: 0
	},

	// (e) Multi-series cross-learning
	{
		name: 'Multi-series group',
		description: '3 related series (random-walk-like) for cross-learning demonstration',
		icon: '⊞',
		series: MULTI_SERIES.map((s) => ({
			id: s.id,
			role: 'target' as const,
			dtype: 'numeric' as const,
			values: s.values
		})),
		horizon: 8,
		crossLearning: true,
		quantileLevels: null,
		holdoutSteps: 0
	},

	// (f) Categorical weekday covariate
	// String-valued future_covariate of weekday labels (Mon–Sun).
	// This exercises the categorical-string-over-HTTP path: values are sent as
	// JSON strings (not coerced to numbers).
	{
		name: 'Daily sales + weekday (categorical)',
		description: '28-day daily sales with a STRING "weekday" future covariate (Mon–Sun)',
		icon: '📅',
		series: [
			{
				id: 'cat-daily-sales',
				role: 'target' as const,
				dtype: 'numeric' as const,
				values: CAT_TARGET_VALUES
			},
			{
				id: 'weekday',
				role: 'future_covariate' as const,
				dtype: 'categorical' as const,
				values: CAT_PAST_WEEKDAYS,
				future: CAT_FUTURE_WEEKDAYS
			}
		],
		horizon: CAT_HORIZON,
		// Shared-group attention required for the weekday covariate to affect the target
		// (see the promo sample above); crossLearning:false would mask it out entirely.
		crossLearning: true,
		quantileLevels: [0.1, 0.5, 0.9],
		holdoutSteps: 0
	}
];
