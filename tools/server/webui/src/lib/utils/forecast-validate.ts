/**
 * Client-side input validation for Chronos-2 forecast requests.
 *
 * PURE function — no side effects, no imports from stores/services.
 * Mirrors the server-side caps from server-chronos.cpp.
 */

import type { ForecastRequest } from '$lib/types/forecast';
import {
	MAX_HORIZON,
	MAX_CONTEXT,
	MAX_SERIES,
	MAX_TOTAL_CELLS,
	MAX_QUANTILE_LEVELS
} from '$lib/constants/forecast';

export interface ValidationResult {
	ok: boolean;
	/** Human-readable error messages; empty when ok === true */
	errors: string[];
}

/**
 * Validate a ForecastRequest against the server's caps.
 *
 * Returns `{ok: true, errors: []}` when valid, or `{ok: false, errors: [...]}`.
 * The `errors` array may contain multiple messages; the caller can show the first
 * or all of them.
 *
 * Caps enforced:
 * - At least 1 target series (role === 'target')
 * - horizon in [1, MAX_HORIZON=1024]
 * - context_length in [1, MAX_CONTEXT=8192] when specified
 * - Total series (all roles) <= MAX_SERIES=64
 * - quantile_levels: each in (0,1], at most MAX_QUANTILE_LEVELS=21 levels
 * - Each series value: must be finite or null (NaN not accepted)
 * - Total cell count (sum of all values lengths) <= MAX_TOTAL_CELLS=200000
 * - For future_covariate: future[] is required and must have length === horizon
 */
export function validateForecastInput(req: ForecastRequest): ValidationResult {
	const errors: string[] = [];

	// ── Horizon ───────────────────────────────────────────────────────────────────
	if (!Number.isInteger(req.horizon) || req.horizon < 1) {
		errors.push(`Horizon must be a positive integer (got ${req.horizon})`);
	} else if (req.horizon > MAX_HORIZON) {
		errors.push(`Horizon ${req.horizon} exceeds maximum of ${MAX_HORIZON}`);
	}

	// ── Context length ────────────────────────────────────────────────────────────
	if (req.context_length !== undefined && req.context_length !== null) {
		if (!Number.isInteger(req.context_length) || req.context_length < 1) {
			errors.push('Context length must be a positive integer');
		} else if (req.context_length > MAX_CONTEXT) {
			errors.push(`Context length ${req.context_length} exceeds maximum of ${MAX_CONTEXT.toLocaleString()}`);
		}
	}

	// ── Series list ───────────────────────────────────────────────────────────────
	if (!Array.isArray(req.series) || req.series.length === 0) {
		errors.push('At least one series is required');
		return { ok: false, errors };
	}

	if (req.series.length > MAX_SERIES) {
		errors.push(`Too many series: ${req.series.length} (max ${MAX_SERIES})`);
	}

	// ── At least one target ───────────────────────────────────────────────────────
	const targetSeries = req.series.filter((s) => s.role === 'target');
	if (targetSeries.length === 0) {
		errors.push('At least one series with role "target" is required');
	}

	// ── Per-series validation ─────────────────────────────────────────────────────
	let totalCells = 0;
	for (const s of req.series) {
		const label = `Series "${s.id}"`;

		// values array must exist
		if (!Array.isArray(s.values)) {
			errors.push(`${label}: values must be an array`);
			continue;
		}

		if (s.values.length === 0 && s.role === 'target') {
			errors.push(`${label}: target series must have at least 1 value`);
		}

		// Each value must be finite or null (numeric) — or a string (categorical)
		// Categorical series send string labels; skip finiteness check for those.
		if (s.dtype !== 'categorical') {
			for (let i = 0; i < s.values.length; i++) {
				const v = s.values[i];
				if (v !== null && v !== undefined && !Number.isFinite(v as number)) {
					errors.push(`${label}: value at index ${i} is NaN or Infinity — use null for missing`);
					break; // report only first bad value per series
				}
			}
		}

		totalCells += s.values.length;

		// future_covariate: must have future[] matching horizon
		if (s.role === 'future_covariate') {
			if (!Array.isArray(s.future) || s.future.length === 0) {
				errors.push(`${label}: future_covariate requires a "future" array`);
			} else if (Number.isInteger(req.horizon) && req.horizon >= 1 && req.horizon <= MAX_HORIZON) {
				if (s.future.length !== req.horizon) {
					errors.push(
						`${label}: future[] has ${s.future.length} values but horizon is ${req.horizon} — they must match`
					);
				}
				// validate future values too (skip finiteness check for categorical)
				if (s.dtype !== 'categorical') {
					for (let i = 0; i < s.future.length; i++) {
						const v = s.future[i];
						if (v !== null && v !== undefined && !Number.isFinite(v as number)) {
							errors.push(`${label}: future[${i}] is NaN or Infinity — use null for missing`);
							break;
						}
					}
				}
			}
		}
	}

	// ── Total cell cap ────────────────────────────────────────────────────────────
	if (totalCells > MAX_TOTAL_CELLS) {
		errors.push(
			`Total data size ${totalCells.toLocaleString()} exceeds limit of ${MAX_TOTAL_CELLS.toLocaleString()} values across all series`
		);
	}

	// ── Quantile levels ───────────────────────────────────────────────────────────
	if (req.quantile_levels !== undefined && req.quantile_levels !== null && req.quantile_levels.length > 0) {
		if (req.quantile_levels.length > MAX_QUANTILE_LEVELS) {
			errors.push(
				`Too many quantile levels: ${req.quantile_levels.length} (max ${MAX_QUANTILE_LEVELS})`
			);
		}
		for (let i = 0; i < req.quantile_levels.length; i++) {
			const q = req.quantile_levels[i];
			if (!Number.isFinite(q) || q <= 0 || q > 1) {
				errors.push(`quantile_levels[${i}] = ${q} is out of range (must be in (0, 1])`);
			}
		}
	}

	return { ok: errors.length === 0, errors };
}
