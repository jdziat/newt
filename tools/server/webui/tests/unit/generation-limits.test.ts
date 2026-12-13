import { describe, it, expect } from 'vitest';
import { clampToBound } from '$lib/stores/generation-limits.svelte';

/**
 * P2-5 — DECLARED NUMERIC BOUNDS ARE NOT ENFORCED.
 *
 * The audit typed `steps = 9999`, the field took it, Generate stayed enabled,
 * and the request went out. `min`/`max` on a number input govern the spinner,
 * not typed text. Phase 3 puts the bound on the SERVER (a 400 naming the range,
 * published on /v1/{images,videos}/status) and clamps the form against the
 * server's published numbers.
 *
 * THE BITE on this half: make `clampToBound` return the input unchanged, or
 * clamp a non-numeric entry to `min`, and these fail.
 */

describe('clampToBound', () => {
	const steps = { min: 1, max: 150 };

	it('clamps above the maximum — the exact case the audit filed', () => {
		expect(clampToBound(9999, steps, 20)).toEqual({ value: 150, clamped: true });
	});

	it('clamps below the minimum', () => {
		expect(clampToBound(0, steps, 20)).toEqual({ value: 1, clamped: true });
		expect(clampToBound(-40, steps, 20)).toEqual({ value: 1, clamped: true });
	});

	it('leaves an in-range value alone and does NOT report a clamp', () => {
		expect(clampToBound(30, steps, 20)).toEqual({ value: 30, clamped: false });
		// The boundaries themselves are in range.
		expect(clampToBound(1, steps, 20)).toEqual({ value: 1, clamped: false });
		expect(clampToBound(150, steps, 20)).toEqual({ value: 150, clamped: false });
	});

	it('falls back to the PREVIOUS value on a non-numeric entry, not to the minimum', () => {
		// Emptying the field and tabbing away must not silently set steps to 1.
		for (const bad of ['', null, undefined, 'abc', NaN, Infinity]) {
			expect(clampToBound(bad, steps, 20), `"${String(bad)}" did not restore the previous value`)
				.toEqual({ value: 20, clamped: false });
		}
	});

	it('parses a numeric string, because that is what an input element hands back', () => {
		expect(clampToBound('42', steps, 20)).toEqual({ value: 42, clamped: false });
		expect(clampToBound('9999', steps, 20)).toEqual({ value: 150, clamped: true });
	});

	it('handles a seed bound, whose minimum is -1 rather than 1', () => {
		const seed = { min: -1, max: Number.MAX_SAFE_INTEGER };
		expect(clampToBound(-1, seed, -1)).toEqual({ value: -1, clamped: false });
		expect(clampToBound(-5, seed, -1)).toEqual({ value: -1, clamped: true });
		expect(clampToBound(12345, seed, -1)).toEqual({ value: 12345, clamped: false });
	});
});
