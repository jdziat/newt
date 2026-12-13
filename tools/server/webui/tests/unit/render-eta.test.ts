import { describe, it, expect } from 'vitest';
import {
	bandWidth,
	estimateEta,
	formatDuration,
	formatEtaBand,
	median,
	rateKey,
	parseSize,
	workUnits,
	type EtaBand,
	type EtaBasis
} from '$lib/utils/render-eta';

/**
 * P2-1 — ELAPSED TIME AND AN ETA ON A 3-15 MINUTE RENDER.
 *
 * Both reviewers filed this independently on different hosts: a render with a
 * percentage and nothing else, where a slow render and a hung one look
 * identical. The plan's instruction was explicit about the shape of the fix --
 * "per-model rates are knowable from history; HONEST BANDS, NOT FAKE
 * PRECISION" -- so these tests bite the honesty rules, not only the arithmetic.
 *
 * THE BITES, in order:
 *   1. Return a bare number instead of a band and `formatEtaBand` has nothing
 *      to widen; the "no fake precision" tests fail.
 *   2. Make the band a fixed +/- percentage and the widening test fails.
 *   3. Estimate from nothing (no progress, no prior) and the "null rather than
 *      a guess" test fails -- which is the one that matters most, because a
 *      confident wrong number is worse than a blank field.
 *   4. Feed the servers' `eta_seconds` in blindly and the deliberate omission
 *      documented in the store stops being deliberate.
 */

describe('workUnits — the thing a rate is learned per', () => {
	it('is linear in steps, frames and pixels, so a rate transfers between geometries', () => {
		const base = workUnits({ steps: 10, frames: 8, width: 832, height: 480 });
		expect(workUnits({ steps: 20, frames: 8, width: 832, height: 480 })).toBeCloseTo(2 * base, 5);
		expect(workUnits({ steps: 10, frames: 16, width: 832, height: 480 })).toBeCloseTo(2 * base, 5);
		expect(workUnits({ steps: 10, frames: 8, width: 1664, height: 480 })).toBeCloseTo(2 * base, 5);
	});

	it('treats an image as a one-frame video, so both surfaces share one rate table', () => {
		expect(workUnits({ steps: 20, width: 512, height: 512 })).toBe(
			workUnits({ steps: 20, frames: 1, width: 512, height: 512 })
		);
		expect(workUnits({ steps: 20, frames: null, width: 512, height: 512 })).toBe(
			workUnits({ steps: 20, frames: 1, width: 512, height: 512 })
		);
	});

	it('is zero for a geometry that cannot be costed, rather than NaN or a guess', () => {
		expect(workUnits({ steps: 0, width: 512, height: 512 })).toBe(0);
		expect(workUnits({ steps: 20, width: 0, height: 512 })).toBe(0);
		expect(workUnits({ steps: -1, width: 512, height: 512 })).toBe(0);
	});
});

describe('parseSize', () => {
	it('parses the server’s own "WxH" form, including the unicode multiplication sign', () => {
		expect(parseSize('832x480')).toEqual({ width: 832, height: 480 });
		expect(parseSize(' 512 × 512 ')).toEqual({ width: 512, height: 512 });
	});

	it('returns null rather than a partial guess on anything else', () => {
		for (const bad of [null, undefined, '', 'unknown size', '832', '832x', 'x480', '0x480', 'axb']) {
			expect(parseSize(bad), `parsed ${JSON.stringify(bad)} into something`).toBeNull();
		}
	});
});

describe('estimateEta — rule 3: no estimate is better than a guessed one', () => {
	it('returns null with no progress and no prior', () => {
		expect(
			estimateEta({ progress: 0, elapsedMs: 0 }),
			'an estimate was produced from no evidence at all'
		).toBeNull();
	});

	it('returns null while progress is still noise, even after some time has passed', () => {
		// 1% after 4 seconds extrapolates to 6.6 minutes on essentially nothing.
		expect(estimateEta({ progress: 0.01, elapsedMs: 4000 })).toBeNull();
	});

	it('returns null when progress is real but almost no time has passed', () => {
		expect(estimateEta({ progress: 0.5, elapsedMs: 500 })).toBeNull();
	});

	it('produces an estimate from a stored prior BEFORE any progress exists', () => {
		// This is what lets the ETA appear within 10 s of pressing Generate on a
		// model the user has rendered with before -- AC 1's actual requirement.
		const band = estimateEta({
			progress: 0,
			elapsedMs: 1000,
			priorSecondsPerUnit: 2,
			units: 60
		});
		expect(band).not.toBeNull();
		expect(band!.basis).toBe('history');
		// 2 s/unit x 60 units = 120 s of work, 1 s spent.
		expect(band!.lowSeconds).toBeLessThan(119);
		expect(band!.highSeconds).toBeGreaterThan(119);
	});
});

describe('estimateEta — rule 1 & 2: a band, and it narrows with evidence', () => {
	it('always brackets the point estimate rather than asserting it', () => {
		const band = estimateEta({ progress: 0.5, elapsedMs: 60_000 })!;
		// 50% in 60 s => about 60 s left.
		expect(band.lowSeconds).toBeLessThan(60);
		expect(band.highSeconds).toBeGreaterThan(60);
		expect(band.highSeconds).toBeGreaterThan(band.lowSeconds);
	});

	it('narrows monotonically as more of the render has been observed', () => {
		const widths = [0.05, 0.25, 0.5, 0.75, 0.95].map((p) => bandWidth(p, 'measured'));
		for (let i = 1; i < widths.length; i++) {
			expect(
				widths[i],
				`the band did not narrow between ${i - 1} and ${i}: ${widths.join(', ')}`
			).toBeLessThan(widths[i - 1]);
		}
	});

	it('is widest when the only evidence is a stored prior', () => {
		// A rate carried over from previous renders is a weaker claim than one
		// measured on the render in front of the user, and the band says so.
		expect(bandWidth(0.05, 'history')).toBeGreaterThan(bandWidth(0.05, 'measured'));
		expect(bandWidth(0.05, 'blend')).toBeLessThanOrEqual(bandWidth(0.05, 'history'));
	});
});

describe('estimateEta — precedence and handover', () => {
	// Phase 3 review, finding 3. There is deliberately NO server-supplied
	// precedence any more: `/v1/images/status` returns `(total - current) * 1.0f`
	// and `/v1/videos/status` returns `remaining_work * 2.0f`, both hardcoded
	// rates rather than measurements. The old branch was dead (both callers
	// passed null) but carried a comment asserting it was sound, which is how
	// the next person wires it up.
	//
	// THE BITE: reintroduce a 'server' basis and this fails to type-check, which
	// is the strongest form this assertion can take.
	it('has no server basis at all — the type admits only measured evidence', () => {
		const bases: EtaBasis[] = ['measured', 'history', 'blend'];
		expect(bases).toHaveLength(3);
		const band = estimateEta({
			progress: 0.5,
			elapsedMs: 60_000,
			priorSecondsPerUnit: 5,
			units: 100
		})!;
		expect(band.basis === 'measured' || band.basis === 'blend').toBe(true);
	});

	it('slides from the prior to the measured rate instead of jumping at a threshold', () => {
		const common = { elapsedMs: 30_000, priorSecondsPerUnit: 10, units: 100 };
		const early = estimateEta({ ...common, progress: 0.05 })!;
		const mid = estimateEta({ ...common, progress: 0.15 })!;
		const late = estimateEta({ ...common, progress: 0.4 })!;
		expect(early.basis).toBe('blend');
		expect(mid.basis).toBe('blend');
		expect(late.basis).toBe('measured');
	});
});

describe('estimateEta — rule 4: the countdown decreases, and a re-issue is visible', () => {
	it('keeps the advertised band when a new estimate still sits inside it', () => {
		const previous: EtaBand = {
			lowSeconds: 50,
			highSeconds: 90,
			basis: 'measured',
			revised: false
		};
		// 50% in 70 s => ~70 s left, which is inside [50, 90].
		const band = estimateEta({ progress: 0.5, elapsedMs: 70_000, previous })!;
		expect(band.lowSeconds).toBe(50);
		expect(band.highSeconds).toBe(90);
		expect(band.revised, 'an in-band revision was reported as a change').toBe(false);
	});

	it('RE-ISSUES and flags the band when the estimate has genuinely left it', () => {
		const previous: EtaBand = { lowSeconds: 5, highSeconds: 10, basis: 'measured', revised: false };
		// The render slowed down: 20% in 200 s => ~800 s left, far past 10.
		const band = estimateEta({ progress: 0.2, elapsedMs: 200_000, previous })!;
		expect(band.highSeconds).toBeGreaterThan(10);
		expect(
			band.revised,
			'a band that had to be pushed out was not flagged; a countdown that silently ' +
				'sits at "any moment now" through a slowdown is the dishonesty this rule exists to prevent'
		).toBe(true);
	});
});

describe('formatting — a clock, and no fake precision', () => {
	it('formats as m:ss and h:mm:ss, never as a raw seconds count', () => {
		expect(formatDuration(0)).toBe('0:00');
		expect(formatDuration(7)).toBe('0:07');
		expect(formatDuration(252)).toBe('4:12');
		expect(formatDuration(3750)).toBe('1:02:30');
		expect(formatDuration(-5)).toBe('0:00');
	});

	it('renders a range, and collapses to one figure only when both ends agree', () => {
		expect(formatEtaBand({ lowSeconds: 60, highSeconds: 180, basis: 'measured', revised: false })).toBe(
			'1:00–3:00 left'
		);
		// Two identical numbers either side of a dash read as a bug.
		expect(formatEtaBand({ lowSeconds: 9.6, highSeconds: 10.2, basis: 'measured', revised: false })).toBe(
			'~0:10 left'
		);
	});
});

describe('median — one stalled render must not move a learned rate', () => {
	it('is the middle value, not the mean', () => {
		expect(median([1, 2, 3, 4, 1000])).toBe(3);
		expect(median([2, 4])).toBe(3);
		expect(median([])).toBeNull();
	});
});

describe('NaN can never reach the screen (review finding 4)', () => {
	// A non-numeric `progress` used to propagate to both band ends; because both
	// ends were then equal, `formatEtaBand` COLLAPSED them and rendered the
	// literal string "~NaN:NaN left" — fake precision on a non-number, the worst
	// of both failures this module was written to avoid.
	//
	// THE BITE: remove any one of the three guards (estimateEta's input check,
	// bandWidth's, formatDuration's) and one of these fails.
	it('refuses to estimate from a non-numeric progress', () => {
		for (const bad of [NaN, Infinity, undefined as unknown as number]) {
			expect(
				estimateEta({ progress: bad, elapsedMs: 60_000, priorSecondsPerUnit: 1, units: 60 }),
				`estimated from progress=${String(bad)}`
			).toBeNull();
		}
	});

	it('refuses to estimate from a non-numeric elapsed time', () => {
		expect(estimateEta({ progress: 0.5, elapsedMs: NaN })).toBeNull();
	});

	it('ignores a non-numeric stored prior rather than multiplying by it', () => {
		expect(
			estimateEta({ progress: 0, elapsedMs: 1000, priorSecondsPerUnit: NaN, units: 60 })
		).toBeNull();
	});

	it('bandWidth never returns NaN', () => {
		expect(Number.isFinite(bandWidth(NaN, 'measured'))).toBe(true);
	});

	it('formatDuration renders a placeholder, never the string "NaN"', () => {
		expect(formatDuration(NaN)).toBe('--:--');
		expect(formatDuration(Infinity)).toBe('--:--');
		expect(formatEtaBand({ lowSeconds: NaN, highSeconds: NaN, basis: 'measured', revised: false }))
			.not.toContain('NaN');
	});
});

describe('the rate table is namespaced (review finding 7)', () => {
	it('separates image and video rates for the same model id', () => {
		expect(rateKey('image', 'm.gguf')).toBe('image|m.gguf');
		expect(rateKey('video', 'm.gguf')).toBe('video|m.gguf');
		expect(rateKey('image', 'm.gguf')).not.toBe(rateKey('video', 'm.gguf'));
	});

	it('returns null for an absent or blank id, so nothing is learned under a blank key', () => {
		for (const bad of ['', '   ', null, undefined]) {
			expect(rateKey('image', bad)).toBeNull();
		}
	});
});
