import { describe, it, expect } from 'vitest';
import {
	deriveFrameCount,
	frameAdjustmentNotice,
	isValidFrameCount,
	nextFrameCount,
	prevFrameCount,
	snapFrameCount,
	frameHintCeiling,
	frameUnavailableNotice,
	type VideoFrameConstraint
} from '$lib/utils/video-frames';

// Two models with genuinely different rules, so nothing here can pass by
// accidentally hardcoding LTX-2.5's arithmetic.
//
// LTX-2.5: 8*(F-1)+1 -> 1, 9, 17, 25, ... 121 (the server enumerates to 128).
const LTX2_VALID = Array.from({ length: 16 }, (_, i) => 1 + i * 8);
const LTX2: VideoFrameConstraint = {
	min: 1,
	max: 128,
	valid: LTX2_VALID,
	recommended: 25,
	model_type: 'LTX-2.5'
};

// AnimateDiff: no rule at all -- every count 1..128 is generatable, default 16.
const ANIMATEDIFF_VALID = Array.from({ length: 128 }, (_, i) => i + 1);
const ANIMATEDIFF: VideoFrameConstraint = {
	min: 1,
	max: 128,
	valid: ANIMATEDIFF_VALID,
	recommended: 16,
	model_type: 'AnimateDiff'
};

// SVD: a third shape -- a short enumerated set that is neither an arithmetic
// progression from 1 nor the full range.
const SVD: VideoFrameConstraint = {
	min: 1,
	max: 128,
	valid: [14, 25],
	recommended: 14,
	model_type: 'SVD'
};

describe('video frame constraint arithmetic', () => {
	describe('every offered value is valid for the selected model', () => {
		it('snapping any count in range lands on a value the model accepts (LTX-2.5)', () => {
			for (let f = 1; f <= 128; f++) {
				const snapped = snapFrameCount(f, LTX2.valid);
				expect(
					isValidFrameCount(snapped, LTX2.valid),
					`snapFrameCount(${f}) produced ${snapped}, which LTX-2.5 rejects`
				).toBe(true);
				expect((snapped - 1) % 8, `${snapped} is not 1 plus a multiple of 8`).toBe(0);
			}
		});

		it('snapping any count in range lands on a value the model accepts (SVD)', () => {
			for (let f = 1; f <= 128; f++) {
				const snapped = snapFrameCount(f, SVD.valid);
				expect(isValidFrameCount(snapped, SVD.valid)).toBe(true);
			}
		});

		it('stepping up from every valid value stays valid (LTX-2.5)', () => {
			for (const f of LTX2.valid) {
				expect(isValidFrameCount(nextFrameCount(f, LTX2.valid), LTX2.valid)).toBe(true);
				expect(isValidFrameCount(prevFrameCount(f, LTX2.valid), LTX2.valid)).toBe(true);
			}
		});

		it('stepping never leaves the enumerated range', () => {
			expect(nextFrameCount(121, LTX2.valid)).toBe(121); // clamped at the top
			expect(prevFrameCount(1, LTX2.valid)).toBe(1); // clamped at the bottom
		});
	});

	describe('the 16-frame default that produced the reported 400', () => {
		it('is rejected for LTX-2.5 and snapped to 17', () => {
			expect(isValidFrameCount(16, LTX2.valid)).toBe(false);
			expect(snapFrameCount(16, LTX2.valid)).toBe(17);
		});

		it('is accepted unchanged by a model with a different rule', () => {
			expect(isValidFrameCount(16, ANIMATEDIFF.valid)).toBe(true);
			expect(snapFrameCount(16, ANIMATEDIFF.valid)).toBe(16);
		});
	});

	describe('stepping walks the model rule, not a fixed increment', () => {
		it('moves by 8 on LTX-2.5', () => {
			expect(nextFrameCount(9, LTX2.valid)).toBe(17);
			expect(nextFrameCount(17, LTX2.valid)).toBe(25);
			expect(prevFrameCount(25, LTX2.valid)).toBe(17);
		});

		it('moves by 1 on AnimateDiff', () => {
			expect(nextFrameCount(16, ANIMATEDIFF.valid)).toBe(17);
			expect(prevFrameCount(16, ANIMATEDIFF.valid)).toBe(15);
		});

		it('moves 14 -> 25 on SVD, which is neither', () => {
			expect(nextFrameCount(14, SVD.valid)).toBe(25);
			expect(prevFrameCount(25, SVD.valid)).toBe(14);
		});

		it('steps up from an invalid current value onto a valid one', () => {
			expect(nextFrameCount(16, LTX2.valid)).toBe(17);
			expect(prevFrameCount(16, LTX2.valid)).toBe(9);
		});
	});

	describe('switching models re-derives the value', () => {
		it('keeps 25 when moving LTX-2.5 -> AnimateDiff (both accept it)', () => {
			expect(deriveFrameCount(25, ANIMATEDIFF)).toBe(25);
		});

		it('replaces AnimateDiff 16 with LTX-2.5s own recommendation', () => {
			// This is the switch that used to produce the 400: 16 is carried over
			// from a model that allows it into one that does not.
			const rederived = deriveFrameCount(16, LTX2);
			expect(rederived).toBe(25);
			expect(isValidFrameCount(rederived, LTX2.valid)).toBe(true);
		});

		it('replaces LTX-2.5 17 with SVDs recommendation, since SVD refuses 17', () => {
			expect(deriveFrameCount(17, SVD)).toBe(14);
		});

		it('starts at the model recommendation when nothing was chosen yet', () => {
			expect(deriveFrameCount(null, LTX2)).toBe(25);
			expect(deriveFrameCount(null, ANIMATEDIFF)).toBe(16);
			expect(deriveFrameCount(null, SVD)).toBe(14);
		});

		it('re-derives to a valid value for EVERY prior value and every model pair', () => {
			for (const target of [LTX2, ANIMATEDIFF, SVD]) {
				for (let prior = 1; prior <= 128; prior++) {
					const out = deriveFrameCount(prior, target);
					expect(
						isValidFrameCount(out, target.valid),
						`switching to ${target.model_type} with prior ${prior} produced invalid ${out}`
					).toBe(true);
				}
			}
		});

		it('falls back to the lowest valid count when the recommendation is not offered', () => {
			// A VAE with an unexpected temporal compression: the type default is
			// no longer in the enumerated list.
			const odd: VideoFrameConstraint = {
				min: 1,
				max: 128,
				valid: [1, 5, 9],
				recommended: 25,
				model_type: 'LTX-2.5'
			};
			expect(deriveFrameCount(null, odd)).toBe(1);
		});
	});

	describe('an unknown constraint is left alone rather than guessed at', () => {
		const unknown: VideoFrameConstraint = {
			min: 1,
			max: 128,
			valid: [],
			recommended: null,
			model_type: null
		};

		it('snapping is a no-op', () => {
			expect(snapFrameCount(16, unknown.valid)).toBe(16);
		});

		it('stepping is a no-op', () => {
			expect(nextFrameCount(16, unknown.valid)).toBe(16);
			expect(prevFrameCount(16, unknown.valid)).toBe(16);
		});

		it('derivation keeps whatever the user had', () => {
			expect(deriveFrameCount(16, unknown)).toBe(16);
		});
	});

	describe('an adjustment is never silent', () => {
		it('produces a sentence naming both counts and the model', () => {
			const notice = frameAdjustmentNotice(16, 17, 'LTX-2.5');
			expect(notice).toBeTruthy();
			expect(notice).toContain('16');
			expect(notice).toContain('17');
			expect(notice).toContain('LTX-2.5');
		});

		it('produces nothing when nothing changed', () => {
			expect(frameAdjustmentNotice(17, 17, 'LTX-2.5')).toBeNull();
		});
	});
});

// ---------------------------------------------------------------------------
// PHASE 1 REVIEW F2 -- `valid_up_to` contradicted `valid`.
//
// `video_frame_constraint_locked` set valid_up_to = max_frames (the architecture
// ceiling, 128) BEFORE enumerating `valid`, and never revised it once the
// capacity filter trimmed the list. Live on Wan 2.1 the payload read
// `"valid":[1..61], "valid_up_to":128` -- and the form renders valid_up_to in
// its hint, so the user was told 128 and met a 400 at 62.
//
// The server now derives it from valid.back(). This is the CLIENT-SIDE belt:
// a UI reading valid_up_to would still lie when talking to an older server, so
// the hint reads `valid` instead and this function is what it reads through.
//
// THE BITE: make frameHintCeiling return `constraint.valid_up_to` and the first
// test fails against the exact payload the review measured.
// ---------------------------------------------------------------------------
describe('frameHintCeiling ignores a contradictory valid_up_to', () => {
	it('reports the last enumerated count, not the architecture ceiling', () => {
		const wan = {
			min: 1,
			max: 128,
			valid: Array.from({ length: 61 }, (_, i) => i + 1), // 1..61
			valid_up_to: 128, // what a pre-fix server actually sent
			recommended: 16,
			model_type: 'Wan 2.1'
		};

		expect(frameHintCeiling(wan)).toBe(61);
		expect(
			frameHintCeiling(wan),
			'the hint would promise 128 and the server 400s at 62'
		).not.toBe(128);
	});

	it('agrees with valid_up_to when the server is honest', () => {
		expect(
			frameHintCeiling({
				min: 1,
				max: 2881,
				valid: [1, 9, 17, 25],
				valid_up_to: 25,
				recommended: 25,
				model_type: 'LTX-2.5'
			})
		).toBe(25);
	});

	it('is null rather than a number when nothing was enumerated', () => {
		expect(
			frameHintCeiling({ min: 1, max: 128, valid: [], recommended: null, model_type: null })
		).toBeNull();
		expect(frameHintCeiling(null)).toBeNull();
	});
});

// ---------------------------------------------------------------------------
// PHASE 4, REVIEW FINDING 20 -- "nothing currently fits" must be a state the UI
// can say out loud.
//
// The review: "When the trim empties `valid`, `valid_up_to` falls back to
// MIN_FRAMES (1) while `valid` is `[]` -- the two fields disagree again in that
// corner, the same shape as the Phase-1 F2 defect. Pre-existing fallback, newly
// reachable now that the trim can empty the list."
//
// The server half makes the two fields agree (`valid_up_to: 0`). This is the
// client half: an empty list with a model loaded is a real answer, and it used
// to render as a blank disabled stepper with no words next to it.
//
// THE BITE: return null for the empty-with-a-model case and the form goes back
// to submitting a request it knows cannot succeed, in silence. Return the same
// sentence for both `device_limited` values and the user can no longer tell a
// busy GPU (wait) from a model that will never fit (change something).
// ---------------------------------------------------------------------------
describe('frameUnavailableNotice — nothing currently fits', () => {
	const loadedButEmpty: VideoFrameConstraint = {
		min: 1,
		max: 128,
		valid: [],
		valid_up_to: 0,
		recommended: null,
		model_type: 'Wan 2.1'
	};

	it('says nothing when there is no model — that state has its own message', () => {
		expect(
			frameUnavailableNotice({
				min: 1,
				max: 128,
				valid: [],
				valid_up_to: 0,
				recommended: null,
				model_type: null
			})
		).toBeNull();
		expect(frameUnavailableNotice(null)).toBeNull();
	});

	it('says nothing when there is something to offer', () => {
		expect(frameUnavailableNotice(LTX2)).toBeNull();
		expect(frameUnavailableNotice(SVD)).toBeNull();
	});

	it('speaks when a model is loaded and no count is accepted', () => {
		const notice = frameUnavailableNotice(loadedButEmpty);
		expect(notice).not.toBeNull();
		expect(notice).toContain('Wan 2.1');
	});

	it('distinguishes a busy shared GPU from a model that cannot fit at all', () => {
		const busy = frameUnavailableNotice({ ...loadedButEmpty, device_limited: true });
		const cannot = frameUnavailableNotice({ ...loadedButEmpty, device_limited: false });

		expect(busy).not.toBe(cannot);
		// The busy case is temporary and worth waiting out; it must say so.
		expect(busy).toMatch(/try again|moment/i);
		// The permanent case must name something the user can change instead.
		expect(cannot).toMatch(/resolution|smaller model/i);
	});

	it('is calm — it never calls this a failure or an error', () => {
		for (const limited of [true, false, undefined]) {
			const notice = frameUnavailableNotice({ ...loadedButEmpty, device_limited: limited });
			expect(notice).not.toMatch(/fail|error|invalid/i);
		}
	});

	it('never reads valid_up_to, so an old server sending 1 cannot make it lie', () => {
		// A pre-Phase-4 server still sends the contradictory `valid_up_to: 1`.
		const oldServer = { ...loadedButEmpty, valid_up_to: 1 };
		expect(frameUnavailableNotice(oldServer)).toBe(frameUnavailableNotice(loadedButEmpty));
		expect(frameHintCeiling(oldServer)).toBeNull();
	});
});
