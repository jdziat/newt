/**
 * Frame-count arithmetic for the video generation form.
 *
 * WHY THIS EXISTS. LTX-2.5 decodes `8*(F-1)+1` frames from F latent frames, so
 * it refuses any count that is not 1 plus a multiple of 8 -- and it refuses
 * rather than rounding, because a clip of a different length than was asked for
 * would come back with nothing to signal it. The web UI used to ship a fixed
 * `frames = 16`, which is exactly such a count, so the default settings could
 * not generate anything on an LTX-2.5 host.
 *
 * NOTHING HERE KNOWS LTX-2.5's RULE. Every function below takes the list of
 * valid counts the server enumerated for the *currently loaded* model
 * (`GET /v1/videos/status` -> `frames.valid`, produced by asking the same
 * validator that issues the 400). AnimateDiff wants 16, SVD 14, CogVideoX 49,
 * LTX-2.5 25 -- baking any one of those in here would be wrong for the others.
 * An empty list means "the server did not say", and the caller must then fall
 * back to the raw value and let the server's 400 be the backstop.
 */

/** The frame-count constraint for one loaded video model, as the server reports it. */
export interface VideoFrameConstraint {
	min: number;
	max: number;
	/** Every count the loaded model accepts, ascending. Empty when no model is loaded. */
	valid: number[];
	/**
	 * The highest count in `valid`, restated so a client can tell a complete list
	 * from a truncated one.
	 *
	 * MUST AGREE WITH `valid`, and on servers before this fix it did not: it was
	 * set to the architecture ceiling (128) before the capacity filter trimmed
	 * `valid` to 1..61, and the UI rendered THIS number in its hint -- so the user
	 * was told 128 and met a 400 at 62 (Phase 1 review F2). Prefer `valid` when
	 * the two disagree; `frameHintCeiling` below does exactly that, so an old
	 * server cannot make the hint lie.
	 *
	 * ZERO WHEN NOTHING FITS, since Phase 4 (review finding 20). It used to fall
	 * back to `min` -- 1 -- whenever the enumeration came back empty, so a server
	 * whose GPU was too busy to render anything published "up to 1 frame" beside
	 * a `valid` that did not contain 1. An older server still sends the 1; that
	 * is why nothing in this file reads this field to decide anything.
	 */
	valid_up_to?: number;
	/**
	 * True when the ceiling above is bounded by DEVICE memory rather than by
	 * anything fixed about the model — a shared GPU, so the number moves.
	 *
	 * Set by the live trim on the status path. It is what lets the form tell
	 * "this model cannot do that" (permanent, a property of the architecture)
	 * apart from "the GPU is busy right now" (temporary, and worth waiting out).
	 * Absent on an older server.
	 */
	device_limited?: boolean;
	/**
	 * The step count `valid` was costed at -- the model's default.
	 *
	 * `valid` is filtered by this host's memory budget, and the memory a render
	 * needs is linear in `steps`, so the list is only true for one step count. A
	 * request at fewer steps may exceed `valid_up_to` and still be accepted; one
	 * at more may sit inside it and be refused. Absent on older servers.
	 */
	valid_at_steps?: number | null;
	/**
	 * False since Phase 3: the pool is step-invariant, so `valid` is absolute
	 * and must NOT be qualified by `valid_at_steps` in the UI. Absent on an
	 * older server, where the qualification was correct.
	 */
	valid_is_step_dependent?: boolean | null;
	/** The model's own default. Null when no model is loaded. */
	recommended: number | null;
	/** Human-readable model type, e.g. "LTX-2.5". Null when no model is loaded. */
	model_type: string | null;
}

/**
 * The largest count to SHOW as accepted.
 *
 * Derived from `valid` rather than read from `valid_up_to`, because the two can
 * contradict each other on a server predating the F2 fix and `valid` is the one
 * produced by asking the validator. Null when nothing was enumerated -- the
 * caller must then say it does not know rather than print a number.
 */
export function frameHintCeiling(constraint: VideoFrameConstraint | null): number | null {
	if (!constraint || constraint.valid.length === 0) return null;
	return constraint.valid[constraint.valid.length - 1];
}

/**
 * The sentence to show when a model IS loaded and yet no frame count is
 * currently accepted — Phase 4, review finding 20.
 *
 * This state became reachable in Phase 3, when the server started trimming the
 * enumerated list against live device memory at read time. A busy GPU can now
 * legitimately trim it to nothing, and before this the form simply blanked the
 * frame control and said nothing at all: identical, from the user's side, to
 * the control being broken.
 *
 * CALM, AND HONEST ABOUT WHICH KIND OF "NO" IT IS. `device_limited` means the
 * GPU is shared and busy, which passes; anything else is a property of this
 * model at this resolution, which does not. Neither message is an error — no
 * red, no "failed" — because nothing has failed. Returns null whenever there is
 * something to offer, or no model to offer it for.
 */
export function frameUnavailableNotice(constraint: VideoFrameConstraint | null): string | null {
	if (!constraint) return null;
	// `model_type` is non-null only once a video model is loaded and ready, so
	// this cannot fire for "no model selected" — that has its own message.
	if (constraint.model_type === null) return null;
	if (constraint.valid.length > 0) return null;

	if (constraint.device_limited) {
		return `The GPU does not have room for a clip right now, so ${constraint.model_type} has no frame count to offer. This usually clears when another model finishes — try again in a moment.`;
	}
	return `${constraint.model_type} cannot render any clip length at this resolution on this host. Lower the resolution, or load a smaller model.`;
}

/** Is `value` a count the loaded model will accept? */
export function isValidFrameCount(value: number, valid: number[]): boolean {
	return valid.includes(value);
}

/**
 * Snap `value` to the nearest count the model accepts.
 *
 * Ties go UP. On LTX-2.5 (valid 1, 9, 17, 25, ...) a request for 5 is 4 away
 * from both 1 and 9; a longer clip is the less surprising outcome than one
 * shortened to a fifth of what was asked for. Non-ties are unaffected: 16 -> 17.
 *
 * Returns `value` unchanged when the server gave us no list -- guessing would
 * be worse than letting the request through to the 400.
 */
export function snapFrameCount(value: number, valid: number[]): number {
	if (valid.length === 0) return value;
	if (valid.includes(value)) return value;

	let best = valid[0];
	let bestDistance = Math.abs(valid[0] - value);
	for (const candidate of valid) {
		const distance = Math.abs(candidate - value);
		if (distance < bestDistance || (distance === bestDistance && candidate > best)) {
			best = candidate;
			bestDistance = distance;
		}
	}
	return best;
}

/**
 * The next valid count strictly above `value`, or the highest valid count when
 * there is none. Used by the stepper's "+" so it moves 9 -> 17 -> 25 on
 * LTX-2.5 and 15 -> 16 -> 17 on a model with no rule.
 */
export function nextFrameCount(value: number, valid: number[]): number {
	if (valid.length === 0) return value;
	for (const candidate of valid) {
		if (candidate > value) return candidate;
	}
	return valid[valid.length - 1];
}

/** The next valid count strictly below `value`, or the lowest valid count. */
export function prevFrameCount(value: number, valid: number[]): number {
	if (valid.length === 0) return value;
	for (let i = valid.length - 1; i >= 0; i--) {
		if (valid[i] < value) return valid[i];
	}
	return valid[0];
}

/**
 * The value the form should hold for a (possibly new) model.
 *
 * Called on first load and whenever the loaded model changes: a count that was
 * valid for the previous model is not necessarily valid for this one (16 is
 * AnimateDiff's default and an LTX-2.5 error), so the value must be re-derived
 * rather than carried over. Keeps the user's current choice when the new model
 * also accepts it; otherwise falls back to the new model's own recommendation.
 */
export function deriveFrameCount(current: number | null, constraint: VideoFrameConstraint): number {
	const { valid, recommended } = constraint;
	if (valid.length === 0) {
		return current ?? recommended ?? constraint.min;
	}
	if (current !== null && valid.includes(current)) {
		return current;
	}
	if (recommended !== null && valid.includes(recommended)) {
		return recommended;
	}
	return valid[0];
}

/**
 * A sentence explaining an adjustment the UI made, for display next to the
 * control. The UI must never change what was asked for without saying so --
 * the same principle the server is enforcing when it refuses to round.
 */
export function frameAdjustmentNotice(
	requested: number,
	applied: number,
	modelType: string | null
): string | null {
	if (requested === applied) return null;
	const model = modelType ?? 'this model';
	return `${model} cannot produce ${requested} frames — adjusted to ${applied}.`;
}
