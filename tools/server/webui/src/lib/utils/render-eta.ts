/**
 * ELAPSED TIME AND AN ETA FOR A RENDER IN FLIGHT (P2-1).
 *
 * Both reviewers hit this independently: a three-to-fifteen minute wait with no
 * elapsed clock and no estimate, on a page that already held every input needed
 * to compute one. This module is that computation, kept pure so the arithmetic
 * can be bitten by a test rather than only looked at in a browser.
 *
 * ── THE HONESTY RULES THIS FILE EXISTS TO ENFORCE ──────────────────────────
 *
 * 1. A BAND, NOT A NUMBER. "4:12 remaining" on a render whose rate is known to
 *    ±30% is a fabricated third significant figure. Every estimate here carries
 *    a low and a high bound, and the display renders both.
 *
 * 2. THE BAND WIDENS WITH IGNORANCE, and narrows as evidence accumulates. Three
 *    seconds into a render the only evidence is a prior from history; at 80%
 *    the render has measured its own rate 100 times. A fixed +/-20% would be
 *    over-confident at the start and over-cautious at the end.
 *
 * 3. NO ESTIMATE IS BETTER THAN A GUESSED ONE. `estimateEta` returns null until
 *    it has either measured progress or a stored rate for this exact model. The
 *    caller renders the elapsed clock alone in that case, which is a true
 *    statement; "about 5 minutes" from nothing is not.
 *
 * 4. THE COUNTDOWN DECREASES. Between revisions the band ticks down once a
 *    second by construction, because it is stored as a DEADLINE and rendered as
 *    `deadline - now`. A revision that stays inside the advertised band does not
 *    move it. A revision that leaves the band re-issues it -- which may push the
 *    number up, and must, because a countdown that can only decrease would
 *    silently sit at "any moment now" through a genuine slowdown. That case is
 *    flagged (`revised: true`) rather than hidden.
 */

/**
 * Where an estimate's evidence came from. Rendered, so the user can weigh it.
 *
 * THERE IS DELIBERATELY NO 'server' BASIS (Phase 3 review, finding 3). An
 * earlier draft had one, documented as "the server's eta_seconds wins when it is
 * real, because it is timed against the steps the GPU is actually executing".
 * That premise is false: `/v1/images/status` returns `(total - current) * 1.0f`
 * and `/v1/videos/status` returns `remaining_work * 2.0f`. Both are hardcoded
 * rates, not measurements. The branch was dead — both callers passed null — but
 * a live-looking branch with a comment asserting soundness is how the laundering
 * this module exists to prevent gets wired up by the next person.
 */
export type EtaBasis =
	| 'measured' // this render's observed rate
	| 'history' // a rate learned from previous renders of this model
	| 'blend'; // history early on, sliding into measured

export interface EtaBand {
	/** Seconds remaining, optimistic end. Never negative. */
	lowSeconds: number;
	/** Seconds remaining, pessimistic end. Always >= lowSeconds. */
	highSeconds: number;
	basis: EtaBasis;
	/** True when this estimate left the previously advertised band. */
	revised: boolean;
}

/**
 * One unit of render work.
 *
 * `steps x frames x megapixels`. This is the product the server's own capacity
 * arithmetic uses and the one a diffusion render's cost is genuinely linear in,
 * which is what makes a rate learned from a 16-frame clip usable on a 64-frame
 * one. An image is a one-frame video for this purpose.
 */
export function workUnits(params: {
	steps: number;
	frames?: number | null;
	width: number;
	height: number;
}): number {
	const { steps, width, height } = params;
	const frames = params.frames && params.frames > 0 ? params.frames : 1;
	if (steps <= 0 || width <= 0 || height <= 0) return 0;
	return steps * frames * ((width * height) / 1_000_000);
}

/** "832x480" -> {width, height}; null on anything that is not that shape. */
export function parseSize(size: string | null | undefined): { width: number; height: number } | null {
	if (!size) return null;
	const m = /^(\d+)\s*[x×]\s*(\d+)$/i.exec(size.trim());
	if (!m) return null;
	const width = Number(m[1]);
	const height = Number(m[2]);
	if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return null;
	return { width, height };
}

/**
 * Relative uncertainty on the remaining time, given how much of the render has
 * been observed.
 *
 * Deliberately wide and deliberately simple. At the very start the only claim
 * defensible from a stored median is "within about a factor of two"; by the end
 * the remaining time is a small extrapolation from a rate measured over minutes.
 * The curve between the two is linear in observed progress because there is no
 * evidence in this codebase for any particular shape, and inventing one would be
 * the fake precision this file exists to avoid.
 */
export function bandWidth(progress: number, basis: EtaBasis): number {
	// NaN in must not become NaN on screen (review finding 4): a non-numeric
	// progress used to propagate to both band ends, and `formatEtaBand` then
	// COLLAPSED them (they compare equal) into a literal "~NaN:NaN left" —
	// fake precision on a non-number, which is the worst of both failures.
	const p = Number.isFinite(progress) ? Math.min(1, Math.max(0, progress)) : 0;
	const fromPrior = basis === 'history' ? 0.6 : 0.45;
	return fromPrior - (fromPrior - 0.12) * p;
}

/** Median, because one stalled render should not move a learned rate. */
export function median(xs: number[]): number | null {
	if (xs.length === 0) return null;
	const s = [...xs].sort((a, b) => a - b);
	const mid = s.length >> 1;
	return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

export interface EtaInputs {
	/** 0..1, the server's progress or the client's own. */
	progress: number;
	/** Milliseconds since the render started. */
	elapsedMs: number;
	/** Seconds per work unit, learned from this model's history. */
	priorSecondsPerUnit?: number | null;
	/** The work this render represents, for the prior to be applied to. */
	units?: number | null;
	/** The band currently on screen, so a revision inside it does not jitter. */
	previous?: EtaBand | null;
}

/**
 * The estimate, or null when there is not enough to say anything true.
 *
 * PRECEDENCE. The server's `eta_seconds` wins when it is real, because it is
 * timed against the steps the GPU is actually executing. Otherwise: the
 * render's own measured rate once there is enough of it, a stored prior before
 * that, and a blend of the two across the handover so the number does not jump
 * at whatever threshold we picked.
 */
export function estimateEta(input: EtaInputs): EtaBand | null {
	// EVERY INPUT IS VALIDATED (review finding 4). `updateImageProgress` passes
	// `event.progress` straight through, so an SSE frame missing the field —
	// which the server does emit — reached the arithmetic as undefined. Refusing
	// to estimate is the honest response to an unusable input; NaN is not.
	if (!Number.isFinite(input.progress) || !Number.isFinite(input.elapsedMs)) return null;
	const progress = Math.min(1, Math.max(0, input.progress));
	const elapsedSec = Math.max(0, input.elapsedMs) / 1000;

	// This render's own rate. Needs BOTH a non-trivial amount of progress and a
	// non-trivial amount of time: 2% after 400ms is noise, and dividing by it
	// produces the wild first estimate that makes users stop trusting the field.
	const measured =
		progress >= 0.03 && elapsedSec >= 3 ? elapsedSec * (1 / progress - 1) : null;

	// The prior, from previous renders of this model.
	const priorRate = input.priorSecondsPerUnit;
	const units = input.units;
	const prior =
		Number.isFinite(priorRate) &&
		(priorRate as number) > 0 &&
		Number.isFinite(units) &&
		(units as number) > 0
			? Math.max(0, (priorRate as number) * (units as number) - elapsedSec)
			: null;

	if (measured === null && prior === null) return null;
	if (measured === null) return finish(prior!, progress, 'history', input.previous);
	if (prior === null) return finish(measured, progress, 'measured', input.previous);

	// Handover. Fully the prior at 3% observed, fully measured at 25%, linear
	// between -- so the two sources cross over without a visible step.
	const w = Math.min(1, Math.max(0, (progress - 0.03) / (0.25 - 0.03)));
	const blended = prior * (1 - w) + measured * w;
	return finish(blended, progress, w >= 0.999 ? 'measured' : 'blend', input.previous);
}

function finish(
	remaining: number,
	progress: number,
	basis: EtaBasis,
	previous: EtaBand | null | undefined
): EtaBand | null {
	// Last gate before anything reaches a formatter.
	if (!Number.isFinite(remaining)) return previous ?? null;
	const r = Math.max(0, remaining);
	const w = bandWidth(progress, basis);
	const low = Math.max(0, r * (1 - w));
	const high = r * (1 + w);

	// RULE 4. A revision that still sits inside the band already on screen is not
	// shown as a change -- the countdown simply carries on. One that has left it
	// replaces the band and says so.
	if (previous && r >= previous.lowSeconds && r <= previous.highSeconds) {
		return { ...previous, basis, revised: false };
	}
	return { lowSeconds: low, highSeconds: high, basis, revised: previous != null };
}

/** "0:07", "4:12", "1:02:30". Always a clock, never "252 seconds". */
export function formatDuration(seconds: number): string {
	// Defence in depth for the same finding: a formatter is the last place a
	// non-number can still become user-visible text.
	if (!Number.isFinite(seconds)) return '--:--';
	const s = Math.max(0, Math.round(seconds));
	const h = Math.floor(s / 3600);
	const m = Math.floor((s % 3600) / 60);
	const sec = s % 60;
	if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`;
	return `${m}:${String(sec).padStart(2, '0')}`;
}

/**
 * The band as a sentence.
 *
 * COLLAPSES TO ONE FIGURE ONLY WHEN THE TWO ENDS ROUND TO THE SAME CLOCK. Two
 * identical numbers either side of an en dash read as a bug, and at ten seconds
 * out the band genuinely is one number.
 */
export function formatEtaBand(band: EtaBand): string {
	const lo = formatDuration(band.lowSeconds);
	const hi = formatDuration(band.highSeconds);
	if (lo === hi) return `~${lo} left`;
	return `${lo}–${hi} left`;
}

// ── THE LEARNED RATE ────────────────────────────────────────────────────────
//
// "Per-model rates are knowable from history" -- so learn them. Every completed
// render contributes seconds-per-work-unit for its model, and the median of the
// last few is the prior the next render of that model starts from. Stored in
// localStorage because it is a convenience, not a record: losing it costs the
// first ten seconds of one render's estimate and nothing else.

// v2: the key is now `<surface>|<model id>` (review finding 7). v1 was one flat
// object keyed on a raw model id, so the image and video surfaces shared a
// bucket on the same steps x frames x megapixels basis, and two models with the
// same basename in different scanned directories shared one too — ids are bare
// filenames (`diffusion_pytorch_model.gguf` is the canonical HF name). A bumped
// key rather than a migration: the worst case is one render without an estimate.
const RATE_KEY = 'llama:render-rates:v2';
const RATES_PER_MODEL = 8;

type RateTable = Record<string, number[]>;

function readRates(): RateTable {
	try {
		const raw = localStorage.getItem(RATE_KEY);
		if (!raw) return {};
		const parsed: unknown = JSON.parse(raw);
		if (!parsed || typeof parsed !== 'object') return {};
		const out: RateTable = {};
		for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
			if (Array.isArray(v)) {
				const nums = v.filter((n): n is number => typeof n === 'number' && n > 0 && isFinite(n));
				if (nums.length) out[k] = nums.slice(-RATES_PER_MODEL);
			}
		}
		return out;
	} catch {
		// Private browsing, a full quota, a corrupt entry. A missing prior is a
		// slightly later first estimate, never a failure.
		return {};
	}
}

/** Seconds per work unit for this model, or null if it has never finished one. */
/** `image|sd15-q8_0.gguf`. Surface-scoped so a video rate cannot price an image. */
export function rateKey(
	surface: 'image' | 'video',
	modelId: string | null | undefined
): string | null {
	const id = (modelId ?? '').trim();
	return id ? `${surface}|${id}` : null;
}

export function getPriorSecondsPerUnit(modelKey: string | null | undefined): number | null {
	if (!modelKey) return null;
	const table = readRates();
	return median(table[modelKey] ?? []);
}

/** Record a finished render. Silently a no-op if the numbers are unusable. */
export function recordRenderRate(
	modelKey: string | null | undefined,
	units: number,
	elapsedMs: number
): void {
	if (!modelKey || units <= 0) return;
	const seconds = elapsedMs / 1000;
	// Under a second of work is a cancelled render or a cached result, and it
	// would poison the median for every real one.
	//
	// AND AN UPPER BOUND (review finding 8). Elapsed is measured from the click,
	// and the server serialises renders on one mutex — so a request queued behind
	// another client's job learns that client's wait as this model's rate. Six
	// hours of "work" for one unit is not a rate, it is a queue.
	if (!isFinite(seconds) || seconds < 1) return;
	const perUnit = seconds / units;
	if (!isFinite(perUnit) || perUnit > 3600) return;
	try {
		const table = readRates();
		const list = table[modelKey] ?? [];
		list.push(perUnit);
		table[modelKey] = list.slice(-RATES_PER_MODEL);
		localStorage.setItem(RATE_KEY, JSON.stringify(table));
	} catch {
		// See readRates.
	}
}
