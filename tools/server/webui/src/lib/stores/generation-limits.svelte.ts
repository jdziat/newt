import { ImageGenerationService } from '$lib/services/image-generation';
import { VideoGenerationService } from '$lib/services/video-generation';

/**
 * THE NUMERIC BOUNDS THIS SERVER ACTUALLY ENFORCES (P2-5).
 *
 * The audit typed `steps = 9999`, the field accepted it, Generate stayed
 * enabled, and the request went out. Two separate defects behind one symptom:
 * the `min`/`max` attributes on an HTML number input do not clamp typed text,
 * and the SERVER had no bound either -- `steps`, `cfg_scale` and `seed` were
 * read out of the request body unchecked on both the image and the video path.
 *
 * Phase 3 put the bound on the server, where the render is, and published it on
 * `/v1/{images,videos}/status` under `limits`. This store reads it.
 *
 * WHY NOT A CONSTANT IN THIS FILE. A bundle is embedded in a binary at compile
 * time but is served by whatever binary is running, and operators do run mixed
 * fleets mid-deploy. A clamp hardcoded here is a clamp against the build that
 * produced the bundle. Reading the server's own numbers means the form and the
 * handler cannot disagree.
 *
 * The fallbacks below are for a server too OLD to publish `limits` -- they match
 * what this build enforces, so an older server is clamped no more tightly than
 * it would clamp itself, and the 400 remains the backstop either way.
 */

export interface NumericBound {
	min: number;
	max: number;
	multipleOf?: number;
}

export interface SurfaceLimits {
	steps: NumericBound;
	cfgScale: NumericBound;
	/** Images only. */
	n?: NumericBound;
	/** Images only. */
	denoiseTileSize?: NumericBound;
	/** Video only. */
	fps?: NumericBound;
	dimension?: NumericBound;
}

const IMAGE_FALLBACK: SurfaceLimits = {
	steps: { min: 1, max: 150 },
	cfgScale: { min: 0, max: 30 },
	n: { min: 1, max: 10 },
	denoiseTileSize: { min: 0, max: 2048 },
	dimension: { min: 64, max: 4096, multipleOf: 8 }
};

const VIDEO_FALLBACK: SurfaceLimits = {
	steps: { min: 1, max: 150 },
	cfgScale: { min: 0, max: 30 },
	fps: { min: 1, max: 60 },
	dimension: { min: 64, max: 2048, multipleOf: 8 }
};

function bound(raw: unknown, fallback: NumericBound): NumericBound {
	if (!raw || typeof raw !== 'object') return fallback;
	const o = raw as Record<string, unknown>;
	const num = (v: unknown, d: number) => (typeof v === 'number' && isFinite(v) ? v : d);
	const min = num(o.min, fallback.min);
	const max = num(o.max, fallback.max);
	// A server that published a nonsensical range is not one to clamp against.
	if (max < min) return fallback;
	const mult = typeof o.multiple_of === 'number' && o.multiple_of > 0 ? o.multiple_of : undefined;
	return mult ? { min, max, multipleOf: mult } : { min, max };
}

class GenerationLimitsStore {
	image = $state<SurfaceLimits>(IMAGE_FALLBACK);
	video = $state<SurfaceLimits>(VIDEO_FALLBACK);
	/** True once at least one status answered; the forms do not wait on it. */
	loaded = $state(false);

	/**
	 * P2-9. Whether this server can actually produce live latent previews.
	 *
	 * Previews are decoded by TAESD, a ~10 MB tiny VAE the server auto-discovers
	 * in its models directory. On a host that has one, every SSE progress event
	 * carries a `preview`; on a host that does not, the callback is never
	 * installed and the stream carries progress only. That is why the functional
	 * audit and the design review disagreed about whether the checkbox works --
	 * they were on different hosts.
	 *
	 * NULL means "not asked yet", and the control stays as it was rather than
	 * flickering to disabled on load.
	 */
	previewAvailable = $state<boolean | null>(null);

	private inFlight: Promise<void> | null = null;

	/** Idempotent. Safe to call from every form's onMount. */
	async refresh(): Promise<void> {
		if (this.inFlight) return this.inFlight;
		this.inFlight = this.doRefresh().finally(() => {
			this.inFlight = null;
		});
		return this.inFlight;
	}

	private async doRefresh(): Promise<void> {
		const [img, vid] = await Promise.allSettled([
			ImageGenerationService.getStatus(),
			VideoGenerationService.getStatus()
		]);

		if (img.status === 'fulfilled') {
			const pa = (img.value as unknown as Record<string, unknown>).preview_available;
			// A server too old to publish the field is left as null -- unknown, not
			// unavailable. Disabling a control because an older build did not
			// answer a question would be its own dishonesty.
			if (typeof pa === 'boolean') this.previewAvailable = pa;
			const l = (img.value as unknown as Record<string, unknown>).limits as
				| Record<string, unknown>
				| undefined;
			if (l) {
				this.image = {
					steps: bound(l.steps, IMAGE_FALLBACK.steps),
					cfgScale: bound(l.cfg_scale, IMAGE_FALLBACK.cfgScale),
					n: bound(l.n, IMAGE_FALLBACK.n!),
					denoiseTileSize: bound(l.denoise_tile_size, IMAGE_FALLBACK.denoiseTileSize!),
					dimension: bound(l.dimension, IMAGE_FALLBACK.dimension!)
				};
			}
			this.loaded = true;
		}

		if (vid.status === 'fulfilled') {
			const l = (vid.value as unknown as Record<string, unknown>).limits as
				| Record<string, unknown>
				| undefined;
			if (l) {
				this.video = {
					steps: bound(l.steps, VIDEO_FALLBACK.steps),
					cfgScale: bound(l.cfg_scale, VIDEO_FALLBACK.cfgScale),
					fps: bound(l.fps, VIDEO_FALLBACK.fps!),
					dimension: bound(l.dimension, VIDEO_FALLBACK.dimension!)
				};
			}
			this.loaded = true;
		}
	}
}

export const generationLimits = new GenerationLimitsStore();

/**
 * Clamp a typed value into a bound, on blur.
 *
 * RETURNS THE CLAMPED VALUE AND WHETHER IT MOVED, because a value that silently
 * changes under the user is its own defect: the caller shows a note saying what
 * happened and why. A non-numeric entry falls back to the value that was there
 * before rather than to the minimum -- emptying a field and tabbing away should
 * not silently set steps to 1.
 */
export function clampToBound(
	value: unknown,
	b: NumericBound,
	previous: number
): { value: number; clamped: boolean } {
	// `Number('')`, `Number(null)` and `Number([])` are all 0, which would clamp
	// an EMPTIED field to the minimum -- tabbing out of a blank steps box would
	// silently set it to 1. Only a real number, or a string that is one, counts.
	const isEmpty = value === '' || value === null || value === undefined;
	const n = typeof value === 'number' ? value : isEmpty ? NaN : Number(value);
	if (!isFinite(n)) return { value: previous, clamped: false };
	if (n < b.min) return { value: b.min, clamped: true };
	if (n > b.max) return { value: b.max, clamped: true };
	return { value: n, clamped: false };
}
