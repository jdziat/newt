import { v4 as uuid } from 'uuid';
import { VideoGenerationService } from '$lib/services/video-generation';
import { GenerationCancelService } from '$lib/services/generation-cancel';
import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
import { activityStore } from '$lib/stores/generation-activity.svelte';
import type { VideoFrameConstraint } from '$lib/utils/video-frames';
import { parseSize, workUnits, rateKey } from '$lib/utils/render-eta';
import type {
	VideoGenerationRequest,
	VideoGenerationResponse,
	VideoGenerationStatus,
	StoredGeneration
} from '$lib/types';

export interface VideoGeneration {
	id: string;
	prompt: string;
	negative_prompt: string;
	/**
	 * What the server ACTUALLY rendered at, or null when it did not say.
	 *
	 * Not the requested size. `size` is discarded for a text-only request, so a
	 * card built from the request asserted a geometry the file did not have
	 * (P1-4). Null renders as "unknown" rather than as a guess.
	 */
	size: string | null;
	/** Set only when a size was asked for and a different one came back. */
	requestedSize?: string;
	/** The server's own sentence explaining that discrepancy. */
	sizeNote?: string;
	/** The caption the text encoder actually saw (P1-3). */
	revised_prompt?: string;
	/** Whether that caption differs from what the user typed. */
	prompt_enhanced?: boolean;
	prompt_enhancer_status?: string;
	prompt_enhancer_saw_image?: boolean;
	/** Base64 WAV. Absent when the model produced no soundtrack (P1-13). */
	audio?: string;
	/** Whether the mp4 carries the track, or it must be played alongside. */
	audio_in_container?: boolean;
	/** Whether an uploaded image conditioned this render. */
	image_conditioned?: boolean;
	/** How many MSR subject references the request carried, when any did. */
	reference_count?: number;
	/**
	 * NULLABLE, AND NEVER FILLED WITH A GUESS. What the server actually rendered,
	 * or null when it did not say. See addGeneration for why a number invented
	 * here was a ship-stopper.
	 */
	frames: number | null;
	fps: number | null;
	steps: number;
	cfg_scale: number;
	seed: number;
	created: number;
	videoData?: string; // base64 MP4
	frameData?: string[]; // base64 PNGs
	model?: string;
}

/**
 * Drop `frames` from a request when the caller does not have one.
 *
 * `undefined` would already be dropped by JSON.stringify, but `null` would be
 * SENT, and the server reads a present-but-null `frames` differently from an
 * absent one. Deleting the key is the only form of "I do not know" that
 * survives serialisation.
 */
function stripUnsetFrames<T extends { frames?: number | null }>(params: T): T {
	if (params.frames === null || params.frames === undefined) {
		const { frames: _dropped, ...rest } = params;
		void _dropped;
		return rest as T;
	}
	return params;
}

class VideoGenerationStore {
	generations = $state<VideoGeneration[]>([]);
	isGenerating = $state(false);
	currentProgress = $state<VideoGenerationStatus | null>(null);
	error = $state<string | null>(null);
	/**
	 * The loaded video model's frame-count constraint, as the server enumerated
	 * it. Null until fetched, or when the server predates the field -- callers
	 * must treat null as "unknown" and leave the value alone rather than guess.
	 */
	frameConstraint = $state<VideoFrameConstraint | null>(null);
	/**
	 * The resolution the loaded video model renders at, as the server reports it
	 * (P1-4). Null when nothing is loaded, or on a server predating the field --
	 * the form then shows "unknown", which is what it actually knows.
	 *
	 * This exists so the size control can stop being a picker. `size` is
	 * discarded for a text-only request, so offering choices was offering a
	 * control that did nothing, and the result card built from that choice
	 * asserted a geometry the file did not have.
	 */
	nativeSize = $state<string | null>(null);
	private abortController: AbortController | null = null;
	private pollInterval: ReturnType<typeof setInterval> | null = null;

	/**
	 * Ask the server which frame counts the CURRENTLY LOADED video model accepts.
	 *
	 * Called on mount and again whenever the loaded video model changes: a count
	 * valid for one architecture is not valid for another (16 is AnimateDiff's
	 * default and an LTX-2.5 error), so the control has to re-derive rather than
	 * carry a stale value across a model switch.
	 */
	/**
	 * How many pixel frames of the previous render the server can continue from.
	 *
	 * 0 means there is nothing to continue and the Continue control must be off:
	 * the server answers 409 for `continue` in that state, and a button that
	 * produces a 409 is a button that lies about what it does. Cleared by a
	 * model reload and by a render on another model, which is why it is read
	 * back from the server rather than inferred from "we rendered something".
	 */
	carryFrames = $state(0);

	/**
	 * The request the last render ran with, so a continuation can inherit its
	 * prompt, model, steps and fps. Held here rather than rebuilt from the form
	 * because the form may have been edited since, and a continuation that
	 * changes model or size is refused by the server.
	 */
	lastRequest = $state<VideoGenerationRequest | null>(null);

	get canContinue(): boolean {
		return this.carryFrames > 0;
	}

	async fetchCarryFrames(): Promise<number> {
		try {
			const status = await VideoGenerationService.getModelsStatus();
			this.carryFrames = typeof status.carry_frames === 'number' ? status.carry_frames : 0;
		} catch {
			// A server that cannot answer offers no continuation; the 409 is the
			// backstop either way.
			this.carryFrames = 0;
		}
		return this.carryFrames;
	}

	async fetchFrameConstraint(): Promise<VideoFrameConstraint | null> {
		try {
			const status = await VideoGenerationService.getStatus();
			this.frameConstraint = status.frames ?? null;
			// Derived from width/height when the server sends them separately, so
			// one field is enough for the form and the two cannot disagree.
			this.nativeSize =
				status.native_size ??
				(status.width && status.height ? `${status.width}x${status.height}` : null);
		} catch {
			// A server that cannot answer leaves the control unconstrained; the
			// server's own 400 is still the backstop.
			this.frameConstraint = null;
			this.nativeSize = null;
		}
		return this.frameConstraint;
	}

	/**
	 * Returns the finished response, or null when nothing rendered (a render was
	 * already running, the user cancelled, or the server refused -- `this.error`
	 * carries the reason). The video screen ignores the value; the chat's
	 * generate_video tool needs the clip back to attach it to the assistant's
	 * message, and re-reading it out of `this.generations` would race with a
	 * concurrent render. Same contract as imageStore.generate.
	 */
	async generate(params: VideoGenerationRequest): Promise<VideoGenerationResponse | null> {
		if (this.isGenerating) return null;

		// THE UI DOES NOT INVENT A FRAME COUNT.
		//
		// A `frames` the client made up is what reached the server as 16 and
		// core-dumped it. The frame count is the model's to state -- it is what
		// determines the working-set size, and only the server knows the loaded
		// model's geometry. When the caller has no count (the constraint has not
		// resolved, or the server did not enumerate one), the field is OMITTED
		// and the server applies its own per-model recommendation. That is
		// strictly better than any guess: the server's default is guaranteed to
		// satisfy the model's own rule, and no client-side constant is.
		params = stripUnsetFrames(params);

		// `size` IS NO LONGER STRIPPED ON TEXT-ONLY REQUESTS. This store used to
		// drop it because the server discarded it (P1-4) -- but LTX-2.5 now
		// honours a per-request size override for t2v, and the form only sends
		// the field when the user actually picked a non-default size, so what
		// arrives here is load-bearing and passes through. The form itself still
		// omits `size` for the model-default case, so nothing changes for a
		// request that does not choose a size.

		// EMPTY REFERENCES ARE DROPPED, NOT SENT. `[]` is neither "no subjects"
		// nor a server default -- the field is 1..N and an empty array is a 400 --
		// so an absent key is the only way to say "none this time".
		if (params.references && params.references.length === 0) {
			const { references: _dropped, ...rest } = params;
			void _dropped;
			params = rest as VideoGenerationRequest;
		}

		this.isGenerating = true;
		this.error = null;
		this.currentProgress = null;
		this.abortController = new AbortController();

		// P2-1: the work this render represents, for the learned per-model rate.
		//
		// `nativeSize` FIRST, not the request's `size`. On a t2v request the
		// server discards `size` and renders at the model's own resolution
		// (P1-4), so costing the request's value would learn a rate against a
		// resolution that never happened -- and then apply it to the next render.
		const dims = parseSize(this.nativeSize) ?? parseSize(params.size);
		activityStore.setActive('video', params.prompt, {
			units: dims
				? workUnits({ steps: params.steps ?? 0, frames: params.frames ?? 1, ...dims })
				: undefined,
			// Surface-scoped and empty-safe (review findings 7 and 13): `??` does
			// not catch `''`, so a blank id used to silently disable rate
			// learning instead of falling through to the loaded model.
			modelKey:
				rateKey('video', params.model || diffusionModelsStore.loadedVideoModel?.id) ?? undefined
		});

		// Inject loaded model ID into request if not already specified
		if (!params.model) {
			const modelInfo = diffusionModelsStore.loadedVideoModel;
			if (modelInfo) {
				params = { ...params, model: modelInfo.id };
			}
		}

		this.startPolling();

		try {
			const result = await VideoGenerationService.generate(params, this.abortController.signal);
			await this.addGeneration(params, result);
			// A finished LTX-2.5 render leaves a tail the next one can continue
			// from. Read it back rather than assuming: a non-LTX model leaves
			// none, and so does a render that ended in an error.
			this.lastRequest = params;
			void this.fetchCarryFrames();
			return result;
		} catch (err) {
			if (err instanceof Error && err.name !== 'AbortError') {
				this.error = err.message;
			}
		} finally {
			this.stopPolling();
			this.isGenerating = false;
			this.currentProgress = null;
			this.abortController = null;
			if (this.error) {
				activityStore.clearActive();
			}
		}
		return null;
	}

	/**
	 * GONE ON PURPOSE: `generateFromImage` (P1-1).
	 *
	 * It POSTed to /v1/videos/from-image, the SVD-only path, which takes no
	 * prompt and drops an LTX-2.5 render's audio track. img2vid now goes through
	 * `generate()` above with an `image` field, which is what the server has
	 * accepted since Task 9 and is one pipeline with t2v.
	 *
	 * Deleted rather than deprecated so nothing can call it by accident; the
	 * endpoint itself is untouched for non-UI callers.
	 */

	cancelGeneration(): void {
		this.abortController?.abort();
		GenerationCancelService.cancelVideo().catch(() => {});
		activityStore.clearActive();
	}

	clearGenerations(): void {
		this.generations = [];
	}

	removeGeneration(id: string): void {
		this.generations = this.generations.filter((g) => g.id !== id);
	}

	private startPolling(): void {
		this.pollInterval = setInterval(async () => {
			try {
				const status = await VideoGenerationService.getStatus();
				this.currentProgress = status;
				activityStore.updateVideoProgress(status);
			} catch {
				// ignore polling errors
			}
		}, 1000);
	}

	private stopPolling(): void {
		if (this.pollInterval) {
			clearInterval(this.pollInterval);
			this.pollInterval = null;
		}
	}

	private async addGeneration(
		params: Partial<VideoGenerationRequest>,
		response: VideoGenerationResponse
	): Promise<void> {
		const first = response.data[0];
		if (!first) return;

		const generation: VideoGeneration = {
			id: uuid(),
			prompt: params.prompt ?? '',
			negative_prompt: params.negative_prompt ?? '',
			// THE SIZE THAT CAME BACK, NOT THE ONE THAT WENT OUT (P1-4).
			//
			// This was `params.size ?? '512x512'`, and on a t2v request the server
			// DISCARDS `size` -- so the card asserted 512x512 over a clip that was
			// actually 832x480, and would have gone on asserting it however the
			// dropdown was set. `first.size` is derived from the returned video's
			// own width and height. Null when the server predates the field: an
			// absent size renders as "unknown", which is the honest fallback, and
			// no longer as a number nobody measured.
			size: first.size ?? null,
			requestedSize:
				first.requested_size ?? (first.size_honored === false ? params.size : undefined),
			sizeNote: first.size_note,
			// P0-2. This defaulted to a hardcoded 16, and 16 at 832x480 x 25 steps
			// is the exact request the journal recorded aborting the server. The
			// record now reports what came BACK -- `frames_rendered` is the count
			// the server decoded, on every response format -- falling back to the
			// returned frame array, then to what was asked for, then to null.
			frames: first.frames_rendered ?? first.frames?.length ?? params.frames ?? null,
			fps: first.fps ?? params.fps ?? null,
			steps: params.steps ?? 25,
			cfg_scale: params.cfg_scale ?? 7.0,
			seed: params.seed ?? -1,
			created: response.created,
			videoData: first.b64_json,
			frameData: first.frames,
			model: first.model,
			// ── The enhancer, surfaced (P1-3) ────────────────────────────────
			//
			// A resident Gemma-4 rewrites a three-word prompt into ~190 words
			// before the text encoder sees it. `revised_prompt` is what actually
			// produced this clip; without it the user cannot tell why the result
			// does not match what they typed, and cannot reproduce it.
			//
			// Kept even when identical to the prompt: `prompt_enhanced` is the
			// field that says whether it differs, and the card reads that rather
			// than diffing strings.
			revised_prompt: first.revised_prompt,
			prompt_enhanced: first.prompt_enhanced,
			prompt_enhancer_status: first.prompt_enhancer_status,
			prompt_enhancer_saw_image: first.prompt_enhancer_saw_image,
			// ── Audio (P1-13) ────────────────────────────────────────────────
			// ABSENT means no soundtrack. The UI reflects what the artifact
			// contains rather than assuming either way.
			audio: first.audio,
			audio_in_container: first.audio_in_container,
			image_conditioned: params.image !== undefined,
			reference_count: params.references?.length
		};

		this.generations = [generation, ...this.generations];

		if (this.generations.length > 20) {
			this.generations = this.generations.slice(0, 20);
		}

		// Persist to IndexedDB via activity store
		const stored: StoredGeneration = {
			id: generation.id,
			type: 'video',
			prompt: generation.prompt,
			negative_prompt: generation.negative_prompt,
			size: generation.size ?? '',
			requested_size: generation.requestedSize,
			steps: generation.steps,
			cfg_scale: generation.cfg_scale,
			seed: generation.seed,
			created: generation.created,
			videoData: generation.videoData,
			frameData: generation.frameData,
			thumbnail: generation.frameData?.[0],
			// PERSISTED NOW. These were dropped, so a video rehydrated from
			// IndexedDB could not render the "Nf @ Mfps" line the sidebar shows
			// -- which was half the reason the sidebar read the volatile list
			// instead and lost everything to a refresh (P0-5).
			frames: generation.frames,
			fps: generation.fps,
			revised_prompt: generation.revised_prompt,
			prompt_enhanced: generation.prompt_enhanced,
			prompt_enhancer_status: generation.prompt_enhancer_status,
			prompt_enhancer_saw_image: generation.prompt_enhancer_saw_image,
			audio: generation.audio,
			audio_in_container: generation.audio_in_container,
			image_conditioned: generation.image_conditioned
		};

		// AWAITED, AND ITS FAILURE IS SPOKEN (Phase 1 review F4).
		//
		// This was a floating promise. `GenerationsDB.add` can reject -- quota
		// exceeded (50 base64 videos is a realistic exposure; the store is bounded
		// by COUNT, not by bytes), private-browsing mode, a corrupt object store
		// -- and neither awaited nor caught, that became an unhandled rejection
		// and the finished render silently never appeared in history. A silent
		// loss of exactly the artifact the persistence work exists to preserve.
		//
		// The clip is NOT lost when this fails: it is already in
		// `this.generations`, on screen, with its download control. What the user
		// is told is precisely that -- it is here now, it will not survive a
		// refresh, save it.
		try {
			await activityStore.addCompleted(stored);
		} catch (err) {
			const detail = err instanceof Error ? err.message : String(err);
			this.error =
				'This video was generated but could not be saved to browser storage ' +
				`(${detail}). It is shown below and can be downloaded, but it will NOT ` +
				'survive a page refresh. Clearing older generations frees space.';
			// The bar is cleared by the caller's finally when `error` is set;
			// the generation itself stays in the list above.
		}
	}
}

export const videoStore = new VideoGenerationStore();

export const videoGenerations = () => videoStore.generations;
export const isVideoGenerating = () => videoStore.isGenerating;
export const videoProgress = () => videoStore.currentProgress;
export const videoError = () => videoStore.error;
export const videoFrameConstraint = () => videoStore.frameConstraint;
