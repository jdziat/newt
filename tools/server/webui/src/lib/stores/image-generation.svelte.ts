import { v4 as uuid } from 'uuid';
import { ImageGenerationService, type ImageSSECallbacks } from '$lib/services/image-generation';
import { GenerationCancelService } from '$lib/services/generation-cancel';
import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
import { activityStore } from '$lib/stores/generation-activity.svelte';
import { parseSize, workUnits, rateKey } from '$lib/utils/render-eta';
import type {
	ImageGenerationRequest,
	ImageGenerationResponse,
	ImageSSEEvent,
	StoredGeneration
} from '$lib/types';

export interface ImageGeneration {
	sampler?: 'euler' | 'euler_ancestral';
	eta?: number;
	id: string;
	prompt: string;
	negative_prompt: string;
	size: string;
	steps: number;
	cfg_scale: number;
	seed: number;
	created: number;
	images: string[]; // base64 PNG data
	/**
	 * The caption the server actually generated from, when it differs (P1-3).
	 * Absent when the server sent none.
	 */
	revised_prompt?: string;
}

class ImageGenerationStore {
	generations = $state<ImageGeneration[]>([]);
	isGenerating = $state(false);
	currentProgress = $state<ImageSSEEvent | null>(null);
	error = $state<string | null>(null);
	private abortController: AbortController | null = null;

	// Reference-conditioned generation: routes through /v1/images/edits, which
	// for FLUX.2 Klein is TRUE reference conditioning (the images ride the DiT
	// sequence as clean tokens) and for classic models is img2img. No SSE on
	// that endpoint, so this is the plain-response path with the same history
	// bookkeeping as generate().
	//
	// N-ARY, BECAUSE THE MODELS ARE. FLUX.2 Klein accepts four reference
	// images; the classic img2img types accept exactly one; Krea-2-Turbo and
	// the other single-stream DiTs accept none and answer HTTP 400
	// `unsupported_operation`. The form reads that bound off the loaded model's
	// `capabilities` and only ever hands this array a length the server has
	// already said it will take -- so this method does NOT re-clamp, it sends
	// what it was given and lets the server's own refusal speak if the form was
	// wrong.
	async generateWithReferences(
		params: ImageGenerationRequest,
		referencesB64: string[]
	): Promise<void> {
		if (referencesB64.length === 0) return;
		if (params.sampler !== undefined || params.eta !== undefined) {
			this.error = 'Sampler selection is supported only for text-to-image generation.';
			return;
		}
		if (this.isGenerating) return;
		this.isGenerating = true;
		this.error = null;
		this.currentProgress = null;
		this.abortController = new AbortController();
		activityStore.setActive('image', params.prompt, {
			modelKey:
				rateKey('image', params.model || diffusionModelsStore.loadedImageModel?.id) ?? undefined
		});
		if (!params.model) {
			const modelInfo = diffusionModelsStore.loadedImageModel;
			if (modelInfo) params = { ...params, model: modelInfo.id };
		}
		// Edits return one JSON response; follow the live status while it runs.
		// Keep late polls from overwriting the next request's activity.
		let finished = false;
		let polling = false;
		const progressPoll = setInterval(async () => {
			if (polling || finished) return;
			polling = true;
			try {
				const status = await ImageGenerationService.getStatus();
				if (!finished && status.is_generating && status.current_step > 0) {
					this.currentProgress = {
						step: status.current_step,
						total_steps: status.total_steps,
						progress: status.progress
					};
					activityStore.updateImageProgress(this.currentProgress);
				}
			} catch {
				// The edit response remains authoritative if a status poll fails.
			} finally {
				polling = false;
			}
		}, 1000);
		try {
			const result = await ImageGenerationService.edit(
				{
					// `images`, never `image`: sending both is a 400 by contract, and
					// the array form is the one that can carry more than one.
					images: referencesB64,
					prompt: params.prompt,
					size: params.size,
					// NO `model` field: /v1/images/edits serves the LOADED model and
					// silently ignores unknown keys (it lacks the generations
					// endpoint's strict validation) -- the picker loads the model
					// before this call, so the field would be a lie in waiting.
					negative_prompt: params.negative_prompt,
					steps: params.steps,
					cfg_scale: params.cfg_scale,
					seed: params.seed,
					// Forwarded explicitly, like every other field here: the edit
					// body is built key by key rather than spread, so a `lora` the
					// form selected would otherwise be dropped on this path and the
					// edit would silently run the unstyled model.
					lora: params.lora,
					response_format: 'b64_json'
				},
				this.abortController.signal
			);
			await this.addGeneration(params, result);
		} catch (err) {
			if (err instanceof Error && err.name !== 'AbortError') {
				this.error = err.message;
			}
		} finally {
			finished = true;
			clearInterval(progressPoll);
			this.isGenerating = false;
			this.currentProgress = null;
			this.abortController = null;
			activityStore.clearActive();
		}
	}

	/**
	 * One-element wrapper kept for callers that hold a single reference.
	 * Identical wire behaviour: it becomes a one-element `images` array.
	 */
	async generateWithReference(params: ImageGenerationRequest, referenceB64: string): Promise<void> {
		return this.generateWithReferences(params, [referenceB64]);
	}

	/**
	 * Returns the finished response, or null when nothing rendered (a render
	 * was already running, the user cancelled, or the server refused --
	 * `this.error` carries the reason). The gallery path ignores the value;
	 * the chat's generate_image tool needs the PNG back to attach it to the
	 * assistant's message, and re-reading it out of `this.generations` would
	 * race with a concurrent render.
	 */
	async generate(params: ImageGenerationRequest): Promise<ImageGenerationResponse | null> {
		if (this.isGenerating) return null;

		this.isGenerating = true;
		this.error = null;
		this.currentProgress = null;
		this.abortController = new AbortController();

		// P2-1: hand the activity store the work this render represents, so its
		// ETA can be a rate learned from this model's own history rather than a
		// guess. `size` is the request's here and NOT the rendered size -- unlike
		// the result card (P1-4), an estimate made before the render exists can
		// only use what was asked for, and being wrong by a resolution factor
		// widens the band rather than misreporting a finished artifact.
		const dims = parseSize(params.size);
		activityStore.setActive('image', params.prompt, {
			units: dims ? workUnits({ steps: params.steps ?? 0, frames: 1, ...dims }) : undefined,
			// Surface-scoped and empty-safe (review findings 7 and 13): `??` does
			// not catch `''`, so a blank id used to silently disable rate
			// learning instead of falling through to the loaded model.
			modelKey:
				rateKey('image', params.model || diffusionModelsStore.loadedImageModel?.id) ?? undefined
		});

		// Inject loaded model ID into request if not already specified
		if (!params.model) {
			const modelInfo = diffusionModelsStore.loadedImageModel;
			if (modelInfo) {
				params = { ...params, model: modelInfo.id };
			}
		}

		try {
			if (params.stream) {
				const response = await ImageGenerationService.generate(params, this.abortController.signal);

				const callbacks: ImageSSECallbacks = {
					onStarted: (id) => activityStore.trackImageGeneration(id),
					onCancelled: () => {
						activityStore.clearActive();
					},
					onProgress: (event) => {
						this.currentProgress = event;
						activityStore.updateImageProgress(event);
					},
					onComplete: (result) => {
						void this.addGeneration(params, result);
					},
					onError: (err) => {
						this.error = err.message;
					}
				};

				const finalResponse = await ImageGenerationService.handleSSEStream(response, callbacks);

				// If SSE didn't produce a complete callback, check for final response
				if (
					finalResponse &&
					!this.generations.some((g) =>
						finalResponse.id ? g.id === finalResponse.id : g.created === finalResponse.created
					)
				) {
					await this.addGeneration(params, finalResponse);
				}
				return finalResponse;
			} else {
				const response = await ImageGenerationService.generate(
					{ ...params, stream: false },
					this.abortController.signal
				);
				const result: ImageGenerationResponse = await response.json();
				await this.addGeneration(params, result);
				return result;
			}
		} catch (err) {
			if (err instanceof Error && err.name !== 'AbortError') {
				this.error = err.message;
			}
		} finally {
			this.isGenerating = false;
			this.currentProgress = null;
			this.abortController = null;
			if (this.error) {
				activityStore.clearActive();
			}
		}
		return null;
	}

	cancelGeneration(): void {
		this.abortController?.abort();
		GenerationCancelService.cancelImage().catch(() => {});
		activityStore.clearActive();
	}

	clearGenerations(): void {
		this.generations = [];
	}

	removeGeneration(id: string): void {
		this.generations = this.generations.filter((g) => g.id !== id);
	}

	private async addGeneration(
		params: ImageGenerationRequest,
		response: ImageGenerationResponse
	): Promise<void> {
		const images = response.data.map((d) => d.b64_json).filter((b): b is string => !!b);

		if (images.length === 0) return;

		const generation: ImageGeneration = {
			id: response.id || uuid(),
			prompt: params.prompt,
			negative_prompt: params.negative_prompt ?? '',
			size: params.size ?? '512x512',
			steps: params.steps ?? 20,
			cfg_scale: params.cfg_scale ?? 7.0,
			seed: response.seed ?? params.seed ?? -1,
			sampler: response.sampler ?? params.sampler,
			eta: response.eta ?? params.eta,
			created: response.created,
			images,
			// P1-3, image half. The image endpoint carries `revised_prompt` too.
			// Shown only when it differs from what was typed -- on this path the
			// server sends no `prompt_enhanced` flag to read, so the comparison
			// is the honest test available.
			revised_prompt: response.data[0]?.revised_prompt
		};

		this.generations = [generation, ...this.generations.filter((g) => g.id !== generation.id)];

		// Limit to 50 most recent
		if (this.generations.length > 50) {
			this.generations = this.generations.slice(0, 50);
		}

		// Persist to IndexedDB via activity store
		const stored: StoredGeneration = {
			id: generation.id,
			model: params.model || diffusionModelsStore.loadedImageModel?.id,
			lora: { name: params.lora?.name ?? '', scale: params.lora?.scale ?? 1 },
			retention: response.retention,
			artifacts: response.artifacts,
			type: 'image',
			prompt: generation.prompt,
			negative_prompt: generation.negative_prompt,
			size: generation.size,
			steps: generation.steps,
			cfg_scale: generation.cfg_scale,
			seed: generation.seed,
			sampler: generation.sampler,
			eta: generation.eta,
			created: generation.created,
			images: generation.images,
			thumbnail: generation.images[0],
			revised_prompt: generation.revised_prompt,
			// Phase-5 review finding 12: tiled denoising CHANGES the render, so a
			// record without it cannot honestly claim to hold "the settings that
			// produced this". It was absent from StoredGeneration entirely, which
			// made seed reuse silently incomplete.
			denoise_tile_size: params.denoise_tile_size
		};

		// AWAITED AND CAUGHT; see the same note in video-generation.svelte.ts
		// (Phase 1 review F4). A quota rejection used to become an unhandled
		// promise rejection that silently dropped the artifact from history.
		try {
			await activityStore.addCompleted(stored);
		} catch (err) {
			const detail = err instanceof Error ? err.message : String(err);
			this.error =
				'These images were generated but could not be saved to browser storage ' +
				`(${detail}). They are shown below and can be downloaded, but they will ` +
				'NOT survive a page refresh. Clearing older generations frees space.';
		}
	}
}

export const imageStore = new ImageGenerationStore();

export const imageGenerations = () => imageStore.generations;
export const isImageGenerating = () => imageStore.isGenerating;
export const imageProgress = () => imageStore.currentProgress;
export const imageError = () => imageStore.error;
