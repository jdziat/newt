import { DiffusionModelsService } from '$lib/services/diffusion-models';
import { VideoGenerationService } from '$lib/services/video-generation';
import type { DiffusionModelCapabilities, DiffusionModelInfo } from '$lib/types';

const STORAGE_KEY = 'llama-diffusion-selections';

interface LoraEntry {
	path: string;
	name: string;
	scale: number;
}

interface AdapterEntry {
	path: string;
	name: string;
	strength: number;
}

interface SavedSelections {
	lastImageModelId?: string;
	lastVideoModelId?: string;
	loras?: LoraEntry[];
	videoLora?: LoraEntry | null;
	videoLoraPick?: VideoLoraPick | null;
	controlnet?: AdapterEntry | null;
	ipAdapter?: AdapterEntry | null;
}

/** The adapter the user wants merged into the NEXT video model load. */
export interface VideoLoraPick {
	id: string; // the adapter's catalogue id (what /v1/videos/models/load's `lora` takes)
	scale: number;
}

/**
 * DiffusionModelsStore - Svelte 5 runes-based store for diffusion model state management
 *
 * Manages:
 * - Available diffusion models (fetched from API)
 * - Currently loaded image/video models
 * - LoRA adapter stack
 * - ControlNet and IP-Adapter state
 * - localStorage persistence of last selections
 */
class DiffusionModelsStore {
	// ─────────────────────────────────────────────────────────────────────────────
	// State
	// ─────────────────────────────────────────────────────────────────────────────

	allModels = $state<DiffusionModelInfo[]>([]);
	loading = $state(false);
	modelLoading = $state(false);
	error = $state<string | null>(null);
	loadedImageModel = $state<DiffusionModelInfo | null>(null);
	loadedVideoModel = $state<DiffusionModelInfo | null>(null);
	// THE ADAPTER MERGED INTO THE LOADED VIDEO MODEL, or null. A video adapter is
	// not a render-time knob like the image LoRA stack: the server folds it into
	// the weights at load time and cannot take it back out, so it is part of the
	// loaded model's identity and is read back from /v1/videos/models/status
	// rather than remembered client-side. Changing it is a reload.
	videoLora = $state<LoraEntry | null>(null);
	// THE USER'S INTENT, as distinct from the server's fact above. Every load of
	// a video model, whether from the adapter panel's Apply or from the model
	// sidebar, merges this pick; before 2026-09-14 only Apply did, so choosing
	// an adapter and then loading the model from the sidebar (the natural
	// order) sent `{model}` alone and the panel said "None merged" -- three
	// times in a row on the CUDA host, with the user concluding adapter loading
	// was broken. Persisted with the other selections. Follows the server only
	// when the server reports an adapter (so a completed merge is reflected);
	// a load that ends with none merged leaves the pick standing for a retry.
	videoLoraPick = $state<VideoLoraPick | null>(null);
	/**
	 * WHETHER THE RESIDENT VIDEO MODEL CAN TAKE MSR SUBJECT REFERENCES.
	 *
	 * The server's own answer (GET /v1/videos/models/status,
	 * `references_supported`), not a guess from the model id. Null on a server
	 * older than the flag, which reads as "unknown" -- and unknown offers no
	 * control, because the generation route would refuse the references.
	 */
	videoReferencesSupported = $state<boolean | null>(null);
	loras = $state<LoraEntry[]>([]);
	controlnet = $state<AdapterEntry | null>(null);
	ipAdapter = $state<AdapterEntry | null>(null);

	// ─────────────────────────────────────────────────────────────────────────────
	// Derived getters - filtered model lists by category
	// ─────────────────────────────────────────────────────────────────────────────

	get imageModels(): DiffusionModelInfo[] {
		return this.allModels.filter((m) => m.category === 'image');
	}

	get videoModels(): DiffusionModelInfo[] {
		return this.allModels.filter((m) => m.category === 'video');
	}

	get loraModels(): DiffusionModelInfo[] {
		return this.allModels.filter((m) => m.category === 'lora');
	}

	get controlnetModels(): DiffusionModelInfo[] {
		return this.allModels.filter((m) => m.category === 'controlnet');
	}

	get ipAdapterModels(): DiffusionModelInfo[] {
		return this.allModels.filter((m) => m.category === 'ipadapter');
	}

	get vaeModels(): DiffusionModelInfo[] {
		return this.allModels.filter((m) => m.category === 'vae');
	}

	get unknownModels(): DiffusionModelInfo[] {
		return this.allModels.filter((m) => m.category === 'unknown');
	}

	/**
	 * What the LOADED image model can be asked to do, never null.
	 *
	 * Two cases collapse to the same conservative answer -- no model loaded, and
	 * a server too old to send a `capabilities` block -- and both resolve to
	 * `edit: false`, `max_reference_images: 0`. That is deliberate: the defect
	 * this exists to fix is a UI that offered a reference image to a model with
	 * no path for one, so "unknown" must not mean "offer it anyway". A server
	 * that does send capabilities is believed verbatim.
	 */
	get loadedImageCapabilities(): DiffusionModelCapabilities {
		return (
			this.loadedImageModel?.capabilities ?? {
				txt2img: true,
				edit: false,
				max_reference_images: 0,
				lora: false
			}
		);
	}

	/**
	 * LoRA adapters that can be merged into the model loaded RIGHT NOW.
	 *
	 * `lora_compatible` is computed server-side (it is the side that knows both
	 * the adapter's `lora.base_arch` and the loaded model's architecture), and
	 * an older server sends neither it nor `capabilities.lora`. Both absences
	 * resolve to "offer nothing", for the same reason the reference control
	 * does: a control the server will refuse is worse than no control.
	 */
	get compatibleLoras(): DiffusionModelInfo[] {
		if (!this.loadedImageCapabilities.lora) return [];
		return this.loraModels.filter((m) => m.lora_compatible === true);
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Model fetching
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Fetch all available diffusion models from the API
	 */
	private modelChangeVersion = 0;
	private appliedModelVersion = -1;
	private modelListRequest: Promise<void> | null = null;

	async fetchModels(): Promise<void> {
		while (this.modelListRequest) {
			await this.modelListRequest;
			if (this.appliedModelVersion === this.modelChangeVersion) return;
		}
		const request = this.fetchModelRows();
		this.modelListRequest = request;
		try {
			await request;
		} finally {
			if (this.modelListRequest === request) this.modelListRequest = null;
		}
	}

	private async fetchModelRows(): Promise<void> {
		const version = this.modelChangeVersion;

		this.loading = true;
		this.error = null;

		try {
			const response = await DiffusionModelsService.list();
			// A response started before a load/unload must not restore the old
			// resident row (and its defaults) over the new selection.
			if (version !== this.modelChangeVersion) return;
			this.allModels = response.data;
			this.appliedModelVersion = version;

			// Update loaded model references from server state
			this.loadedImageModel =
				this.allModels.find((m) => m.status === 'loaded' && m.category === 'image') ?? null;
			// THE VIDEO CONTEXT IS A DIFFERENT CONTEXT, AND THIS LIST DOES NOT
			// DESCRIBE IT. /v1/diffusion/models reports what the IMAGE pipeline
			// holds; a video model resident in the video context appears here with
			// status 'available'. Reading the video selection out of this list was
			// therefore always going to be wrong, and it is the reason the frame
			// stepper never saw a loaded model. Ask the video subsystem instead.
			this.loadedVideoModel = await this.resolveLoadedVideoModel();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to fetch diffusion models';
		} finally {
			this.loading = false;
		}
	}

	/**
	 * Which video model the SERVER'S VIDEO CONTEXT holds, reconciled against the
	 * indexed model list. Null when none is loaded, or when the server is too old
	 * to report it -- in which case we fall back to the diffusion list's own
	 * answer, which is what shipped before and is no worse than it was.
	 */
	private async resolveLoadedVideoModel(): Promise<DiffusionModelInfo | null> {
		const fromDiffusionList =
			this.allModels.find((m) => m.status === 'loaded' && m.category === 'video') ?? null;
		try {
			// references_supported is published on the MODEL status document, not
		// the generation status: the render status (/v1/videos/status) describes
		// the running job and has never carried the flag. Reading the wrong
		// endpoint left the flag permanently null and the MSR subject-reference
		// slots hidden even when the server would accept them.
		const status = await VideoGenerationService.getModelsStatus();
		// The capability flag rides along on the model status read this resolver
		// already performs, so the reference slots appear exactly when the
		// server would accept them. Null only from an older server: "unknown"
		// hides the control rather than risking a guaranteed 400.
		this.videoReferencesSupported =
			typeof status.references_supported === 'boolean' ? status.references_supported : null;
			// The adapter is whatever the server says is merged, never what the
			// client last asked for: a failed reload leaves no adapter, and the
			// status is the only place that is visible.
			this.videoLora =
				status.model_loaded && status.lora
					? {
							path: status.lora,
							name:
								status.lora
									.split('/')
									.pop()
									?.replace(/\.gguf$/i, '') ?? status.lora,
							scale: status.lora_scale ?? 1
						}
					: null;
			if (this.videoLora) {
				const merged = this.videoLora;
				const entry = this.loraModels.find((m) => m.path === merged.path);
				this.videoLoraPick = {
					id: entry?.id ?? merged.path.split('/').pop() ?? merged.path,
					scale: merged.scale
				};
			}
			// The model status document identifies the resident model by its full
			// path in 'model' and readiness by 'state'; there is no model_loaded
			// boolean on this endpoint.
			if (status.state !== 'ready' || !status.model) return fromDiffusionList;

			return (
				this.allModels.find(
					(m) => m.id === status.model || m.path === status.model
				) ?? fromDiffusionList
			);
		} catch {
			// A server that cannot answer leaves the previous answer standing
			// rather than blanking a working selection on one failed poll.
			return fromDiffusionList;
		}
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Model load/unload
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Load a diffusion model by ID
	 * Server returns 202 immediately and loads asynchronously.
	 * This method polls until loading completes or fails.
	 * @param modelId - The model ID or path to load
	 */
	async loadModel(modelId: string): Promise<void> {
		if (this.modelLoading) return;
		this.modelChangeVersion++;

		this.modelLoading = true;
		this.error = null;

		try {
			// ROUTE VIDEO MODELS TO THE VIDEO LOADER.
			//
			// P0-3. Everything went through /v1/diffusion/models/load, which fills
			// server_diffusion_ctx -- the IMAGE pipeline -- and never touches the
			// video context. The result was two contradictory answers about the
			// same file at the same instant: the diffusion status said loaded, and
			// /v1/videos/status said model_loaded:false with an empty frames.valid.
			// The frame stepper reads the second and so was permanently disabled at
			// 1 frame, for every video model, on every host. That was unfixable in
			// the stepper: the constraint it needs only exists once the VIDEO
			// context holds the model.
			const category = this.allModels.find((m) => m.id === modelId)?.category;

			if (category === 'video') {
				// Wait for video-specific readiness, including the asynchronous
				// loader. The diffusion status describes the image context.
				// The picked adapter rides along (see videoLoraPick), and the
				// client outwaits a merge into a 15 GB DiT the way loadVideoModel
				// does.
				const pick = this.videoLoraPick;
				await VideoGenerationService.loadModel(modelId, {
					lora: pick?.id || undefined,
					loraScale: pick?.id ? pick.scale : undefined,
					timeoutMs: 15 * 60 * 1000
				});
			} else {
				await DiffusionModelsService.load(modelId);

				// Poll for loading completion (server loads async)
				await this.pollUntilLoaded();
			}

			// Discard any poll started while the old model was still resident.
			this.modelChangeVersion++;
			// Refresh the model list to get updated status
			await this.fetchModels();

			// Save selection to localStorage
			this.saveSelections();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to load model';
		} finally {
			this.modelLoading = false;
		}
	}

	/**
	 * (Re)load a VIDEO model with an optional adapter merged in.
	 *
	 * Distinct from loadModel because the adapter is part of the request, not a
	 * follow-up call: the server merges at load time and answers 200 as a no-op
	 * only when model, adapter and scale all already match. Passing no adapter
	 * to a model that has one merged is a real reload back to the base weights.
	 */
	setVideoLoraPick(id: string, scale: number): void {
		this.videoLoraPick = id ? { id, scale: Number.isFinite(scale) ? scale : 1 } : null;
		this.saveSelections();
	}

	async loadVideoModel(
		modelId: string,
		options: { lora?: string | null; loraScale?: number } = {}
	): Promise<void> {
		if (this.modelLoading) return;
		// Apply IS the pick: whatever this call merges is what the user wants
		// on the next load too.
		this.videoLoraPick = options.lora ? { id: options.lora, scale: options.loraScale ?? 1 } : null;
		this.modelChangeVersion++;
		this.modelLoading = true;
		this.error = null;
		try {
			await VideoGenerationService.loadModel(modelId, {
				lora: options.lora ?? undefined,
				loraScale: options.lora ? options.loraScale : undefined,
				// A reload that merges an adapter into a 15 GB DiT on a busy GPU
				// took over 180 s in the browser test; the service default gave
				// up while the server was still merging and the panel then said
				// "None merged" about a model that finished merging a minute
				// later. The server bounds the load; the client only has to
				// outwait it.
				timeoutMs: 15 * 60 * 1000
			});
			this.modelChangeVersion++;
			this.saveSelections();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to load video model';
		} finally {
			// REFRESH ON EVERY EXIT, not only success. The adapter shown in the
			// picker is read back from the server, and after a client-side
			// timeout the server's answer is the only one that is true.
			this.modelChangeVersion++;
			try {
				await this.fetchModels();
			} catch {
				// the error, if any, is already recorded above
			}
			this.modelLoading = false;
		}
	}

	/**
	 * Poll the status endpoint until loading completes or fails
	 */
	private async pollUntilLoaded(maxWaitMs: number = 120000): Promise<void> {
		const start = Date.now();
		const interval = 1000;

		while (Date.now() - start < maxWaitMs) {
			await new Promise((r) => setTimeout(r, interval));

			let status;
			try {
				status = await DiffusionModelsService.status();

				// Also refresh model list so UI shows "loading" state
				await this.fetchModels();
			} catch {
				// Network errors during polling — keep trying
				continue;
			}

			if (status.load_error) {
				throw new Error(status.load_error);
			}

			if (!status.is_loading) {
				// A PARTIAL LOAD MUST SURFACE AS AN ERROR, not as a silent
				// return. The server keeps a partially loaded model resident so
				// a still-downloading component can complete it, which is
				// right -- but returning normally here told the caller the
				// load had SUCCEEDED, and the resulting "selected but not
				// loaded" state is what drove clients to post /models/load
				// again on every refresh, indefinitely.
				if (status.partially_loaded) {
					throw new Error(
						status.load_error ??
							'Model loaded but a required component did not. Check the server log.'
					);
				}
				// Loading finished (either success or model was already loaded)
				return;
			}
		}

		throw new Error('Model loading timed out');
	}

	/**
	 * Unload the current diffusion model
	 */
	async unloadModel(): Promise<void> {
		if (this.modelLoading) return;
		this.modelChangeVersion++;

		this.modelLoading = true;
		this.error = null;

		try {
			await DiffusionModelsService.unload();
			this.modelChangeVersion++;

			// Refresh model list to get updated status
			await this.fetchModels();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to unload model';
		} finally {
			this.modelLoading = false;
		}
	}

	/**
	 * Re-scan model directories for new models
	 */
	async rescanModels(): Promise<void> {
		this.loading = true;
		this.error = null;

		try {
			await DiffusionModelsService.scan();
			await this.fetchModels();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to rescan models';
		} finally {
			this.loading = false;
		}
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// LoRA management
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Add a LoRA adapter to the stack
	 * @param path - Path to the LoRA file
	 * @param scale - LoRA scale factor (default 1.0)
	 */
	async addLora(path: string, scale: number = 1.0): Promise<void> {
		this.error = null;

		try {
			await DiffusionModelsService.loadLora(path, scale);

			const name =
				path
					.split('/')
					.pop()
					?.replace(/\.(gguf|safetensors)$/i, '') ?? path;
			this.loras = [...this.loras, { path, name, scale }];
			this.saveSelections();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to load LoRA';
		}
	}

	/**
	 * Remove a LoRA adapter from the stack by index
	 */
	async removeLora(index: number): Promise<void> {
		if (index < 0 || index >= this.loras.length) return;

		this.error = null;

		try {
			await DiffusionModelsService.unloadLora();
			this.loras = this.loras.filter((_, i) => i !== index);
			this.saveSelections();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to unload LoRA';
		}
	}

	/**
	 * Update the scale of a LoRA adapter by index
	 */
	updateLoraScale(index: number, scale: number): void {
		if (index < 0 || index >= this.loras.length) return;

		this.loras = this.loras.map((lora, i) => (i === index ? { ...lora, scale } : lora));
		this.saveSelections();
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// ControlNet management
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Set the active ControlNet model
	 * @param path - Path to the ControlNet model file
	 * @param strength - Conditioning strength (default 1.0)
	 */
	async setControlnet(path: string, strength: number = 1.0): Promise<void> {
		this.error = null;

		try {
			await DiffusionModelsService.loadControlnet(path, strength);

			const name =
				path
					.split('/')
					.pop()
					?.replace(/\.(gguf|safetensors)$/i, '') ?? path;
			this.controlnet = { path, name, strength };
			this.saveSelections();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to load ControlNet';
		}
	}

	/**
	 * Clear the active ControlNet model
	 */
	async clearControlnet(): Promise<void> {
		this.error = null;

		try {
			await DiffusionModelsService.unloadControlnet();
			this.controlnet = null;
			this.saveSelections();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to unload ControlNet';
		}
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// IP-Adapter management
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Set the active IP-Adapter
	 * @param path - Path to the IP-Adapter model file
	 * @param scale - IP-Adapter scale factor (default 1.0)
	 */
	async setIpAdapter(path: string, scale: number = 1.0): Promise<void> {
		this.error = null;

		try {
			await DiffusionModelsService.loadIpAdapter(path, scale);

			const name =
				path
					.split('/')
					.pop()
					?.replace(/\.(gguf|safetensors)$/i, '') ?? path;
			this.ipAdapter = { path, name, strength: scale };
			this.saveSelections();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to load IP-Adapter';
		}
	}

	/**
	 * Clear the active IP-Adapter
	 */
	async clearIpAdapter(): Promise<void> {
		this.error = null;

		try {
			await DiffusionModelsService.unloadIpAdapter();
			this.ipAdapter = null;
			this.saveSelections();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to unload IP-Adapter';
		}
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Persistence (localStorage)
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Save current selections to localStorage
	 */
	saveSelections(): void {
		try {
			const selections: SavedSelections = {
				lastImageModelId: this.loadedImageModel?.id,
				lastVideoModelId: this.loadedVideoModel?.id,
				loras: this.loras,
				videoLora: this.videoLora,
				videoLoraPick: this.videoLoraPick,
				controlnet: this.controlnet,
				ipAdapter: this.ipAdapter
			};
			localStorage.setItem(STORAGE_KEY, JSON.stringify(selections));
		} catch {
			// localStorage may not be available (SSR, private browsing)
		}
	}

	/**
	 * Restore selections from localStorage
	 * Only restores references; does not trigger model loading
	 */
	restoreSelections(): void {
		try {
			const raw = localStorage.getItem(STORAGE_KEY);
			if (!raw) return;

			const selections: SavedSelections = JSON.parse(raw);

			// Restore LoRA stack
			if (selections.loras && Array.isArray(selections.loras)) {
				this.loras = selections.loras;
			}

			if (selections.videoLoraPick && typeof selections.videoLoraPick.id === 'string') {
				this.videoLoraPick = {
					id: selections.videoLoraPick.id,
					scale: Number.isFinite(selections.videoLoraPick.scale)
						? selections.videoLoraPick.scale
						: 1
				};
			}

			// Restore ControlNet
			if (selections.controlnet) {
				this.controlnet = selections.controlnet;
			}

			// Restore IP-Adapter
			if (selections.ipAdapter) {
				this.ipAdapter = selections.ipAdapter;
			}

			// Note: We don't auto-load models from localStorage.
			// The loaded model state comes from the server via fetchModels().
		} catch {
			// Ignore parse errors
		}
	}
}

export const diffusionModelsStore = new DiffusionModelsStore();

// Convenience rune accessors (matching the pattern from image-generation.svelte.ts)
export const diffusionModels = () => diffusionModelsStore.allModels;
export const diffusionImageModels = () => diffusionModelsStore.imageModels;
export const diffusionVideoModels = () => diffusionModelsStore.videoModels;
export const diffusionLoraModels = () => diffusionModelsStore.loraModels;
export const diffusionControlnetModels = () => diffusionModelsStore.controlnetModels;
export const diffusionIpAdapterModels = () => diffusionModelsStore.ipAdapterModels;
export const diffusionVaeModels = () => diffusionModelsStore.vaeModels;
export const diffusionUnknownModels = () => diffusionModelsStore.unknownModels;
export const isDiffusionLoading = () => diffusionModelsStore.loading;
export const isDiffusionModelLoading = () => diffusionModelsStore.modelLoading;
export const diffusionError = () => diffusionModelsStore.error;
export const loadedDiffusionImageModel = () => diffusionModelsStore.loadedImageModel;
export const loadedDiffusionImageCapabilities = () => diffusionModelsStore.loadedImageCapabilities;
export const loadedDiffusionVideoModel = () => diffusionModelsStore.loadedVideoModel;
export const activeLoras = () => diffusionModelsStore.loras;
export const activeControlnet = () => diffusionModelsStore.controlnet;
export const activeIpAdapter = () => diffusionModelsStore.ipAdapter;
