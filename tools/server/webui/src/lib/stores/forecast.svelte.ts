import { forecastWorkspace } from './forecast-workspace.svelte';
import type { SavedForecast } from '$lib/services/forecast-workspace';
import { ForecastService, ForecastModelsService, ForecastHttpError } from '$lib/services/forecast';
import type { ForecastRequest, ForecastResponse, ChronosModelStatus } from '$lib/types/forecast';
import { localId } from '$lib/utils/local-id';

/** Categorized error kind for distinct UI treatment */
export type ForecastErrorKind = 'bad-input' | 'no-model' | 'busy' | 'server-error' | 'generic';

const CHRONOS_STORAGE_KEY = 'llama-chronos-last-path';

function savedForecastId(): string {
	// See $lib/utils/local-id: plain-HTTP LAN origins have no crypto.randomUUID.
	return localId('forecast');
}

// ─── Forecast Store ───────────────────────────────────────────────────────────

/**
 * ForecastStore - Svelte 5 runes store for Chronos-2 forecast state
 *
 * Single-flight pattern: concurrent forecast() calls are ignored.
 * AbortController: cancel() aborts in-flight fetch and clears phase.
 */
class ForecastStore {
	forecasts = $state<ForecastResponse | null>(null);
	isForecasting = $state(false);
	error = $state<string | null>(null);
	/** Categorized error kind for distinct UI treatment */
	errorKind = $state<ForecastErrorKind | null>(null);
	phase = $state<string | null>(null);
	lastRequest = $state<ForecastRequest | null>(null);

	/** Base-model comparison result (set when compareWithBase option is used) */
	baseForecasts = $state<ForecastResponse | null>(null);
	/** Wall-clock latency of the primary forecast call in milliseconds */
	latencyMs = $state<number | null>(null);
	/** Wall-clock latency of the base comparison call in milliseconds */
	baseLatencyMs = $state<number | null>(null);
	/** Error message from the base comparison call (null = no error / no comparison yet) */
	compareError = $state<string | null>(null);

	private abortController: AbortController | null = null;

	/**
	 * Run a forecast, optionally also running the base model for comparison.
	 *
	 * When `opts.compareWithBase` is true **and** `req.collection` is set, this
	 * method makes two sequential requests:
	 *   1. Primary request (with collection → fine-tuned model)
	 *   2. Base request (same req minus `collection` → base model)
	 *
	 * If the secondary base request fails, the primary result is preserved and
	 * `compareError` is set.  The error is never re-thrown.
	 */
	async forecast(req: ForecastRequest, opts?: { compareWithBase?: boolean }): Promise<void> {
		if (this.isForecasting) return;

		const runDraft = JSON.parse(JSON.stringify(forecastWorkspace.draft));
		const runModelPath = forecastModelsStore.loadedModel;
		let completed = false;
		this.forecasts = null;
		this.latencyMs = null;
		this.isForecasting = true;
		this.error = null;
		this.errorKind = null;
		this.phase = 'forecasting';
		this.lastRequest = req;
		this.abortController = new AbortController();

		try {
			// Clear any stale comparison state so every run starts clean.
			// Comparison fields repopulate only when compareWithBase + collection are set.
			this.clearComparison();

			const t0 = performance.now();
			const result = await ForecastService.forecast(req, this.abortController.signal);
			this.latencyMs = Math.round(performance.now() - t0);
			this.forecasts = result;
			completed = true;
			this.phase = 'done';

			// ── Compare-with-base (sequential, single-flight already ensures exclusivity) ─
			if (opts?.compareWithBase && req.collection) {
				// Build the base request: same parameters but without the collection field
				// eslint-disable-next-line @typescript-eslint/no-unused-vars
				const { collection: _col, ...baseReq } = req;
				try {
					const t1 = performance.now();
					const baseResult = await ForecastService.forecast(baseReq, this.abortController!.signal);
					this.baseLatencyMs = Math.round(performance.now() - t1);
					this.baseForecasts = baseResult;
					this.compareError = null;
				} catch (baseErr) {
					if (baseErr instanceof Error && baseErr.name === 'AbortError') {
						// User cancelled — treat as silent; do not set compareError
						return;
					}
					// Failure must not clobber the primary result
					this.compareError = baseErr instanceof Error ? baseErr.message : 'Base forecast failed';
					// baseForecasts stays null
				}
			}
		} catch (err) {
			if (err instanceof Error && err.name === 'AbortError') {
				this.phase = null;
				return;
			}
			if (err instanceof ForecastHttpError) {
				// Distinguish 400 / 503 / 500 with friendly messages
				if (err.status === 400) {
					this.errorKind = 'bad-input';
					this.error = `Bad request: ${err.message}`;
				} else if (err.status === 503) {
					// 503 means either no model loaded OR a forecast is already running
					this.errorKind = 'no-model';
					this.error = err.message.toLowerCase().includes('forecast')
						? 'A forecast is already in progress — please wait or cancel it'
						: 'No Chronos model is loaded — use the Controls panel to load a .gguf model';
				} else if (err.status === 500) {
					this.errorKind = 'server-error';
					this.error = `Engine error: ${err.message}`;
				} else {
					this.errorKind = 'generic';
					this.error = err.message;
				}
			} else if (err instanceof Error) {
				this.errorKind = 'generic';
				this.error = err.message;
			}
			this.phase = null;
		} finally {
			try {
				if (completed && this.forecasts) {
					forecastWorkspace.saveRun({
						id: savedForecastId(),
						createdAt: new Date().toISOString(),
						request: JSON.parse(JSON.stringify(req)),
						response: this.forecasts,
						baseResponse: this.baseForecasts,
						latencyMs: this.latencyMs,
						baseLatencyMs: this.baseLatencyMs,
						compareError: this.compareError,
						modelPath: runModelPath,
						draft: runDraft
					});
				}
			} catch {
				forecastWorkspace.storageWarning =
					'Forecast completed, but its history could not be saved. The result remains available in this view.';
			} finally {
				// Optional history bookkeeping must never strand the single-flight lock.
				this.isForecasting = false;
				this.abortController = null;
			}
		}
	}

	cancel(): void {
		this.abortController?.abort();
		this.phase = null;
	}

	newDraft(): void {
		if (this.isForecasting) return;
		this.clear();
		forecastWorkspace.selectedRunId = null;
		forecastWorkspace.replaceDraft();
	}

	openRun(run: SavedForecast): void {
		if (this.isForecasting) return;
		this.clear();
		this.forecasts = run.response;
		this.lastRequest = run.request;
		this.baseForecasts = run.baseResponse;
		this.latencyMs = run.latencyMs;
		this.baseLatencyMs = run.baseLatencyMs;
		this.compareError = run.compareError;
		this.phase = 'done';
		forecastWorkspace.selectedRunId = run.id;
		forecastWorkspace.replaceDraft(run.draft);
	}

	clear(): void {
		this.forecasts = null;
		this.error = null;
		this.errorKind = null;
		this.latencyMs = null;
		this.clearComparison();
		this.phase = null;
		this.lastRequest = null;
	}

	/**
	 * Clear the base-comparison result fields.
	 * Called by the controls when the model selection changes so stale comparison
	 * data is removed before the next forecast run.
	 */
	clearComparison(): void {
		this.baseForecasts = null;
		this.baseLatencyMs = null;
		this.compareError = null;
	}
}

// ─── Chronos Models Store ─────────────────────────────────────────────────────

/**
 * ForecastModelsStore - Svelte 5 runes store for Chronos model management state
 *
 * Stores the last-used model path in localStorage for convenience.
 * Single-flight: concurrent load()/unload() calls are ignored.
 */
class ForecastModelsStore {
	loadedModel = $state<string | null>(null);
	modelLoaded = $state(false);
	status = $state<ChronosModelStatus | null>(null);
	loading = $state(false);
	error = $state<string | null>(null);
	lastPath = $state<string>('');

	constructor() {
		try {
			this.lastPath = localStorage.getItem(CHRONOS_STORAGE_KEY) ?? '';
		} catch {
			// localStorage not available (SSR / private browsing)
		}
	}

	/** Fetch the current model status from the server. Silently handles 503 (no model). */
	async fetchStatus(): Promise<void> {
		try {
			const s = await ForecastModelsService.getStatus();
			this.status = s;
			this.modelLoaded = s.model_loaded;
			this.loadedModel = s.model_path ?? null;
		} catch {
			// 503 = no model loaded; treat as not-loaded rather than error
			this.modelLoaded = false;
			this.loadedModel = null;
		}
	}

	/** Load a Chronos GGUF model by filesystem path. */
	async load(path: string): Promise<void> {
		if (this.loading) return;

		this.loading = true;
		this.error = null;

		try {
			await ForecastModelsService.load(path);
			this.lastPath = path;
			try {
				localStorage.setItem(CHRONOS_STORAGE_KEY, path);
			} catch {
				// ignore storage errors
			}
			await this.fetchStatus();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to load Chronos model';
		} finally {
			this.loading = false;
		}
	}

	/** Unload the currently loaded Chronos model. */
	async unload(): Promise<void> {
		if (this.loading) return;

		this.loading = true;
		this.error = null;

		try {
			await ForecastModelsService.unload();
			this.modelLoaded = false;
			this.loadedModel = null;
			this.status = null;
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to unload Chronos model';
		} finally {
			this.loading = false;
		}
	}
}

// ─── Singletons ───────────────────────────────────────────────────────────────

export const forecastStore = new ForecastStore();
export const forecastModelsStore = new ForecastModelsStore();

// Getter fns (mirror image-generation.svelte.ts pattern)
export const forecasts = () => forecastStore.forecasts;
export const isForecasting = () => forecastStore.isForecasting;
export const forecastError = () => forecastStore.error;
export const forecastErrorKind = () => forecastStore.errorKind;
export const forecastPhase = () => forecastStore.phase;
export const forecastLastRequest = () => forecastStore.lastRequest;

// ── Comparison / latency accessors ────────────────────────────────────────────
export const baseForecasts = () => forecastStore.baseForecasts;
export const forecastLatencyMs = () => forecastStore.latencyMs;
export const forecastBaseLatencyMs = () => forecastStore.baseLatencyMs;
export const forecastCompareError = () => forecastStore.compareError;

// ── Chronos model accessors ───────────────────────────────────────────────────
export const chronosModelLoaded = () => forecastModelsStore.modelLoaded;
export const chronosLoadedModel = () => forecastModelsStore.loadedModel;
export const chronosStatus = () => forecastModelsStore.status;
export const isChronosLoading = () => forecastModelsStore.loading;
export const chronosError = () => forecastModelsStore.error;
export const chronosLastPath = () => forecastModelsStore.lastPath;
