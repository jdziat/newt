<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import { forecastWorkspace } from '$lib/stores/forecast-workspace.svelte';
	const initialDraft = untrack(() => forecastWorkspace.draft);
	import { toast } from 'svelte-sonner';
	import { Play, Square, CheckCircle, AlertCircle, Loader2, Plus } from '@lucide/svelte';
	import SeriesEditor from './SeriesEditor.svelte';
	import CovariateRow from './CovariateRow.svelte';
	import {
		forecastStore,
		forecastModelsStore,
		chronosModelLoaded,
		isForecasting,
		forecastError,
		chronosLoadedModel,
		isChronosLoading
	} from '$lib/stores/forecast.svelte';

	import { MAX_HORIZON, MAX_CONTEXT, MAX_SERIES } from '$lib/constants/forecast';
	import { validateForecastInput } from '$lib/utils/forecast-validate';
	import type { ForecastRequest, ForecastSeries } from '$lib/types/forecast';
	import { CollectionsService } from '$lib/services/collections';
	import { consumePendingForecast } from '$lib/stores/collections.svelte';
	import type { Collection } from '$lib/types/collections';

	interface Props {
		onRunComplete?: () => void;
	}
	let { onRunComplete }: Props = $props();

	// ── Reactive store bindings ──────────────────────────────────────────────────
	let modelLoaded = $derived(chronosModelLoaded());
	let forecasting = $derived(isForecasting());
	let loadedModelPath = $derived(chronosLoadedModel());
	let modelLoading = $derived(isChronosLoading());
	let storeError = $derived(forecastError());

	// ── Model load controls ──────────────────────────────────────────────────────
	let modelPath = $state(forecastModelsStore.lastPath);
	let modelError = $state<string | null>(null);
	let showLoadInput = $state(false);

	async function loadModel() {
		modelError = null;
		if (!modelPath.trim()) {
			modelError = 'Enter a path to a .gguf file';
			return;
		}
		try {
			await forecastModelsStore.load(modelPath.trim());
			showLoadInput = false;
		} catch (e) {
			modelError = e instanceof Error ? e.message : 'Failed to load model';
		}
	}

	async function unloadModel() {
		modelError = null;
		try {
			await forecastModelsStore.unload();
		} catch (e) {
			modelError = e instanceof Error ? e.message : 'Failed to unload model';
		}
	}

	// ── Target series state ───────────────────────────────────────────────────────
	let seriesValues = $state<(number | null)[]>(initialDraft.seriesValues);
	let seriesId = $state(initialDraft.seriesId);

	function onSeriesChange(values: (number | null)[], id: string) {
		seriesValues = values;
		seriesId = id;
	}

	// ── Covariate state ───────────────────────────────────────────────────────────
	/** Each entry is a ForecastSeries for a covariate (role != 'target') */
	let covariates = $state<ForecastSeries[]>(initialDraft.covariates);
	/** Stable key per covariate row (for Svelte #each keyed iteration) */
	let covariatKeys = $state<number[]>(initialDraft.covariates.map((_, i) => i));
	let nextCovKey = $state(initialDraft.covariates.length);

	function addCovariate() {
		if (covariates.length >= MAX_SERIES - 1) return; // leave room for the target
		const idx = covariates.length;
		covariates = [
			...covariates,
			{
				id: `cov-${idx + 1}`,
				role: 'past_covariate',
				dtype: 'numeric',
				values: []
			}
		];
		covariatKeys = [...covariatKeys, nextCovKey++];
	}

	function removeCovariate(idx: number) {
		covariates = covariates.filter((_, i) => i !== idx);
		covariatKeys = covariatKeys.filter((_, i) => i !== idx);
	}

	function updateCovariate(idx: number, series: ForecastSeries) {
		const updated = [...covariates];
		updated[idx] = series;
		covariates = updated;
	}

	// ── Collection selector ───────────────────────────────────────────────────────
	/** Available collections (loaded on mount, non-fatal if fails) */
	let collections = $state<Collection[]>([]);
	/** Selected collection ID; empty string means "base model" */
	let selectedCollectionId = $state(initialDraft.selectedCollectionId);

	/** Whether to also run the base model for comparison after the primary run */
	let compareWithBase = $state(initialDraft.compareWithBase);

	// Preserve saved comparisons on mount; invalidate only a user model change.
	let previousCollectionId = initialDraft.selectedCollectionId;
	$effect(() => {
		const selected = selectedCollectionId;
		if (selected !== previousCollectionId) {
			previousCollectionId = selected;
			untrack(() => forecastStore.clearComparison());
		}
	});

	async function loadCollections() {
		try {
			collections = await CollectionsService.listCollections();
		} catch {
			// Non-fatal — just show "Base model" only
			collections = [];
		}
	}

	// ── Forecast settings ────────────────────────────────────────────────────────
	let horizon = $state(initialDraft.horizon);
	let contextLength = $state(initialDraft.contextLength);
	let crossLearning = $state(initialDraft.crossLearning);
	// Quantile mode: 'native' (omit field) or '10-50-90' or '5-50-95'
	let quantileMode = $state(initialDraft.quantileMode);

	$effect(() => {
		const draft = {
			seriesValues,
			seriesId,
			covariates,
			selectedCollectionId,
			compareWithBase,
			horizon,
			contextLength,
			crossLearning,
			quantileMode
		};
		// Persistence does not subscribe this effect to the saved-run list.
		untrack(() => forecastWorkspace.updateDraft(draft));
	});

	const QUANTILE_PRESETS: Record<string, number[] | null> = {
		native: null, // omit → server native 21
		'10-50-90': [0.1, 0.5, 0.9],
		'5-50-95': [0.05, 0.5, 0.95],
		'median-only': [0.5]
	};

	// ── Validation (client-side caps + friendly messages) ─────────────────────────
	let clientValidation = $derived.by(() => {
		const preset = QUANTILE_PRESETS[quantileMode];
		const req: ForecastRequest = {
			horizon,
			context_length: contextLength || undefined,
			quantile_levels: preset ?? undefined,
			series: [{ id: seriesId || 'series-1', role: 'target', values: seriesValues }, ...covariates]
		};
		return validateForecastInput(req);
	});

	let validationError = $derived(clientValidation.ok ? null : clientValidation.errors[0]);

	let _canRun = $derived(modelLoaded && !forecasting && clientValidation.ok);

	// ── Summary line ─────────────────────────────────────────────────────────────
	let summary = $derived.by(() => {
		const parts: string[] = [];
		if (seriesValues.length > 0) parts.push(`${seriesValues.length} pts`);
		parts.push(`horizon ${horizon}`);
		const preset = QUANTILE_PRESETS[quantileMode];
		parts.push(
			preset ? `${preset.length} quantile${preset.length !== 1 ? 's' : ''}` : '21 quantiles'
		);
		if (covariates.length > 0)
			parts.push(`${covariates.length} covariate${covariates.length !== 1 ? 's' : ''}`);
		return parts.join(' · ');
	});

	// ── Run / Cancel ─────────────────────────────────────────────────────────────
	async function runForecast() {
		if (!_canRun) return;

		const preset = QUANTILE_PRESETS[quantileMode];
		const req: ForecastRequest = {
			horizon,
			context_length: contextLength || undefined,
			cross_learning: crossLearning || undefined,
			quantile_levels: preset ?? undefined,
			// Include collection if one is selected (omit for base model)
			collection: selectedCollectionId || undefined,
			// Send null for missing values — server handles NaN/missing internally.
			// Do NOT replace null with 0 (would corrupt the data).
			series: [
				{
					id: seriesId || 'series-1',
					role: 'target',
					values: seriesValues
				},
				...covariates
			]
		};

		await forecastStore.forecast(req, {
			compareWithBase: compareWithBase && !!selectedCollectionId
		});
		// Warn when the user had selected a collection but the server silently fell
		// back to the base model (e.g. the collection's fine-tuned model isn't ready).
		if (selectedCollectionId !== '' && forecastStore.forecasts?.served_model === 'base') {
			const col = collections.find((c) => c.id === selectedCollectionId);
			const label = col?.name ?? selectedCollectionId;
			toast.warning(
				`Forecast used the base model — collection '${label}' has no ready trained model`
			);
		}
		onRunComplete?.();
	}

	function cancelForecast() {
		forecastStore.cancel();
	}

	// ── Public API: run / canRun / applySample ──────────────────────────────────

	/** Trigger a forecast run (no-op when canRun is false). */
	export function run() {
		runForecast();
	}

	/** Returns true when a run can be started right now. */
	export function canRun(): boolean {
		return _canRun;
	}

	/**
	 * Populate controls from a sample entry and optionally auto-run the forecast.
	 * Exported so SamplePicker can call it.
	 */
	export function applySample(sample: {
		targetValues: (number | null)[];
		targetId: string;
		horizon: number;
		covariates?: ForecastSeries[];
		crossLearning?: boolean;
		contextLength?: number;
		quantiles?: number[] | null;
	}) {
		seriesValues = sample.targetValues;
		seriesId = sample.targetId;
		horizon = sample.horizon;
		covariates = sample.covariates ?? [];
		covariatKeys = covariates.map((_, i) => nextCovKey++);
		crossLearning = sample.crossLearning ?? false;
		contextLength = sample.contextLength ?? 2048;
		// Honor quantileLevels from the sample — find matching preset or fall back to native
		if (!sample.quantiles) {
			quantileMode = 'native';
		} else {
			const matchedPreset = (Object.entries(QUANTILE_PRESETS) as [string, number[] | null][]).find(
				([, v]) => {
					if (!v) return false;
					return (
						v.length === sample.quantiles!.length &&
						v.every((q, i) => Math.abs(q - sample.quantiles![i]) < 1e-9)
					);
				}
			);
			quantileMode = (matchedPreset?.[0] ?? 'native') as typeof quantileMode;
		}
	}

	onMount(async () => {
		forecastModelsStore.fetchStatus();
		// Consume the pending-forecast signal BEFORE the async collections fetch so
		// it is cleared regardless of whether the fetch succeeds. If the fetch fails,
		// the signal is still consumed (prevents a stale re-trigger on next mount).
		const pendingId = consumePendingForecast();
		await loadCollections();
		if (pendingId) {
			const found = collections.find((c) => c.id === pendingId);
			if (found) {
				selectedCollectionId = pendingId;
			} else {
				// The trained collection is not in the list — warn the user so they
				// know the preselect didn't apply (non-blocking).
				toast.warning('Could not preselect collection — it may have been deleted.');
			}
		}
	});
</script>

<div class="flex flex-col gap-4">
	<!-- 1. Model status chip -->
	<div class="flex flex-col gap-2">
		<div class="flex items-center gap-2">
			{#if modelLoading}
				<Loader2 class="h-3.5 w-3.5 animate-spin text-muted-foreground" />
				<span class="text-xs text-muted-foreground">Loading model…</span>
			{:else if modelLoaded}
				<CheckCircle class="h-3.5 w-3.5 text-green-500" />
				<span
					class="truncate text-xs text-green-700 dark:text-green-400"
					title={loadedModelPath ?? ''}
				>
					{loadedModelPath ? loadedModelPath.split('/').pop() : 'Model ready'}
				</span>
				<button
					type="button"
					class="ml-auto shrink-0 text-[10px] text-muted-foreground hover:text-destructive"
					onclick={unloadModel}>Unload</button
				>
			{:else}
				<AlertCircle class="h-3.5 w-3.5 text-amber-500" />
				<span class="text-xs text-amber-700 dark:text-amber-400">No model loaded</span>
				<button
					type="button"
					class="ml-auto shrink-0 text-[10px] text-muted-foreground hover:text-foreground"
					onclick={() => (showLoadInput = !showLoadInput)}>Load…</button
				>
			{/if}
		</div>

		{#if showLoadInput && !modelLoaded}
			<div class="flex gap-1">
				<input
					type="text"
					class="min-w-0 flex-1 rounded-md border bg-background px-2 py-1 text-xs placeholder:text-muted-foreground focus:ring-1 focus:ring-ring focus:outline-none"
					placeholder="/path/to/chronos2.gguf"
					bind:value={modelPath}
					onkeydown={(e) => e.key === 'Enter' && loadModel()}
				/>
				<button
					type="button"
					class="rounded-md bg-primary px-2 py-1 text-xs font-medium text-primary-foreground hover:bg-primary/90"
					onclick={loadModel}>Load</button
				>
			</div>
		{/if}

		{#if modelError || forecastModelsStore.error}
			<p class="text-xs text-destructive">{modelError ?? forecastModelsStore.error}</p>
		{/if}
	</div>

	<hr class="border-border/50" />

	<!-- 2. Series input -->
	<div class="flex flex-col gap-1.5">
		<div class="flex items-center justify-between">
			<label class="text-xs font-medium" for="series-id-input">Series ID</label>
		</div>
		<input
			id="series-id-input"
			type="text"
			class="w-full rounded-md border bg-background px-2 py-1 text-xs placeholder:text-muted-foreground focus:ring-1 focus:ring-ring focus:outline-none"
			placeholder="series-1"
			bind:value={seriesId}
		/>
		<SeriesEditor {seriesId} value={seriesValues} {onSeriesChange} />
	</div>

	<hr class="border-border/50" />

	<!-- 2b. Covariates -->
	<div class="flex flex-col gap-2">
		<div class="flex items-center justify-between">
			<p class="text-xs font-medium">Covariates</p>
			<button
				type="button"
				class="flex items-center gap-1 rounded border px-2 py-1 text-[10px] text-muted-foreground hover:border-primary hover:text-foreground disabled:opacity-40"
				disabled={covariates.length >= MAX_SERIES - 1}
				onclick={addCovariate}
				data-testid="add-covariate-btn"
				title="Add a covariate series (past or future)"
			>
				<Plus class="h-3 w-3" />
				Add covariate
			</button>
		</div>

		{#if covariates.length === 0}
			<p class="text-[10px] text-muted-foreground">
				Optional: add past or future covariate series to improve the forecast.
			</p>
		{:else}
			{#each covariates as _cov, i (covariatKeys[i])}
				<CovariateRow
					index={i}
					{horizon}
					value={covariates[i]}
					onRemove={() => removeCovariate(i)}
					onChange={(series) => updateCovariate(i, series)}
				/>
			{/each}
		{/if}
	</div>

	<hr class="border-border/50" />

	<!-- 3. Forecast settings -->
	<div class="flex flex-col gap-3">
		<p class="text-xs font-medium">Settings</p>

		<!-- Horizon slider -->
		<div class="flex flex-col gap-1">
			<div class="flex items-center justify-between">
				<label class="text-xs text-muted-foreground" for="horizon-range">Horizon</label>
				<span class="font-mono text-xs font-medium">{horizon}</span>
			</div>
			<input
				id="horizon-range"
				type="range"
				min="1"
				max={MAX_HORIZON}
				step="1"
				class="w-full accent-primary"
				bind:value={horizon}
			/>
			<div class="flex justify-between text-[10px] text-muted-foreground">
				<span>1</span>
				<span>{MAX_HORIZON}</span>
			</div>
		</div>

		<!-- Context length -->
		<div class="flex items-center gap-2">
			<label class="w-28 shrink-0 text-xs text-muted-foreground" for="context-length"
				>Context length</label
			>
			<input
				id="context-length"
				type="number"
				min="1"
				max={MAX_CONTEXT}
				class="w-24 rounded-md border bg-background px-2 py-1 font-mono text-xs focus:ring-1 focus:ring-ring focus:outline-none"
				bind:value={contextLength}
			/>
		</div>

		<!-- Quantile levels -->
		<div class="flex items-center gap-2">
			<label class="w-28 shrink-0 text-xs text-muted-foreground" for="quantile-select"
				>Quantiles</label
			>
			<select
				id="quantile-select"
				class="flex-1 rounded-md border bg-background px-2 py-1 text-xs focus:ring-1 focus:ring-ring focus:outline-none"
				bind:value={quantileMode}
			>
				<option value="native">Native 21 (server default)</option>
				<option value="10-50-90">p10 / p50 / p90</option>
				<option value="5-50-95">p5 / p50 / p95</option>
				<option value="median-only">Median only</option>
			</select>
		</div>

		<!-- Cross-learning toggle -->
		<div class="flex items-center gap-2">
			<label class="w-28 shrink-0 text-xs text-muted-foreground" for="cross-learning"
				>Cross-learning</label
			>
			<div class="relative inline-flex">
				<input
					id="cross-learning"
					type="checkbox"
					class="peer sr-only"
					bind:checked={crossLearning}
				/>
				<label
					for="cross-learning"
					class="flex h-5 w-9 cursor-pointer items-center rounded-full bg-muted transition-colors peer-checked:bg-primary peer-focus:ring-2 peer-focus:ring-ring peer-focus:ring-offset-1"
				>
					<span
						class="ml-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform peer-checked:translate-x-4 {crossLearning
							? 'translate-x-4'
							: 'translate-x-0'}"
					></span>
				</label>
			</div>
		</div>

		<!-- Model selector (base vs. collection fine-tuned) -->
		<div class="flex items-center gap-2">
			<label class="w-28 shrink-0 text-xs text-muted-foreground" for="model-select">Model</label>
			<select
				id="model-select"
				class="flex-1 rounded-md border bg-background px-2 py-1 text-xs focus:ring-1 focus:ring-ring focus:outline-none"
				bind:value={selectedCollectionId}
				data-testid="model-select"
			>
				<option value="">Base model</option>
				{#each collections as col (col.id)}
					<option value={col.id}>{col.name}</option>
				{/each}
			</select>
		</div>

		<!-- Compare with base toggle (only enabled when a collection is selected) -->
		<div class="flex items-center gap-2">
			<label
				class="w-28 shrink-0 text-xs {selectedCollectionId
					? 'text-muted-foreground'
					: 'text-muted-foreground/40'}"
				for="compare-with-base">Compare base</label
			>
			<div class="relative inline-flex">
				<input
					id="compare-with-base"
					type="checkbox"
					class="peer sr-only"
					bind:checked={compareWithBase}
					disabled={!selectedCollectionId}
					data-testid="compare-with-base"
				/>
				<label
					for="compare-with-base"
					class="flex h-5 w-9 items-center rounded-full transition-colors
						{selectedCollectionId
						? 'cursor-pointer bg-muted peer-checked:bg-primary peer-focus:ring-2 peer-focus:ring-ring peer-focus:ring-offset-1'
						: 'cursor-not-allowed bg-muted/40'}"
				>
					<span
						class="ml-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform {compareWithBase
							? 'translate-x-4'
							: 'translate-x-0'}"
					></span>
				</label>
			</div>
		</div>
	</div>

	<!-- 4. Run bar -->
	<div class="flex flex-col gap-2">
		{#if validationError && seriesValues.length > 0}
			<p class="text-xs text-destructive">{validationError}</p>
		{/if}
		{#if storeError}
			<div
				class="flex items-start gap-2 rounded-md border border-destructive/30 bg-destructive/10 p-2 text-xs text-destructive"
			>
				<AlertCircle class="mt-0.5 h-3.5 w-3.5 shrink-0" />
				<span>{storeError}</span>
			</div>
		{/if}

		<p class="text-center text-[10px] text-muted-foreground">{summary}</p>

		<div class="flex gap-2">
			<button
				type="button"
				class="flex flex-1 items-center justify-center gap-2 rounded-md px-3 py-2 text-sm font-medium transition-colors
					{_canRun
					? 'bg-primary text-primary-foreground hover:bg-primary/90'
					: 'cursor-not-allowed bg-muted text-muted-foreground'}"
				disabled={!_canRun}
				onclick={runForecast}
				title={!modelLoaded ? 'Load a Chronos-2 model first' : (validationError ?? '')}
			>
				{#if forecasting}
					<Loader2 class="h-4 w-4 animate-spin" />
					Forecasting…
				{:else}
					<Play class="h-4 w-4" />
					Run forecast
				{/if}
			</button>

			{#if forecasting}
				<button
					type="button"
					class="flex items-center gap-1 rounded-md border px-3 py-2 text-xs text-muted-foreground hover:text-destructive"
					onclick={cancelForecast}
				>
					<Square class="h-3.5 w-3.5" />
					Cancel
				</button>
			{/if}
		</div>
	</div>
</div>
