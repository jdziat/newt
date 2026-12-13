<script lang="ts">
	import { untrack } from 'svelte';
	import { forecastWorkspace } from '$lib/stores/forecast-workspace.svelte';
	import {
		TrendingUp,
		AlertCircle,
		Loader2,
		FlaskConical,
		ChevronLeft,
		ChevronRight,
		Play
	} from '@lucide/svelte';
	import {
		forecastStore,
		chronosModelLoaded,
		isForecasting,
		forecastError,
		forecastErrorKind,
		forecasts,
		forecastLastRequest,
		baseForecasts
	} from '$lib/stores/forecast.svelte';
	import ForecastFanChart from '$lib/components/app/forecast/ForecastFanChart.svelte';
	import ForecastResultsTable from '$lib/components/app/forecast/ForecastResultsTable.svelte';
	import ForecastControls from '$lib/components/app/forecast/ForecastControls.svelte';
	import ForecastChartGrid from '$lib/components/app/forecast/ForecastChartGrid.svelte';
	import ForecastKpiStrip from '$lib/components/app/forecast/ForecastKpiStrip.svelte';
	import SamplePicker from '$lib/components/app/forecast/SamplePicker.svelte';
	import type { ForecastSampleEntry } from '$lib/data/forecast-samples';

	let modelLoaded = $derived(chronosModelLoaded());
	let forecasting = $derived(isForecasting());
	let error = $derived(forecastError());
	let errorKind = $derived(forecastErrorKind());
	let results = $derived(forecasts());
	let lastRequest = $derived(forecastLastRequest());

	// Multi-target selector for chart + table
	let selectedTargetIdx = $state(0);
	// Expanded series ID when in grid mode and user clicked a cell
	let expandedSeries = $state<string | null>(null);

	// ── Sidebar collapse ─────────────────────────────────────────────────────────
	const LS_KEY = 'forecast.sidebar';

	function readCollapsed(): boolean {
		if (typeof localStorage === 'undefined') return false;
		try {
			return localStorage.getItem(LS_KEY) === 'collapsed';
		} catch {
			return false;
		}
	}

	let sidebarCollapsed = $state(readCollapsed());

	function toggleSidebar() {
		sidebarCollapsed = !sidebarCollapsed;
		// Close the sample picker when collapsing so it does not persist in a hidden state
		if (sidebarCollapsed) showSamplePicker = false;
		try {
			if (typeof localStorage !== 'undefined') {
				if (sidebarCollapsed) {
					localStorage.setItem(LS_KEY, 'collapsed');
				} else {
					localStorage.removeItem(LS_KEY);
				}
			}
		} catch {
			/* Collapsing remains available without browser storage. */
		}
	}

	// ── Keyboard shortcut: Cmd/Ctrl+Enter → run forecast ────────────────────────
	function onWindowKeydown(e: KeyboardEvent) {
		if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
			if (isForecasting()) return;
			if (controlsRef && controlsRef.canRun()) {
				e.preventDefault();
				controlsRef.run();
			}
		}
	}

	// ── SamplePicker toggle ───────────────────────────────────────────────────────
	let showSamplePicker = $state(false);
	let controlsRef = $state<ReturnType<typeof ForecastControls> | null>(null);

	// When SamplePicker is open, ForecastControls is not rendered (conditional {#if}).
	// We hold the pending apply params here and apply them as soon as controlsRef
	// becomes non-null (i.e. when the picker closes and controls are remounted).
	interface ApplySampleParams {
		targetValues: (number | null)[];
		targetId: string;
		horizon: number;
		covariates?: import('$lib/types/forecast').ForecastSeries[];
		crossLearning?: boolean;
		contextLength?: number;
		quantiles?: number[] | null;
	}
	let pendingApply = $state<ApplySampleParams | null>(null);

	$effect(() => {
		const ref = controlsRef;
		const pending = pendingApply;
		if (ref && pending) {
			pendingApply = null;
			untrack(() => ref.applySample(pending as ApplySampleParams));
		}
	});

	function onSampleApply(sample: ForecastSampleEntry) {
		// Build apply params — will be applied to ForecastControls once it's mounted
		// (after the picker closes and showSamplePicker flips to false).
		const params: ApplySampleParams = {
			targetValues: (sample.series.find((s) => s.role === 'target')?.values ?? []) as (
				| number
				| null
			)[],
			targetId: sample.series.find((s) => s.role === 'target')?.id ?? 'series-1',
			horizon: sample.horizon,
			covariates: sample.series.filter((s) => s.role !== 'target'),
			crossLearning: sample.crossLearning,
			contextLength: sample.contextLength,
			quantiles: sample.quantileLevels
		};
		if (controlsRef) {
			// Controls are already mounted (shouldn't normally happen, but handle it)
			controlsRef.applySample(params);
		} else {
			pendingApply = params;
		}
	}

	// When new results arrive, reset to first target and clear expanded series
	$effect(() => {
		if (results) {
			selectedTargetIdx = 0;
			expandedSeries = null;
		}
	});

	// The currently selected target
	let selectedTarget = $derived(results?.forecasts[selectedTargetIdx] ?? null);

	// Base-model comparison results (for the fan chart overlay)
	let baseResult = $derived(baseForecasts());

	// Grid mode: >2 target series
	let isGridMode = $derived(results != null && results.forecasts.length > 2);

	// Expanded target in grid mode
	let expandedTarget = $derived(
		expandedSeries != null
			? (results?.forecasts.find((f) => f.id === expandedSeries) ?? null)
			: null
	);

	// History values for each series (keyed by series id)
	let historyBySeries = $derived.by((): Record<string, (number | null)[]> => {
		if (!lastRequest || !results) return {};
		const map: Record<string, (number | null)[]> = {};
		for (const forecast of results.forecasts) {
			const series = lastRequest.series.find((s) => s.role === 'target' && s.id === forecast.id);
			map[forecast.id] = (series?.values ?? []) as (number | null)[];
		}
		return map;
	});

	// History values for the expanded target (in grid expanded view)
	let expandedHistoryValues = $derived.by(() => {
		if (!expandedSeries || !lastRequest) return [];
		const series = lastRequest.series.find((s) => s.role === 'target' && s.id === expandedSeries);
		return (series?.values ?? []) as (number | null)[];
	});

	// History values from the last request (for the selected target in request order)
	let historyValues = $derived.by(() => {
		if (!lastRequest) return [];
		// Find the target series that matches selectedTarget id
		const targetSeries = selectedTarget
			? lastRequest.series.find((s) => s.role === 'target' && s.id === selectedTarget.id)
			: null;
		return (targetSeries?.values ?? []) as (number | null)[];
	});
</script>

<svelte:window onkeydown={onWindowKeydown} />

<div
	class="flex h-full flex-col overflow-y-auto md:flex-row md:overflow-hidden"
	data-testid="forecast-workbench"
>
	<!--
		The sidebar wrapper is always present in the DOM.  Collapsing hides it with
		Tailwind `hidden` (display:none) instead of destroying it with {#if}.  This
		keeps the single ForecastControls instance permanently mounted so that form
		state (series values, model selection, horizon, compare checkbox…) survives
		sidebar toggle cycles.  The header Run button and Ctrl+Enter shortcut can
		always reach controlsRef without a separate off-screen copy.
	-->
	<!-- Left pane: controls — hidden via CSS when collapsed, never destroyed -->
	<div
		class="flex w-full shrink-0 flex-col border-b bg-sidebar/30 md:w-80 md:border-r md:border-b-0"
		class:hidden={sidebarCollapsed}
		data-testid="forecast-sidebar"
	>
		<div class="flex min-w-0 items-center gap-2 border-b px-4 py-3 pl-14 md:pl-4">
			<TrendingUp class="h-4 w-4 shrink-0 text-muted-foreground" />
			<span class="truncate text-sm font-medium">Controls</span>
			<button
				type="button"
				class="ml-auto flex shrink-0 items-center gap-1 rounded border px-2 py-1 text-[10px] text-muted-foreground hover:border-primary hover:text-foreground"
				onclick={() => (showSamplePicker = !showSamplePicker)}
				data-testid="samples-btn"
				title="Load a sample dataset"
			>
				<FlaskConical class="h-3 w-3" />
				Samples
			</button>
		</div>

		<div class="flex-1 overflow-y-auto p-4">
			{#if showSamplePicker}
				<SamplePicker
					open={true}
					onApply={onSampleApply}
					onClose={() => (showSamplePicker = false)}
				/>
			{/if}
			<!--
				ForecastControls is permanently mounted here (hidden via CSS when the
				sample picker is open).  This preserves controlsRef at all times so
				applySample() calls always reach the live instance directly.
			-->
			<div class:hidden={showSamplePicker}>
				{#key forecastWorkspace.revision}
					<ForecastControls bind:this={controlsRef} />
				{/key}
			</div>
		</div>
	</div>

	<!-- Right pane: results -->
	<div class="flex min-w-0 shrink-0 flex-col md:flex-1 md:overflow-y-auto">
		<div class="flex items-center gap-2 border-b px-4 py-3 pl-14 md:pl-4">
			<!-- Chevron toggle -->
			<button
				type="button"
				class="shrink-0 rounded p-0.5 text-muted-foreground hover:text-foreground"
				onclick={toggleSidebar}
				aria-expanded={!sidebarCollapsed}
				aria-label={sidebarCollapsed ? 'Expand controls sidebar' : 'Collapse controls sidebar'}
				data-testid="sidebar-toggle"
				title={sidebarCollapsed ? 'Expand controls' : 'Collapse controls'}
			>
				{#if sidebarCollapsed}
					<ChevronRight class="h-4 w-4" />
				{:else}
					<ChevronLeft class="h-4 w-4" />
				{/if}
			</button>

			<TrendingUp class="h-4 w-4 text-muted-foreground" />
			<span class="text-sm font-medium">Results</span>

			{#if sidebarCollapsed}
				<!--
					disabled uses reactive store signals (forecasting + modelLoaded) so
					the busy state and model-not-loaded state update instantly.  Fine-
					grained form validity (series content) is intentionally omitted here
					to avoid re-implementing ForecastControls' validation logic; the
					actual controlsRef.run() call still guards on _canRun internally.
					Ctrl+Enter uses controlsRef.canRun() — that imperative call is fine.
				-->
				<button
					type="button"
					class="ml-auto flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors
						{!forecasting && modelLoaded
						? 'bg-primary text-primary-foreground hover:bg-primary/90'
						: 'cursor-not-allowed bg-muted text-muted-foreground'}"
					disabled={forecasting || !modelLoaded}
					onclick={() => controlsRef?.run()}
					data-testid="header-run-btn"
					title="Run forecast (Ctrl+Enter)"
				>
					<Play class="h-3.5 w-3.5" />
					Run
				</button>
			{/if}
		</div>

		{#if forecastWorkspace.storageWarning}
			<p role="status" class="border-b bg-amber-500/10 px-4 py-2 text-sm">
				{forecastWorkspace.storageWarning}
			</p>
		{/if}
		<div class="flex flex-wrap items-center gap-2 border-b px-4 py-3">
			<button
				type="button"
				class="rounded-md border px-3 py-1.5 text-sm hover:bg-accent disabled:opacity-50"
				disabled={forecasting}
				onclick={() => forecastStore.newDraft()}>New forecast</button
			>
			<label class="sr-only" for="saved-forecasts">Saved forecasts</label>
			<select
				id="saved-forecasts"
				class="min-w-0 flex-1 rounded-md border bg-background px-2 py-1.5 text-sm"
				disabled={forecasting || forecastWorkspace.runs.length === 0}
				value={forecastWorkspace.selectedRunId ?? ''}
				onchange={(event) => {
					const run = forecastWorkspace.runs.find((run) => run.id === event.currentTarget.value);
					if (run) forecastStore.openRun(run);
				}}
			>
				<option value=""
					>{forecastWorkspace.runs.length
						? 'Open a saved forecast'
						: 'No saved forecasts yet'}</option
				>
				{#each forecastWorkspace.runs as run (run.id)}
					<option value={run.id}
						>{run.draft.seriesId} · {new Date(run.createdAt).toLocaleString()}</option
					>
				{/each}
			</select>
		</div>
		<!-- KPI strip (served model, horizon, spread, latency, series) -->
		<ForecastKpiStrip />

		<div class="flex flex-1 flex-col gap-4 p-4">
			{#if error}
				<!-- Error state: distinct UI per error kind -->
				<div
					class="rounded-lg border p-4 text-sm
						{errorKind === 'no-model'
						? 'border-amber-400/50 bg-amber-50 text-amber-800 dark:bg-amber-950/30 dark:text-amber-300'
						: errorKind === 'bad-input'
							? 'border-orange-400/50 bg-orange-50 text-orange-800 dark:bg-orange-950/30 dark:text-orange-300'
							: 'border-destructive/50 bg-destructive/10 text-destructive'}"
					role="alert"
					data-testid="forecast-error"
					data-error-kind={errorKind ?? 'generic'}
				>
					<div class="flex items-start gap-2">
						<AlertCircle class="mt-0.5 h-4 w-4 shrink-0" />
						<div>
							<p>{error}</p>
							{#if errorKind === 'no-model'}
								<p class="mt-1 text-xs opacity-75">
									Use the Controls panel to load a <code class="rounded bg-black/10 px-1"
										>.gguf</code
									> Chronos-2 model.
								</p>
							{:else if errorKind === 'bad-input'}
								<p class="mt-1 text-xs opacity-75">
									Check the series values and settings, then retry.
								</p>
							{:else if errorKind === 'server-error'}
								<p class="mt-1 text-xs opacity-75">
									Unexpected server error — check server logs for details.
								</p>
							{/if}
						</div>
					</div>
				</div>
			{/if}

			{#if forecasting}
				<!-- In-progress state -->
				<div class="flex flex-col items-center gap-3 py-12 text-muted-foreground">
					<Loader2 class="h-8 w-8 animate-spin" />
					<p class="text-sm">Running forecast…</p>
					<p class="text-xs">Forecasting {lastRequest?.horizon ?? '?'} steps…</p>
				</div>
			{:else if results && isGridMode && expandedSeries == null}
				<!-- Grid mode: small-multiples for >2 series -->
				<ForecastChartGrid
					{results}
					{historyBySeries}
					quantileLevels={results.quantile_levels}
					horizon={results.horizon}
					onExpand={(id) => {
						expandedSeries = id;
					}}
				/>
			{:else if results && isGridMode && expandedSeries != null && expandedTarget != null}
				<!-- Expanded view: single series with back button -->
				<div class="mb-2 flex items-center gap-2">
					<button
						type="button"
						class="rounded border px-2 py-1 text-[11px] text-muted-foreground hover:border-primary hover:text-foreground"
						onclick={() => {
							expandedSeries = null;
						}}
					>
						← Back to grid
					</button>
					<span class="truncate text-sm font-medium">{expandedSeries}</span>
				</div>
				<div class="rounded-lg border bg-card p-3" data-testid="forecast-chart-wrapper">
					<ForecastFanChart
						historyValues={expandedHistoryValues}
						forecastResult={expandedTarget}
						quantileLevels={results.quantile_levels}
						horizon={results.horizon}
						{baseResult}
					/>
				</div>
			{:else if results && selectedTarget}
				<!-- Fan chart (≤2 series) -->
				<div class="rounded-lg border bg-card p-3" data-testid="forecast-chart-wrapper">
					<ForecastFanChart
						{historyValues}
						forecastResult={selectedTarget}
						quantileLevels={results.quantile_levels}
						horizon={results.horizon}
						{baseResult}
					/>
				</div>

				<!-- Results table + inspector -->
				<ForecastResultsTable
					forecastResponse={results}
					{lastRequest}
					bind:selectedTarget={selectedTargetIdx}
				/>
			{:else if !modelLoaded}
				<!-- No-model empty state -->
				<div
					class="flex flex-1 flex-col items-center justify-center gap-3 py-16 text-center text-muted-foreground"
					role="status"
					aria-label="No model loaded"
				>
					<TrendingUp class="h-12 w-12 opacity-30" />
					<div>
						<p class="font-medium">Load a Chronos-2 model</p>
						<p class="mt-1 text-sm">
							Use the Controls panel to load a
							<code class="rounded bg-muted px-1 py-0.5 text-xs">.gguf</code>
							Chronos-2 model file.
						</p>
					</div>
				</div>
			{:else}
				<!-- Model ready, no forecast yet -->
				<div
					class="flex flex-1 flex-col items-center justify-center gap-3 py-16 text-center text-muted-foreground"
					role="status"
					aria-label="Ready to forecast"
				>
					<TrendingUp class="h-12 w-12 opacity-30" />
					<div>
						<p class="font-medium">Add a series and Run</p>
						<p class="mt-1 text-sm">
							Paste a time series in the Controls panel and click <strong>Run forecast</strong>.
						</p>
					</div>
				</div>
			{/if}
		</div>
	</div>
</div>
