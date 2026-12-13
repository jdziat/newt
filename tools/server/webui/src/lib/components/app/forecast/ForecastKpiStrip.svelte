<script lang="ts">
	import {
		forecasts,
		isForecasting,
		baseForecasts,
		forecastLatencyMs,
		forecastCompareError
	} from '$lib/stores/forecast.svelte';
	import { CollectionsService } from '$lib/services/collections';
	import type { Collection } from '$lib/types/collections';
	import { quantileKey } from '$lib/utils/forecast-quantile';
	import type { ForecastResponse } from '$lib/types/forecast';

	// ── Reactive store bindings ───────────────────────────────────────────────────
	let results = $derived(forecasts());
	let forecasting = $derived(isForecasting());
	let base = $derived(baseForecasts());
	let latency = $derived(forecastLatencyMs());
	let compareErr = $derived(forecastCompareError());

	// ── served_model friendly-name resolution (MOVED from ForecastWorkbench) ─────
	// Fetch at most once per session (fetched latch) so repeated forecasts against
	// a collection don't re-list every time; the list is small + rarely changes.
	let knownCollections = $state<Collection[]>([]);
	let _collectionsFetched = false;
	$effect(() => {
		if (results?.served_model?.startsWith('collection:') && !_collectionsFetched) {
			_collectionsFetched = true;
			CollectionsService.listCollections()
				.then((cols) => {
					knownCollections = cols;
				})
				.catch(() => {
					/* non-fatal */
				});
		}
	});

	/** Human-readable label for the served_model. */
	let servedModelLabel = $derived.by(() => {
		const sm = results?.served_model;
		if (!sm) return null;
		if (sm.startsWith('collection:')) {
			const id = sm.slice('collection:'.length);
			const col = knownCollections.find((c) => c.id === id);
			return col ? col.name : id;
		}
		return sm; // "base" or any other raw value
	});

	// ── Spread computation ────────────────────────────────────────────────────────
	// Spread = mean of (qHigh − qLow) across all forecast steps × all series,
	// using the lowest and highest available quantile levels (typically p10/p90).
	function computeSpread(response: ForecastResponse): number | null {
		if (!response || response.forecasts.length === 0) return null;
		const levels = [...response.quantile_levels].sort((a, b) => a - b);
		if (levels.length < 2) return null;

		const loKey = quantileKey(levels[0]);
		const hiKey = quantileKey(levels[levels.length - 1]);

		let total = 0;
		let count = 0;
		for (const series of response.forecasts) {
			const lo = series.quantiles[loKey];
			const hi = series.quantiles[hiKey];
			if (!lo || !hi) continue;
			for (let i = 0; i < response.horizon; i++) {
				const loV = lo[i];
				const hiV = hi[i];
				if (loV != null && hiV != null && isFinite(loV) && isFinite(hiV)) {
					total += hiV - loV;
					count++;
				}
			}
		}
		return count > 0 ? total / count : null;
	}

	let spread = $derived(results ? computeSpread(results) : null);
	let baseSpread = $derived(base ? computeSpread(base) : null);

	// ── Base served_model label ───────────────────────────────────────────────────
	let baseServedLabel = $derived.by(() => {
		const sm = base?.served_model;
		if (!sm) return null;
		if (sm.startsWith('collection:')) {
			const id = sm.slice('collection:'.length);
			const col = knownCollections.find((c) => c.id === id);
			return col ? col.name : id;
		}
		return sm;
	});

	// ── Formatters ────────────────────────────────────────────────────────────────
	const compactFmt = new Intl.NumberFormat('en', {
		notation: 'compact',
		maximumSignificantDigits: 3
	});
</script>

{#if forecasting}
	<!-- Skeleton row while forecasting -->
	<div
		class="flex items-center gap-4 border-b px-4 py-2 text-xs"
		data-testid="kpi-skeleton"
		aria-label="Computing forecast…"
	>
		<div class="h-3 w-16 animate-pulse rounded bg-muted"></div>
		<div class="h-3 w-16 animate-pulse rounded bg-muted"></div>
		<div class="h-3 w-16 animate-pulse rounded bg-muted"></div>
		<div class="h-3 w-16 animate-pulse rounded bg-muted"></div>
		<div class="h-3 w-16 animate-pulse rounded bg-muted"></div>
	</div>
{:else if results}
	<!-- KPI strip -->
	<div
		class="flex flex-wrap items-center gap-x-5 gap-y-1 border-b px-4 py-2 text-xs"
		data-testid="kpi-strip"
	>
		<!-- Served model -->
		{#if servedModelLabel}
			<span class="flex items-center gap-1">
				<span class="text-muted-foreground">Served</span>
				<span class="font-medium" data-testid="kpi-served">{servedModelLabel}</span>
			</span>
		{/if}

		<!-- Horizon -->
		<span class="flex items-center gap-1">
			<span class="text-muted-foreground">Horizon</span>
			<span class="font-mono font-medium" data-testid="kpi-horizon">{results.horizon}</span>
		</span>

		<!-- Spread -->
		{#if spread != null}
			<span class="flex items-center gap-1">
				<span class="text-muted-foreground">Spread</span>
				<span
					class="font-mono font-medium"
					data-testid="kpi-spread"
					title="Mean (p90 − p10) across forecast horizon"
				>{compactFmt.format(spread)}</span>
			</span>
		{/if}

		<!-- Latency -->
		{#if latency != null}
			<span class="flex items-center gap-1">
				<span class="text-muted-foreground">Latency</span>
				<span class="font-mono font-medium" data-testid="kpi-latency">{latency} ms</span>
			</span>
		{/if}

		<!-- Series count -->
		<span class="flex items-center gap-1">
			<span class="text-muted-foreground">Series</span>
			<span class="font-mono font-medium" data-testid="kpi-series">{results.forecasts.length}</span>
		</span>

		<!-- Base model comparison KPIs (when comparison result is available) -->
		{#if base}
			<span class="text-muted-foreground/50">·</span>

			{#if baseServedLabel}
				<span class="flex items-center gap-1">
					<span class="text-muted-foreground">Base</span>
					<span
						class="font-medium"
						style="color: var(--chart-2);"
						data-testid="kpi-base-served"
					>{baseServedLabel}</span>
				</span>
			{/if}

			{#if baseSpread != null}
				<span class="flex items-center gap-1">
					<span class="text-muted-foreground">Base spread</span>
					<span
						class="font-mono font-medium"
						style="color: var(--chart-2);"
						data-testid="kpi-base-spread"
					>{compactFmt.format(baseSpread)}</span>
				</span>
			{/if}
		{/if}

		<!-- Compare error notice -->
		{#if compareErr}
			<span class="text-destructive" title={compareErr}>⚠ Base failed</span>
		{/if}
	</div>
{/if}
