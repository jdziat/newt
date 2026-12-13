<script lang="ts">
	import type { ForecastResponse } from '$lib/types/forecast';
	import { seriesColor } from '$lib/utils/chart-colors';
	import ForecastFanChart from './ForecastFanChart.svelte';

	interface Props {
		results: ForecastResponse;
		historyBySeries: Record<string, (number | null)[]>;
		quantileLevels: number[];
		horizon: number;
		onExpand: (seriesId: string) => void;
	}

	let { results, historyBySeries, quantileLevels, horizon, onExpand }: Props = $props();

	/** Returns true if both forecast mean and history are all-null/NaN */
	function isAllEmpty(forecastMean: (number | null)[], history: (number | null)[]): boolean {
		const meanEmpty = forecastMean.every((v) => v == null || !isFinite(v as number));
		const histEmpty = history.every((v) => v == null || !isFinite(v as number));
		return meanEmpty && histEmpty;
	}
</script>

<div class="grid grid-cols-2 gap-3">
	{#each results.forecasts as forecast, i (forecast.id)}
		{@const color = seriesColor(i)}
		{@const history = historyBySeries[forecast.id] ?? []}
		{@const isEmpty = isAllEmpty(forecast.mean, history)}
		<button
			type="button"
			class="rounded-lg border bg-card p-2 text-left hover:border-primary/50 transition-colors"
			data-series-color={color}
			title={forecast.id}
			onclick={() => onExpand(forecast.id)}
		>
			<div class="mb-1 truncate text-[10px] font-medium text-muted-foreground">{forecast.id}</div>
			{#if isEmpty}
				<div class="flex h-20 items-center justify-center text-[10px] text-muted-foreground">
					no data
				</div>
			{:else}
				<ForecastFanChart
					historyValues={history}
					forecastResult={forecast}
					{quantileLevels}
					{horizon}
					mini={true}
					seriesIndex={i}
				/>
			{/if}
		</button>
	{/each}
</div>
