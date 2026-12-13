<script lang="ts">
	import { ChevronDown, ChevronRight, Copy, Download } from '@lucide/svelte';
	import type { ForecastResponse, ForecastRequest } from '$lib/types/forecast';
	import { sortedQuantileKeys, quantileLabel } from '$lib/utils/forecast-quantile';

	interface Props {
		forecastResponse: ForecastResponse | null;
		lastRequest: ForecastRequest | null;
		/** Currently selected target index (for multi-target selector) */
		selectedTarget?: number;
		onTargetChange?: (idx: number) => void;
	}

	let {
		forecastResponse,
		lastRequest,
		selectedTarget = $bindable(0),
		onTargetChange
	}: Props = $props();

	// ── Target selector ──────────────────────────────────────────────────────────
	let targets = $derived(forecastResponse?.forecasts ?? []);
	let target = $derived(targets[selectedTarget] ?? null);

	// Use the ACTUAL keys from the response quantiles record as the source of
	// truth — not the quantile_levels number array — to guarantee key/lookup parity
	// regardless of float32 precision in quantile_levels.
	let sortedKeys = $derived(target ? sortedQuantileKeys(target.quantiles) : []);

	function selectTarget(idx: number) {
		selectedTarget = idx;
		onTargetChange?.(idx);
	}

	// ── CSV export helpers ───────────────────────────────────────────────────────
	function buildCSV(): string {
		if (!forecastResponse || !target) return '';
		const header = ['step', ...sortedKeys.map((k) => quantileLabel(k)), 'mean'].join(',');
		const rows: string[] = [];
		for (let i = 0; i < forecastResponse.horizon; i++) {
			const qVals = sortedKeys.map((k) => {
				const v = target.quantiles[k]?.[i];
				return v == null || !isFinite(v as number) ? '' : String(v);
			});
			const meanVal = target.mean[i];
			rows.push([i + 1, ...qVals, meanVal == null || !isFinite(meanVal as number) ? '' : meanVal].join(','));
		}
		return [header, ...rows].join('\n');
	}

	function copyCSV() {
		navigator.clipboard.writeText(buildCSV()).catch(() => {});
	}

	function downloadCSV() {
		const csv = buildCSV();
		const blob = new Blob([csv], { type: 'text/csv' });
		const url = URL.createObjectURL(blob);
		const a = document.createElement('a');
		a.href = url;
		a.download = `forecast-${target?.id ?? 'result'}.csv`;
		a.click();
		URL.revokeObjectURL(url);
	}

	// ── Request inspector ────────────────────────────────────────────────────────
	let inspectorOpen = $state(false);
	let requestJson = $derived(
		lastRequest ? JSON.stringify(lastRequest, null, 2) : null
	);

	function formatCell(val: number | null | undefined): string {
		if (val == null || !isFinite(val as number)) return '—'; // em dash
		return (val as number).toFixed(4);
	}
</script>

{#if !forecastResponse}
	<div class="flex h-32 items-center justify-center text-sm text-muted-foreground">
		No forecast results yet.
	</div>
{:else}
	<div class="flex flex-col gap-3">
		<!-- Multi-target selector -->
		{#if targets.length > 1}
			<div class="flex flex-wrap gap-1">
				{#each targets as t, i}
					<button
						type="button"
						class="rounded-md px-2.5 py-1 text-xs font-medium transition-colors
							{selectedTarget === i
								? 'bg-primary text-primary-foreground'
								: 'bg-muted text-muted-foreground hover:bg-muted/80'}"
						onclick={() => selectTarget(i)}
					>
						{t.id}
					</button>
				{/each}
			</div>
		{/if}

		<!-- CSV actions -->
		<div class="flex items-center justify-between">
			<span class="text-xs text-muted-foreground">
				{forecastResponse.horizon} steps · {sortedKeys.length} quantile{sortedKeys.length !== 1 ? 's' : ''} + mean
			</span>
			<div class="flex gap-1">
				<button
					type="button"
					class="flex items-center gap-1 rounded px-2 py-1 text-xs text-muted-foreground hover:text-foreground"
					onclick={copyCSV}
					title="Copy CSV to clipboard"
				>
					<Copy class="h-3 w-3" />
					Copy CSV
				</button>
				<button
					type="button"
					class="flex items-center gap-1 rounded px-2 py-1 text-xs text-muted-foreground hover:text-foreground"
					onclick={downloadCSV}
					title="Download as CSV file"
				>
					<Download class="h-3 w-3" />
					Download CSV
				</button>
			</div>
		</div>

		<!-- Results table -->
		{#if target}
			<div class="overflow-auto rounded-md border">
				<table class="w-full text-xs">
					<thead class="border-b bg-muted/40">
						<tr>
							<th class="px-3 py-2 text-left font-medium text-muted-foreground">Step</th>
							{#each sortedKeys as key}
								<th class="px-3 py-2 text-right font-medium text-muted-foreground">
									{quantileLabel(key)}
								</th>
							{/each}
							<th class="px-3 py-2 text-right font-medium text-muted-foreground">Mean</th>
						</tr>
					</thead>
					<tbody>
						{#each { length: forecastResponse.horizon } as _, i}
							<tr class="border-b last:border-0 hover:bg-muted/20">
								<td class="px-3 py-1.5 font-mono text-muted-foreground">{i + 1}</td>
								{#each sortedKeys as key}
									<td class="px-3 py-1.5 text-right font-mono">
										{formatCell(target.quantiles[key]?.[i])}
									</td>
								{/each}
								<td class="px-3 py-1.5 text-right font-mono text-muted-foreground">
									{formatCell(target.mean[i])}
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		{/if}

		<!-- Request JSON inspector -->
		{#if requestJson}
			<div class="rounded-md border">
				<button
					type="button"
					class="flex w-full items-center gap-2 px-3 py-2 text-xs text-muted-foreground hover:text-foreground"
					onclick={() => (inspectorOpen = !inspectorOpen)}
				>
					{#if inspectorOpen}
						<ChevronDown class="h-3 w-3" />
					{:else}
						<ChevronRight class="h-3 w-3" />
					{/if}
					Show request JSON
				</button>
				{#if inspectorOpen}
					<div class="border-t bg-muted/20 p-3">
						<pre class="overflow-auto text-[10px] leading-relaxed text-muted-foreground">{requestJson}</pre>
					</div>
				{/if}
			</div>
		{/if}
	</div>
{/if}
