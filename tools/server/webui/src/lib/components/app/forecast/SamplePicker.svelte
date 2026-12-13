<script lang="ts">
	import { FORECAST_SAMPLES, type ForecastSampleEntry } from '$lib/data/forecast-samples';
	import {
		forecastStore,
		forecastModelsStore,
		chronosModelLoaded
	} from '$lib/stores/forecast.svelte';
	import type { ForecastRequest } from '$lib/types/forecast';

	interface Props {
		/**
		 * Called when a sample is applied so the parent workbench can update
		 * its controls state. The parent is responsible for populating its own
		 * series state — SamplePicker fires the forecast directly via the store.
		 */
		onApply?: (sample: ForecastSampleEntry) => void;
		/** Whether to show the picker (toggled by parent) */
		open?: boolean;
		onClose?: () => void;
	}

	let { onApply, open = true, onClose }: Props = $props();

	let modelLoaded = $derived(chronosModelLoaded());
	let applying = $state<number | null>(null); // index of the sample being applied

	async function applySample(sample: ForecastSampleEntry, idx: number) {
		applying = idx;
		try {
			// Notify parent so it can update its controls state (series, covariates, etc.)
			onApply?.(sample);

			// Auto-run forecast if a model is loaded
			if (modelLoaded) {
				const req: ForecastRequest = {
					horizon: sample.horizon,
					context_length: sample.contextLength,
					cross_learning: sample.crossLearning || undefined,
					quantile_levels: sample.quantileLevels ?? undefined,
					series: sample.series
				};
				await forecastStore.forecast(req);
			}

			onClose?.();
		} finally {
			applying = null;
		}
	}
</script>

{#if open}
	<div
		class="flex flex-col gap-2"
		role="dialog"
		aria-label="Sample datasets"
		data-testid="sample-picker"
	>
		<div class="flex items-center justify-between">
			<p class="text-xs font-medium text-foreground">Sample datasets</p>
			{#if onClose}
				<button
					type="button"
					class="text-[10px] text-muted-foreground hover:text-foreground"
					onclick={onClose}
				>Dismiss</button>
			{/if}
		</div>

		{#if !modelLoaded}
			<p class="text-[10px] text-amber-600 dark:text-amber-400">
				No model loaded — samples will populate the form but won't auto-run.
			</p>
		{/if}

		<div class="flex flex-col gap-1.5" data-testid="sample-cards">
			{#each FORECAST_SAMPLES as sample, idx}
				<button
					type="button"
					class="group flex items-start gap-3 rounded-md border bg-card p-3 text-left transition-colors hover:border-primary hover:bg-primary/5 disabled:opacity-60"
					disabled={applying !== null}
					onclick={() => applySample(sample, idx)}
					data-testid="sample-card-{idx}"
				>
					<span class="mt-0.5 shrink-0 text-base leading-none" aria-hidden="true">
						{sample.icon}
					</span>
					<div class="min-w-0 flex-1">
						<p class="text-xs font-medium group-hover:text-primary">
							{sample.name}
							{#if applying === idx}
								<span class="ml-1 text-[10px] text-muted-foreground">(applying…)</span>
							{/if}
						</p>
						<p class="mt-0.5 text-[10px] leading-relaxed text-muted-foreground">
							{sample.description}
						</p>
						<div class="mt-1.5 flex flex-wrap gap-1">
							<span class="rounded bg-muted px-1 py-0.5 text-[9px] text-muted-foreground">
								h={sample.horizon}
							</span>
							<span class="rounded bg-muted px-1 py-0.5 text-[9px] text-muted-foreground">
								{sample.series.filter(s => s.role === 'target').length} target{sample.series.filter(s => s.role === 'target').length !== 1 ? 's' : ''}
							</span>
							{#if sample.series.some(s => s.role !== 'target')}
								<span class="rounded bg-amber-100 px-1 py-0.5 text-[9px] text-amber-700 dark:bg-amber-900/30 dark:text-amber-400">
									covariates
								</span>
							{/if}
							{#if sample.crossLearning}
								<span class="rounded bg-blue-100 px-1 py-0.5 text-[9px] text-blue-700 dark:bg-blue-900/30 dark:text-blue-400">
									cross-learning
								</span>
							{/if}
						</div>
					</div>
					<span class="shrink-0 text-[10px] text-muted-foreground group-hover:text-primary">
						{modelLoaded ? 'Apply + Run →' : 'Apply →'}
					</span>
				</button>
			{/each}
		</div>
	</div>
{/if}
