<script lang="ts">
	import { Beaker } from '@lucide/svelte';
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import TrainingHistoryTable from './TrainingHistoryTable.svelte';
	import TrainingComparison from './TrainingComparison.svelte';
	import TrainingSweepBuilder from './TrainingSweepBuilder.svelte';
	import TrainingSweepResults from './TrainingSweepResults.svelte';
	import { trainingStore } from '$lib/stores/training.svelte';
	import { TrainingService } from '$lib/services/training';
	import type { TrainingJob, TrainingSweep } from '$lib/types/training';

	const COLORS = [
		'hsl(220, 70%, 55%)',
		'hsl(340, 70%, 55%)',
		'hsl(160, 70%, 40%)',
		'hsl(40, 80%, 50%)',
		'hsl(280, 60%, 55%)',
		'hsl(20, 80%, 55%)'
	];

	let comparisonIds = $derived(trainingStore.comparisonJobIds);
	let comparisonJobs = $state<TrainingJob[]>([]);
	let fetchError = $state<string | null>(null);

	// Sweep state
	let showSweepBuilder = $state(false);
	let activeSweep = $state<TrainingSweep | null>(null);
	let sweepJobs = $state<TrainingJob[]>([]);
	let sweepPollInterval: ReturnType<typeof setInterval> | null = null;

	// Reactively fetch full job details when comparisonIds changes
	$effect(() => {
		const ids = comparisonIds;
		if (ids.length < 2) {
			comparisonJobs = [];
			fetchError = null;
			return;
		}

		// Fetch all selected jobs in parallel
		Promise.all(ids.map((id) => TrainingService.getJob(id)))
			.then((results) => {
				comparisonJobs = results;
				fetchError = null;
			})
			.catch((e) => {
				fetchError = e instanceof Error ? e.message : 'Failed to fetch comparison jobs';
			});
	});

	// Build chart data from fetched jobs (empty for completed jobs without live data)
	let comparisonChartData = $derived.by(() => {
		if (comparisonJobs.length < 2) return undefined;
		// We don't have historical data points for completed jobs from the API,
		// so we return undefined to show the placeholder message.
		// If jobData were streamed/stored, we'd build it here.
		return undefined;
	});

	function handleClear() {
		trainingStore.clearComparison();
	}

	function handleSweepSubmit(sweep: TrainingSweep) {
		showSweepBuilder = false;
		activeSweep = sweep;
		sweepJobs = [];
		// Start polling for sweep results
		startSweepPolling(sweep.id);
	}

	function handleSweepCancel() {
		showSweepBuilder = false;
	}

	function startSweepPolling(sweepId: string) {
		stopSweepPolling();
		fetchSweepData(sweepId);
		sweepPollInterval = setInterval(() => fetchSweepData(sweepId), 3000);
	}

	function stopSweepPolling() {
		if (sweepPollInterval) {
			clearInterval(sweepPollInterval);
			sweepPollInterval = null;
		}
	}

	async function fetchSweepData(sweepId: string) {
		try {
			const sweepData = await TrainingService.getSweep(sweepId);
			activeSweep = sweepData;

			// Fetch all sweep jobs in parallel
			const jobResults = await Promise.all(
				sweepData.job_ids.map((id) => TrainingService.getJob(id).catch(() => null))
			);
			sweepJobs = jobResults.filter((j): j is TrainingJob => j !== null);

			// Stop polling if sweep is done
			if (sweepData.status === 'completed' || sweepData.status === 'cancelled') {
				stopSweepPolling();
			}
		} catch {
			// Ignore poll errors
		}
	}

	// Get base params for sweep builder (from last completed job or defaults)
	let sweepBaseParams = $derived.by(() => {
		const last = trainingStore.repeatLastJob();
		return last ?? {};
	});
</script>

<div class="flex h-full">
	<div class="min-w-0 flex-1 overflow-y-auto">
		<ScrollArea class="h-full">
			<div class="mx-auto w-full max-w-5xl space-y-6 p-6">
				<!-- Header with sub-nav -->
				<div class="flex items-center justify-between">
					<div>
						<h2 class="text-2xl font-semibold">Training Analysis</h2>
						<p class="text-sm text-muted-foreground">
							Compare jobs, review history, and analyze sweep results
						</p>
					</div>
					<div class="flex items-center gap-2">
						{#if !showSweepBuilder}
							<button
								type="button"
								class="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-sm font-medium text-muted-foreground hover:bg-accent hover:text-foreground"
								onclick={() => (showSweepBuilder = true)}
							>
								<Beaker class="h-4 w-4" />
								New Sweep
							</button>
						{/if}
						<div class="flex gap-1 rounded-lg border p-0.5">
							<a
								href="#/training"
								class="rounded px-3 py-1 text-sm text-muted-foreground hover:text-foreground"
							>Train</a>
							<a
								href="#/training/analysis"
								class="rounded px-3 py-1 text-sm font-medium bg-primary/10 text-primary"
							>Analysis</a>
						</div>
					</div>
				</div>

				<!-- Sweep builder (inline) -->
				{#if showSweepBuilder}
					<TrainingSweepBuilder
						baseParams={sweepBaseParams}
						onSubmit={handleSweepSubmit}
						onCancel={handleSweepCancel}
					/>
				{/if}

				<!-- Sweep results (when a sweep is active) -->
				{#if activeSweep && sweepJobs.length > 0}
					<TrainingSweepResults
						sweep={activeSweep}
						jobs={sweepJobs}
					/>
				{:else if activeSweep}
					<div class="rounded-lg border bg-card p-4">
						<p class="text-xs text-muted-foreground">Loading sweep results...</p>
					</div>
				{/if}

				<!-- History table -->
				<TrainingHistoryTable />

				<!-- Comparison section (shown when 2+ jobs selected) -->
				{#if comparisonIds.length >= 2 && comparisonJobs.length >= 2}
					<TrainingComparison
						jobs={comparisonJobs}
						jobData={comparisonChartData}
						onClear={handleClear}
					/>
				{:else if comparisonIds.length >= 2}
					<div class="rounded-lg border bg-card p-4">
						<p class="text-xs text-muted-foreground">Loading comparison data...</p>
					</div>
				{/if}

				{#if fetchError}
					<div class="rounded border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">
						{fetchError}
					</div>
				{/if}
			</div>
		</ScrollArea>
	</div>
</div>
