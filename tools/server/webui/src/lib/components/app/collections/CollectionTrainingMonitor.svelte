<script lang="ts">
	import { onDestroy } from 'svelte';
	import { Square, Activity } from '@lucide/svelte';
	import { collectionsTrainingStore } from '$lib/stores/collections-training.svelte';
	import { collectionsStore, setPendingForecast } from '$lib/stores/collections.svelte';
	import CollectionTrainingLossChart from '$lib/components/app/collections/CollectionTrainingLossChart.svelte';

	interface Props {
		collectionId: string;
		jobId: string;
		/** Called once when the job reaches a terminal status (completed/cancelled/failed). */
		onTerminal?: () => void;
		/** Called when the user clicks "Train again" on a cancelled or failed job. */
		onTrainAgain?: () => void;
	}

	let { collectionId, jobId, onTerminal, onTrainAgain }: Props = $props();

	const store = collectionsTrainingStore;

	let status = $derived(store.status);
	let progress = $derived(store.progress);
	let progressPercent = $derived(store.progressPercent);
	let perWindowLoss = $derived(store.perWindowLoss);
	let epochMeanLoss = $derived(store.epochMeanLoss);
	let evalLoss = $derived(store.evalLoss);
	let hasPerLabel = $derived(store.hasPerLabel);
	let logs = $derived(store.logs);
	let error = $derived(store.error);
	let model_id = $derived(store.model_id);
	let latestLoss = $derived(store.latestLoss);

	function statusColor(s: string): string {
		switch (s) {
			case 'running':
				return 'bg-blue-500';
			case 'completed':
				return 'bg-green-500';
			case 'failed':
				return 'bg-red-500';
			case 'cancelled':
				return 'bg-yellow-500';
			case 'queued':
			case 'pending':
				return 'bg-amber-500';
			default:
				return 'bg-muted-foreground';
		}
	}

	function statusLabel(s: string | null): string {
		if (!s) return 'connecting…';
		return s.charAt(0).toUpperCase() + s.slice(1);
	}

	// Resolve the collection name for the completion panel
	let collectionName = $derived(
		collectionsStore.collections.find((c) => c.id === collectionId)?.name ?? null
	);

	// Connect on mount; re-connect if jobId changes
	$effect(() => {
		store.connectToJob(collectionId, jobId);
	});

	onDestroy(() => {
		store.disconnect();
	});

	// Notify an interested caller once on completion. The workbench retains the job
	// id so its terminal result and forecast link survive navigation and reload.
	// _terminalFired is a plain `let` (intentionally NOT $state): it's a one-shot
	// closure guard mutated only inside this $effect. Making it $state would add it
	// as a reactive dependency and create a self-triggering loop — do not change it.
	let _terminalFired = false;
	$effect(() => {
		if (store.isTerminal && !_terminalFired) {
			_terminalFired = true;
			onTerminal?.();
		}
	});

	// Auto-scroll log area
	let logEl = $state<HTMLDivElement | null>(null);
	$effect(() => {
		// Touch logs.length to subscribe; then scroll
		if (logs.length > 0 && logEl) {
			logEl.scrollTop = logEl.scrollHeight;
		}
	});
</script>

<div class="space-y-4" data-testid="collection-training-monitor">
	<!-- Status + Progress -->
	<div class="rounded-lg border bg-card p-4">
		<div class="mb-3 flex items-center justify-between">
			<div class="flex items-center gap-2">
				<span class="h-2 w-2 rounded-full {statusColor(status ?? '')}"></span>
				<span class="text-sm font-medium capitalize">{statusLabel(status)}</span>
				<span class="font-mono text-xs text-muted-foreground">{jobId.slice(0, 8)}</span>
			</div>

			{#if status === 'running' || status === 'queued' || status === 'pending'}
				<button
					type="button"
					class="flex items-center gap-1 rounded border px-2 py-1 text-xs text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
					onclick={() => store.cancel()}
					data-testid="cancel-btn"
				>
					<Square class="h-3 w-3" />
					Cancel
				</button>
			{/if}
		</div>

		<!-- Progress bar -->
		<div class="mb-3 h-2 w-full overflow-hidden rounded-full bg-muted">
			<div
				class="h-full rounded-full bg-primary transition-all duration-300"
				style="width: {progressPercent}%"
				data-testid="progress-bar"
			></div>
		</div>

		<!-- Epoch / Window / Loss grid -->
		{#if progress}
			<div class="grid grid-cols-2 gap-3 sm:grid-cols-4">
				<div>
					<p class="text-[10px] text-muted-foreground">Epoch</p>
					<p class="text-sm font-medium tabular-nums" data-testid="epoch-display">
						{store.displayEpoch} / {progress.total_epochs}
					</p>
				</div>
				<div>
					<p class="text-[10px] text-muted-foreground">Window</p>
					<p class="text-sm font-medium tabular-nums">
						{progress.current_window} / {progress.total_windows}
					</p>
				</div>
				<div>
					<p class="text-[10px] text-muted-foreground">Loss</p>
					<p class="text-sm font-medium tabular-nums" data-testid="loss-display">
						{latestLoss !== null ? latestLoss.toFixed(4) : '--'}
					</p>
				</div>
				<div>
					<p class="text-[10px] text-muted-foreground">Status</p>
					<p class="text-sm font-medium capitalize">{statusLabel(status)}</p>
				</div>
			</div>
		{/if}

		<!-- Error message -->
		{#if error}
			<div
				class="mt-3 rounded border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-400"
			>
				{error}
			</div>
		{/if}
	</div>

	<!-- Loss chart -->
	<div class="rounded-lg border bg-card p-4">
		<h4 class="mb-2 text-sm font-medium">Loss</h4>
		<CollectionTrainingLossChart
			perWindow={perWindowLoss}
			epochMean={epochMeanLoss}
			{evalLoss}
			perLabel={hasPerLabel}
		/>
	</div>

	<!-- Completed: model info + forecast link -->
	{#if status === 'completed' && model_id}
		<div
			class="flex items-center gap-3 rounded-lg border bg-card p-4"
			data-testid="completion-panel"
		>
			<Activity class="h-5 w-5 shrink-0 text-green-500" />
			<div class="min-w-0 flex-1">
				<p class="text-sm font-medium text-green-600 dark:text-green-400">
					Training complete{collectionName ? ` — ${collectionName}` : ''}
				</p>
				<p class="mt-0.5 truncate font-mono text-xs text-muted-foreground" title={model_id}>
					{model_id}
				</p>
			</div>
			<a
				href="#/forecast"
				class="shrink-0 rounded border px-3 py-1.5 text-sm text-primary hover:bg-primary/10"
				data-testid="forecast-link"
				onclick={() => setPendingForecast(collectionId)}
			>
				Forecast with this model
			</a>
		</div>
	{/if}

	<!-- Cancelled / Failed: error info + "Train again" -->
	{#if status === 'cancelled' || status === 'failed'}
		<div class="flex items-center gap-3 rounded-lg border bg-card p-4" data-testid="terminal-panel">
			<Activity
				class="h-5 w-5 shrink-0 {status === 'failed' ? 'text-red-500' : 'text-yellow-500'}"
			/>
			<div class="min-w-0 flex-1">
				<p
					class="text-sm font-medium {status === 'failed'
						? 'text-red-600 dark:text-red-400'
						: 'text-yellow-600 dark:text-yellow-400'}"
				>
					{status === 'cancelled' ? 'Training cancelled' : 'Training failed'}{collectionName
						? ` — ${collectionName}`
						: ''}
				</p>
				{#if error}
					<p class="mt-0.5 truncate font-mono text-xs text-muted-foreground" title={error}>
						{error}
					</p>
				{/if}
			</div>
			{#if onTrainAgain}
				<button
					type="button"
					class="shrink-0 rounded border px-3 py-1.5 text-sm text-primary hover:bg-primary/10"
					data-testid="train-again-btn"
					onclick={onTrainAgain}
				>
					Train again
				</button>
			{/if}
		</div>
	{/if}

	<!-- Scrollable log area -->
	{#if logs.length > 0}
		<div class="rounded-lg border bg-card p-4">
			<h4 class="mb-2 text-sm font-medium">Log</h4>
			<div
				bind:this={logEl}
				class="h-40 overflow-y-auto font-mono text-xs leading-relaxed"
				data-testid="log-area"
			>
				{#each logs as entry (entry.id)}
					<div
						class="{entry.level === 'error'
							? 'text-red-400'
							: entry.level === 'warn'
								? 'text-yellow-400'
								: 'text-muted-foreground'} py-0.5"
					>
						{entry.message}
					</div>
				{/each}
			</div>
		</div>
	{/if}
</div>
