<script lang="ts">
	import { Square, Clock, Search, Download, Zap, HardDrive } from '@lucide/svelte';
	import { trainingStore } from '$lib/stores/training.svelte';
	import { TrainingService } from '$lib/services/training';
	import TrainingLossChart from './TrainingLossChart.svelte';

	let job = $derived(trainingStore.activeJob);
	let metrics = $derived(trainingStore.activeMetrics);
	let progress = $derived(trainingStore.progressPercent);
	let dataPoints = $derived(trainingStore.dataPoints);
	let statusMessage = $derived(trainingStore.statusMessage);
	let gpuStats = $derived(trainingStore.gpuStats);

	function formatEta(seconds?: number): string {
		if (!seconds || seconds <= 0) return '--';
		if (seconds < 60) return `${Math.round(seconds)}s`;
		if (seconds < 3600) return `${Math.round(seconds / 60)}m`;
		return `${Math.round(seconds / 3600)}h ${Math.round((seconds % 3600) / 60)}m`;
	}

	function statusColor(status: string): string {
		switch (status) {
			case 'running':
				return 'bg-blue-500';
			case 'completed':
				return 'bg-green-500';
			case 'failed':
				return 'bg-red-500';
			case 'cancelled':
				return 'bg-yellow-500';
			case 'queued':
				return 'bg-amber-500';
			default:
				return 'bg-muted-foreground';
		}
	}
</script>

{#if job}
	<div class="space-y-4">
		<!-- Status + Progress -->
		<div class="rounded-lg border bg-card p-4">
			<div class="mb-3 flex items-center justify-between">
				<div class="flex items-center gap-2">
					<span class="h-2 w-2 rounded-full {statusColor(job.status)}"></span>
					<span class="text-sm font-medium capitalize">{job.status}</span>
					<span class="text-xs text-muted-foreground">Job {job.id.slice(0, 8)}</span>
				</div>
				{#if job.status === 'running'}
					<button
						type="button"
						class="flex items-center gap-1 rounded border px-2 py-1 text-xs text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
						onclick={() => trainingStore.cancelJob(job!.id)}
					>
						<Square class="h-3 w-3" />
						Cancel
					</button>
				{/if}
			</div>

			{#if job.error}
				<p
					role="alert"
					class="mb-3 rounded border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive"
				>
					{job.error}
				</p>
			{/if}

			{#if statusMessage}
				<div
					class="mb-3 flex items-center gap-2 rounded border border-blue-500/30 bg-blue-500/10 px-3 py-2 text-sm text-blue-400"
				>
					<Search class="h-4 w-4 shrink-0 animate-pulse" />
					{statusMessage}
				</div>
			{/if}

			<!-- Progress bar -->
			<div class="mb-2 h-2 w-full overflow-hidden rounded-full bg-muted">
				<div
					class="h-full rounded-full bg-primary transition-all duration-300"
					style="width: {progress}%"
				></div>
			</div>

			{#if metrics}
				<div class="grid grid-cols-2 gap-3 sm:grid-cols-4">
					<div>
						<p class="text-[10px] text-muted-foreground">Epoch</p>
						<p class="text-sm font-medium tabular-nums">
							{Math.min(metrics.current_epoch + 1, metrics.total_epochs)} / {metrics.total_epochs}
						</p>
					</div>
					<div>
						<p class="text-[10px] text-muted-foreground">Batch</p>
						<p class="text-sm font-medium tabular-nums">
							{metrics.current_batch} / {metrics.total_batches}
						</p>
					</div>
					<div>
						<p class="text-[10px] text-muted-foreground">Loss</p>
						<p class="text-sm font-medium tabular-nums">{metrics.loss.toFixed(4)}</p>
					</div>
					<div class="flex items-end gap-1">
						<div>
							<p class="text-[10px] text-muted-foreground">ETA</p>
							<p class="flex items-center gap-1 text-sm font-medium tabular-nums">
								<Clock class="h-3 w-3 text-muted-foreground" />
								{formatEta(metrics.eta_seconds)}
							</p>
						</div>
					</div>
				</div>

				<!-- Additional metrics -->
				<div class="mt-3 flex flex-wrap gap-3 border-t pt-3">
					{#if metrics.accuracy !== undefined}
						<div class="text-xs">
							<span class="text-muted-foreground">Accuracy:</span>
							<span class="font-medium tabular-nums">{(metrics.accuracy * 100).toFixed(1)}%</span>
						</div>
					{/if}
					<div class="text-xs">
						<span class="text-muted-foreground">LR:</span>
						<span class="font-medium tabular-nums"
							>{metrics.learning_rate > 0 ? metrics.learning_rate.toExponential(2) : '--'}</span
						>
					</div>
					{#if metrics.tokens_per_second}
						<div class="text-xs">
							<span class="text-muted-foreground">Speed:</span>
							<span class="font-medium tabular-nums"
								>{metrics.tokens_per_second.toFixed(0)} tok/s</span
							>
						</div>
					{/if}
					{#if metrics.eval_loss !== undefined}
						<div class="text-xs">
							<span class="text-muted-foreground">Eval Loss:</span>
							<span class="font-medium tabular-nums">{metrics.eval_loss.toFixed(4)}</span>
						</div>
					{/if}
					{#if metrics.gradient_norm !== undefined && metrics.gradient_norm > 0}
						<div class="text-xs">
							<span class="text-muted-foreground">Grad Norm:</span>
							<span class="font-medium tabular-nums">{metrics.gradient_norm.toFixed(4)}</span>
						</div>
					{/if}
				</div>
			{/if}

			{#if gpuStats && gpuStats.total > 0}
				<div class="mt-3 border-t pt-3">
					<div class="flex items-center gap-2 text-xs">
						<HardDrive class="h-3.5 w-3.5 text-muted-foreground" />
						<span class="text-muted-foreground">VRAM:</span>
						<div class="flex-1">
							<div class="h-1.5 w-full overflow-hidden rounded-full bg-muted">
								<div
									class="h-full rounded-full bg-blue-500 transition-all"
									style="width: {(gpuStats.used / gpuStats.total) * 100}%"
								></div>
							</div>
						</div>
						<span class="font-medium tabular-nums">
							{(gpuStats.used / 1073741824).toFixed(1)} / {(gpuStats.total / 1073741824).toFixed(1)}
							GB
						</span>
					</div>
				</div>
			{/if}
		</div>

		<!-- Loss chart -->
		<div class="rounded-lg border bg-card p-4">
			<h4 class="mb-2 text-sm font-medium">Loss</h4>
			<TrainingLossChart {dataPoints} />
		</div>

		{#if job.status === 'completed'}
			<div class="flex items-center gap-2 rounded-lg border bg-card p-3">
				{#if job.saved_path}
					<button
						type="button"
						class="flex items-center gap-1.5 rounded border px-3 py-1.5 text-sm hover:bg-accent"
						onclick={async () => {
							const blob = await TrainingService.downloadAdapter(job!.id);
							const url = URL.createObjectURL(blob);
							const a = document.createElement('a');
							a.href = url;
							a.download = job!.saved_path?.split('/').pop() ?? 'adapter.gguf';
							a.click();
							URL.revokeObjectURL(url);
						}}
					>
						<Download class="h-4 w-4" />
						Download Adapter
					</button>
				{/if}
				{#if job.params.use_lora}
					<button
						type="button"
						class="flex items-center gap-1.5 rounded border px-3 py-1.5 text-sm text-primary hover:bg-primary/10"
						onclick={async () => {
							await TrainingService.applyAdapter(job!.id);
							trainingStore.statusMessage = 'Adapter applied successfully';
						}}
					>
						<Zap class="h-4 w-4" />
						Apply Adapter
					</button>
				{/if}
			</div>
		{/if}
	</div>
{/if}
