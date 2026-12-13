<script lang="ts">
	import { Eye, Square, Download } from '@lucide/svelte';
	import { trainingStore } from '$lib/stores/training.svelte';
	import type { TrainingJob } from '$lib/types/training';

	let jobs = $derived(trainingStore.jobs);
	let activeJobId = $derived(trainingStore.activeJobId);

	function statusBadge(status: string): string {
		switch (status) {
			case 'running':
				return 'bg-blue-500/10 text-blue-500';
			case 'completed':
				return 'bg-green-500/10 text-green-500';
			case 'failed':
				return 'bg-red-500/10 text-red-500';
			case 'cancelled':
				return 'bg-yellow-500/10 text-yellow-500';
			default:
				return 'bg-muted text-muted-foreground';
		}
	}

	function formatDuration(job: TrainingJob): string {
		const start = job.started_at ?? job.created_at;
		const end = job.completed_at ?? Math.floor(Date.now() / 1000);
		const seconds = Math.round((end - start) / 1000);
		if (seconds < 60) return `${seconds}s`;
		if (seconds < 3600) return `${Math.round(seconds / 60)}m`;
		return `${Math.round(seconds / 3600)}h ${Math.round((seconds % 3600) / 60)}m`;
	}

	function handleView(job: TrainingJob) {
		if (job.status === 'running') {
			trainingStore.connectToJob(job.id);
		}
	}
</script>

{#if jobs.length > 0}
	<div class="rounded-lg border bg-card">
		<div class="border-b px-4 py-3">
			<h3 class="text-sm font-semibold">Job History</h3>
		</div>
		<div class="divide-y">
			{#each jobs as job (job.id)}
				<div
					class="flex items-center gap-3 px-4 py-2.5 {activeJobId === job.id
						? 'bg-primary/5'
						: ''}"
				>
					<span
						class="inline-flex rounded px-1.5 py-0.5 text-[10px] font-medium capitalize {statusBadge(
							job.status
						)}"
					>
						{job.status}
					</span>

					<div class="min-w-0 flex-1">
						<p class="truncate text-xs font-medium">
							{job.params.data_path?.split('/').pop() ?? 'Pasted text'}
						</p>
						<p class="text-[10px] text-muted-foreground">
							{job.params.epochs} epoch{job.params.epochs !== 1 ? 's' : ''}
							{job.params.use_lora ? `| LoRA r${job.params.lora_rank}` : '| Full FT'}
							| {formatDuration(job)}
							{#if job.metrics?.loss}
								| Loss: {job.metrics.loss.toFixed(4)}
							{/if}
						</p>
					</div>

					<div class="flex items-center gap-1">
						{#if job.status === 'running'}
							<button
								type="button"
								class="rounded p-1 text-muted-foreground hover:bg-accent hover:text-accent-foreground"
								onclick={() => handleView(job)}
								title="View"
							>
								<Eye class="h-3.5 w-3.5" />
							</button>
							<button
								type="button"
								class="rounded p-1 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
								onclick={() => trainingStore.cancelJob(job.id)}
								title="Cancel"
							>
								<Square class="h-3.5 w-3.5" />
							</button>
						{:else if job.saved_path}
							<button
								type="button"
								class="rounded p-1 text-muted-foreground hover:bg-accent hover:text-accent-foreground"
								title="Adapter: {job.saved_path}"
							>
								<Download class="h-3.5 w-3.5" />
							</button>
						{/if}
					</div>
				</div>
			{/each}
		</div>
	</div>
{/if}
