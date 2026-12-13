<script lang="ts">
	import { GripVertical, X, Trash2 } from '@lucide/svelte';
	import { trainingStore } from '$lib/stores/training.svelte';

	let queuedJobs = $derived(trainingStore.queuedJobs);
	let dragIdx = $state<number | null>(null);
	let dropIdx = $state<number | null>(null);

	function handleDragStart(e: DragEvent, idx: number) {
		dragIdx = idx;
		if (e.dataTransfer) {
			e.dataTransfer.effectAllowed = 'move';
			e.dataTransfer.setData('text/plain', String(idx));
		}
	}

	function handleDragOver(e: DragEvent, idx: number) {
		e.preventDefault();
		if (e.dataTransfer) e.dataTransfer.dropEffect = 'move';
		dropIdx = idx;
	}

	function handleDrop(e: DragEvent, targetIdx: number) {
		e.preventDefault();
		if (dragIdx === null || dragIdx === targetIdx) {
			dragIdx = null;
			dropIdx = null;
			return;
		}

		const ids = queuedJobs.map((j) => j.id);
		const [moved] = ids.splice(dragIdx, 1);
		ids.splice(targetIdx, 0, moved);
		trainingStore.reorderQueue(ids);

		dragIdx = null;
		dropIdx = null;
	}

	function handleDragEnd() {
		dragIdx = null;
		dropIdx = null;
	}

	function removeJob(jobId: string) {
		trainingStore.removeQueuedJob(jobId);
	}

	function clearQueue() {
		for (const job of queuedJobs) {
			trainingStore.removeQueuedJob(job.id);
		}
	}
</script>

{#if queuedJobs.length > 0}
	<div class="rounded-lg border bg-card">
		<div class="flex items-center justify-between border-b px-4 py-3">
			<h3 class="text-sm font-semibold">Queue ({queuedJobs.length})</h3>
			<button
				type="button"
				class="flex items-center gap-1 rounded px-2 py-1 text-xs text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
				onclick={clearQueue}
			>
				<Trash2 class="h-3 w-3" />
				Clear
			</button>
		</div>
		<div class="divide-y">
			{#each queuedJobs as job, i (job.id)}
				<div
					class="flex items-center gap-2 px-4 py-2 {dropIdx === i && dragIdx !== i
						? 'border-t-2 border-primary'
						: ''} {dragIdx === i ? 'opacity-40' : ''}"
					draggable="true"
					ondragstart={(e) => handleDragStart(e, i)}
					ondragover={(e) => handleDragOver(e, i)}
					ondrop={(e) => handleDrop(e, i)}
					ondragend={handleDragEnd}
					role="listitem"
				>
					<div class="cursor-grab text-muted-foreground active:cursor-grabbing">
						<GripVertical class="h-4 w-4" />
					</div>

					<div class="min-w-0 flex-1">
						<p class="truncate text-xs font-medium">
							{job.params.data_path?.split('/').pop() ?? 'Pasted text'}
						</p>
						<p class="text-[10px] text-muted-foreground">
							{job.params.epochs} epoch{job.params.epochs !== 1 ? 's' : ''}
							{job.params.use_lora ? `| LoRA r${job.params.lora_rank}` : '| Full FT'}
							{#if job.sweep_id}
								<span
									class="ml-1 inline-flex rounded bg-violet-500/10 px-1 text-[9px] text-violet-400"
									>sweep</span
								>
							{/if}
						</p>
					</div>

					<button
						type="button"
						class="shrink-0 rounded p-1 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
						onclick={() => removeJob(job.id)}
						title="Remove from queue"
					>
						<X class="h-3.5 w-3.5" />
					</button>
				</div>
			{/each}
		</div>
	</div>
{/if}
