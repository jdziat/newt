<script lang="ts">
	import { ChevronDown, ChevronRight } from '@lucide/svelte';
	import { trainingStore } from '$lib/stores/training.svelte';

	let expanded = $state(false);
	let autoScroll = $state(true);
	let logContainer: HTMLDivElement | undefined = $state();

	let logs = $derived(trainingStore.logMessages);

	$effect(() => {
		if (autoScroll && logContainer && logs.length > 0) {
			logContainer.scrollTop = logContainer.scrollHeight;
		}
	});

	function handleScroll() {
		if (!logContainer) return;
		const { scrollTop, scrollHeight, clientHeight } = logContainer;
		autoScroll = scrollHeight - scrollTop - clientHeight < 50;
	}

	function levelColor(level: string): string {
		switch (level) {
			case 'warn':
				return 'text-amber-400';
			case 'error':
				return 'text-red-400';
			default:
				return 'text-muted-foreground';
		}
	}

	function formatTime(ts: number): string {
		return new Date(ts * 1000).toLocaleTimeString();
	}
</script>

{#if logs.length > 0}
	<div class="rounded-lg border bg-card">
		<button
			type="button"
			class="flex w-full items-center gap-2 px-4 py-2 text-sm font-medium hover:bg-accent/50"
			onclick={() => (expanded = !expanded)}
		>
			{#if expanded}
				<ChevronDown class="h-4 w-4" />
			{:else}
				<ChevronRight class="h-4 w-4" />
			{/if}
			Training Log
			<span class="text-xs text-muted-foreground">({logs.length})</span>
		</button>

		{#if expanded}
			<div
				bind:this={logContainer}
				class="max-h-48 overflow-y-auto border-t px-4 py-2 font-mono text-xs"
				onscroll={handleScroll}
			>
				{#each logs as log}
					<div class="py-0.5 {levelColor(log.level)}">
						<span class="text-muted-foreground/60">{formatTime(log.timestamp)}</span>
						{' '}{log.message}
					</div>
				{/each}
			</div>

			{#if !autoScroll}
				<div class="border-t px-4 py-1 text-center">
					<button
						type="button"
						class="text-xs text-primary hover:underline"
						onclick={() => {
							autoScroll = true;
							if (logContainer) logContainer.scrollTop = logContainer.scrollHeight;
						}}
					>
						Resume auto-scroll
					</button>
				</div>
			{/if}
		{/if}
	</div>
{/if}
