<script lang="ts">
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import TrainingJobForm from './TrainingJobForm.svelte';
	import TrainingJobMonitor from './TrainingJobMonitor.svelte';
	import TrainingJobHistory from './TrainingJobHistory.svelte';
	import TrainingLogPanel from './TrainingLogPanel.svelte';
	import TrainingQueue from './TrainingQueue.svelte';
	import { trainingStore } from '$lib/stores/training.svelte';
	import { onMount } from 'svelte';

	let error = $derived(trainingStore.error);
	// P2-10: a server that answers no training questions is an empty page, not a
	// failed one. See TrainingService.listJobs for why the 400 happens at all.
	let unavailable = $derived(trainingStore.trainingUnavailable);
	let queuedJobs = $derived(trainingStore.queuedJobs);

	onMount(() => {
		trainingStore.fetchJobs();
	});
</script>

<div class="flex h-full">
	<div class="min-w-0 flex-1 overflow-y-auto">
		<ScrollArea class="h-full">
			<div class="mx-auto w-full max-w-5xl space-y-6 p-6">
				<!-- Header with sub-nav -->
				<div class="flex items-center justify-between">
					<div>
						<h2 class="text-2xl font-semibold">Training</h2>
						<p class="text-sm text-muted-foreground">
							Fine-tune models with LoRA or full parameter training
						</p>
					</div>
					<div class="flex gap-1 rounded-lg border p-0.5">
						<a
							href="#/training"
							class="rounded bg-primary/10 px-3 py-1 text-sm font-medium text-primary">Train</a
						>
						<a
							href="#/training/analysis"
							class="rounded px-3 py-1 text-sm text-muted-foreground hover:text-foreground"
							>Analysis</a
						>
					</div>
				</div>

				{#if error}
					<div
						class="rounded-lg border border-destructive/50 bg-destructive/10 p-4 text-sm text-destructive"
						data-testid="training-error"
					>
						{error}
					</div>
				{:else if unavailable}
					<!--
						P2-10. This used to be a red "Failed to list jobs: Bad
						Request" on a FIRST VISIT, which is the worst possible
						first impression and was not even true: nothing failed,
						the server simply has no training backend addressed. It
						is now a statement of fact with the reason attached.
					-->
					<div
						class="rounded-lg border bg-muted/20 p-4 text-sm text-muted-foreground"
						data-testid="training-unavailable"
					>
						This server is not answering training requests. Fine-tuning runs against a loaded chat
						model; select one from the model picker, or point this console at a server that has one
						loaded.
					</div>
				{/if}

				<a href="#/training/images" class="inline-block rounded-lg border px-4 py-3 font-medium"
					>Train an image LoRA →</a
				>
				<TrainingJobForm />
				<TrainingJobMonitor />
				<TrainingLogPanel />

				{#if queuedJobs.length > 0}
					<TrainingQueue />
				{/if}

				<TrainingJobHistory />
			</div>
		</ScrollArea>
	</div>
</div>
