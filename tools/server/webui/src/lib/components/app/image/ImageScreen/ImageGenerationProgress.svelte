<script lang="ts">
	import type { ImageSSEEvent } from '$lib/types';
	import GenerationEta from '$lib/components/app/generation/GenerationEta.svelte';

	/**
	 * ── THE CARD IS UP FROM THE CLICK, NOT FROM THE FIRST EVENT (P2-1) ────────
	 *
	 * `{#if progress}` alone meant this whole card -- bar, step counter, elapsed
	 * clock, ETA -- existed only once an SSE progress event had arrived. Two
	 * consequences, both of them the defect P2-1 was filed about:
	 *
	 *  1. The gap between pressing Generate and the first event showed nothing
	 *     at all, so the first seconds of every render looked like a dead click.
	 *  2. On a render that emits NO progress -- a stalled backend, a host with
	 *     preview/streaming quirks -- the card never appeared, which is the exact
	 *     "a slow render is indistinguishable from a hang" symptom.
	 *
	 * `isGenerating` comes from the store and is true the instant the request
	 * goes out. The elapsed clock inside runs off a local heartbeat, so it keeps
	 * moving through a silent stretch. The step counter and the bar still wait
	 * for real numbers, because those ARE claims about the render and an invented
	 * "Step 0/0" is the thing Phase 1 removed.
	 */
	let { progress, isGenerating = false }: { progress: ImageSSEEvent | null; isGenerating?: boolean } =
		$props();

	let lastPreview = $state<string | null>(null);

	$effect(() => {
		if (progress?.preview) {
			lastPreview = progress.preview;
		} else if (!progress) {
			lastPreview = null;
		}
	});

	let hasCounters = $derived(!!progress && progress.total_steps > 0);
	let pct = $derived(progress ? Math.min(1, Math.max(0, progress.progress)) : 0);
</script>

{#if progress || isGenerating}
	<div class="overflow-hidden rounded-xl border bg-card shadow-sm" data-testid="image-progress">
		{#if lastPreview}
			<div class="flex justify-center bg-black/5 p-4 dark:bg-white/5">
				<img
					src="data:image/png;base64,{lastPreview}"
					alt="Preview"
					class="max-h-[60vh] w-auto rounded-lg object-contain shadow-lg"
				/>
			</div>
		{/if}
		<div class="p-4">
			<div class="mb-2 flex items-center justify-between text-sm">
				<span class="font-medium">
					{#if hasCounters}
						<span data-testid="image-step-counter">
							Step {progress?.step} / {progress?.total_steps}
						</span>
					{:else}
						Starting…
					{/if}
				</span>
				<span class="tabular-nums text-muted-foreground">
					{#if hasCounters}
						{Math.round(pct * 100)}%
					{:else}
						<!-- Not "0%". Nothing has been reported yet; saying 0% is a claim. -->
						waiting for the first progress report…
					{/if}
				</span>
			</div>
			<div class="h-2.5 overflow-hidden rounded-full bg-muted">
				<div
					class="h-full rounded-full bg-primary transition-all duration-300 ease-out"
					class:animate-pulse={!hasCounters}
					style="width: {Math.max(hasCounters ? 0 : 8, pct * 100)}%"
				></div>
			</div>
			<!-- P2-1: elapsed and an honest ETA band. -->
			<div class="mt-2">
				<GenerationEta />
			</div>
		</div>
	</div>
{/if}
