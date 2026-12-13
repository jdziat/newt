<script lang="ts">
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import VideoGenerationForm from './VideoGenerationForm.svelte';
	import VideoGenerationResults from './VideoGenerationResults.svelte';
	import DiffusionModelSidebar from '$lib/components/app/diffusion/DiffusionModelSidebar.svelte';
	import {
		videoGenerations,
		videoProgress,
		videoError,
		isVideoGenerating
	} from '$lib/stores/video-generation.svelte';
	import ModelSidebarDrawer from '$lib/components/app/diffusion/ModelSidebarDrawer.svelte';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import { videoStore } from '$lib/stores/video-generation.svelte';
	import {
		continueRequest,
		framesToAddForSeconds,
		temporalCompressionFromValid
	} from '$lib/utils/video-continue';

	let generations = $derived(videoGenerations());
	let progress = $derived(videoProgress());
	let error = $derived(videoError());
	let generating = $derived(isVideoGenerating());
	// Phase 3 review, finding 10: the empty state must not return after a FAILED
	// render or during one ADOPTED from another tab. An error on screen, or a
	// render this page is watching but did not start, are both states in which
	// "Create your first video" is false.
	let suppressEmptyState = $derived(!!error || activityStore.activeGeneration?.type === 'video');

	// The continuation control. `lastRequest` is what the previous render ran
	// with; a continuation inherits its prompt, model, steps and fps, because
	// changing the model or the geometry is refused by the server.
	let continueSeconds = $state(5);
	let continuing = $state(false);
	let continueError = $state<string | null>(null);

	async function continueShot() {
		const previous = videoStore.lastRequest;
		if (!previous) return;
		continuing = true;
		continueError = null;
		try {
			const tc = temporalCompressionFromValid(videoStore.frameConstraint?.valid);
			const add = framesToAddForSeconds(continueSeconds, previous.fps ?? 24, tc);
			await videoStore.generate(continueRequest(previous, add));
			// The store surfaces the server's own refusal; showing it here keeps
			// the reason beside the control that caused it.
			if (videoStore.error) continueError = videoStore.error;
		} catch (e) {
			continueError = e instanceof Error ? e.message : String(e);
		} finally {
			continuing = false;
		}
	}

	// Whether there is anything to continue is the SERVER's answer, and it
	// survives a page load: a tail held from a render started in another tab is
	// still continuable here.
	$effect(() => {
		void videoStore.fetchCarryFrames();
	});
</script>

<!-- 390 px (P2-4). Same treatment as the image screen; see the note there. -->
<div class="flex h-full flex-col md:flex-row">
	<!-- Main content -->
	<div class="min-w-0 flex-1 overflow-y-auto">
		<ScrollArea class="h-full">
			<div class="mx-auto w-full max-w-7xl space-y-6 p-4 md:p-6">
				<!-- Header -->
				<div class="flex items-start justify-between gap-3">
					<div class="min-w-0">
						<h2 class="text-lg font-semibold sm:text-xl md:text-2xl">Video Generation</h2>
						<p class="text-sm text-muted-foreground">
							Generate videos from text prompts or source images
						</p>
					</div>
					<div class="shrink-0 md:hidden">
						<ModelSidebarDrawer mode="video" />
					</div>
				</div>

				{#if !diffusionModelsStore.loadedVideoModel && !diffusionModelsStore.modelLoading}
					<div class="rounded-lg border bg-muted/30 p-3 text-sm" data-testid="video-no-model">
						<p class="font-medium">No video model loaded</p>
						<p>
							You can prepare a video draft and attach source images before loading a video model.
							Choose a model in the model panel when you are ready to generate.
						</p>
						<a href="#/models" class="mt-1 inline-block font-medium underline">Browse models</a>
					</div>
				{/if}

				<!-- Form -->
				<VideoGenerationForm />

				<!-- Error -->
				{#if error}
					<div
						class="rounded-lg border border-destructive/50 bg-destructive/10 p-4 text-sm text-destructive"
					>
						{error}
					</div>
				{/if}

				<!-- CONTINUE THIS SHOT.
				     The server keeps the last LTX-2.5 render's overlap latents and
				     can start the next clip from them, which is a cut-free join
				     rather than two files concatenated, and the only way past the
				     2881-frame per-request ceiling. It is shown only when the
				     server says it holds a tail (`carry_frames`), because
				     `continue` answers 409 otherwise and a control that 409s is a
				     control that lies. -->
				{#if videoStore.canContinue && !generating}
					<div
						class="flex flex-wrap items-center gap-2 rounded-lg border bg-muted/40 p-3 text-sm"
						data-testid="video-continue-row"
					>
						<span class="text-muted-foreground">
							Continue this shot from its last {videoStore.carryFrames} frames
						</span>
						<label class="flex items-center gap-1 text-xs text-muted-foreground">
							add
							<input
								type="number"
								min="1"
								max="60"
								bind:value={continueSeconds}
								class="w-16 rounded border bg-background px-1 py-0.5 text-xs"
								data-testid="video-continue-seconds"
							/>
							s
						</label>
						<button
							type="button"
							class="rounded bg-primary px-2 py-1 text-xs text-primary-foreground disabled:opacity-50"
							onclick={continueShot}
							disabled={continuing || !videoStore.lastRequest}
							data-testid="video-continue-button"
						>
							{continuing ? 'Continuing…' : 'Continue'}
						</button>
						{#if continueError}
							<span role="alert" class="text-xs text-destructive">{continueError}</span>
						{/if}
					</div>
				{/if}

				<!-- Results -->
				<VideoGenerationResults
					{generations}
					{progress}
					isGenerating={generating}
					{suppressEmptyState}
				/>
			</div>
		</ScrollArea>
	</div>

	<!-- Model sidebar: the real one, from `md` up only. -->
	<div class="hidden md:flex">
		<DiffusionModelSidebar mode="video" />
	</div>
</div>
