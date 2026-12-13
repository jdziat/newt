<script lang="ts">
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import ImageGenerationForm from './ImageGenerationForm.svelte';
	import ImageGenerationProgress from './ImageGenerationProgress.svelte';
	import ImageGenerationResults from './ImageGenerationResults.svelte';
	import DiffusionModelSidebar from '$lib/components/app/diffusion/DiffusionModelSidebar.svelte';
	import {
		imageGenerations,
		imageProgress,
		imageError,
		isImageGenerating
	} from '$lib/stores/image-generation.svelte';
	import ModelSidebarDrawer from '$lib/components/app/diffusion/ModelSidebarDrawer.svelte';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';

	let generations = $derived(imageGenerations());
	let progress = $derived(imageProgress());
	let error = $derived(imageError());
	let generating = $derived(isImageGenerating());
	// Phase 3 review, finding 10: the empty state must not return after a FAILED
	// render or during one ADOPTED from another tab. An error on screen, or a
	// render this page is watching but did not start, are both states in which
	// "Create your first image" is false.
	let suppressEmptyState = $derived(!!error || activityStore.activeGeneration?.type === 'image');
</script>

<!--
	── 390 px (P2-4) ─────────────────────────────────────────────────────────
	`flex h-full` put a fixed 288 px sidebar beside the main column on EVERY
	viewport. At 390 px that left the prompt area roughly 40 px wide -- the
	audit measured the sidebar at ~70% of the screen. `flex-col` below the `md`
	breakpoint stacks them and the sidebar becomes a drawer behind a button, so
	the main column gets the full width; from `md` up nothing changes.
-->
<div class="flex h-full flex-col md:flex-row">
	<!-- Main content -->
	<div class="min-w-0 flex-1 overflow-y-auto">
		<ScrollArea class="h-full">
			<div class="mx-auto w-full max-w-7xl space-y-6 p-4 md:p-6">
				<!-- Header -->
				<div class="flex items-start justify-between gap-3">
					<div class="min-w-0">
						<!--
							`text-xl` at 390 px. "Image Generation" at text-2xl wrapped to
							one word per line beside the sidebar; it now fits on one.
						-->
						<h2 class="text-lg font-semibold sm:text-xl md:text-2xl">Image Generation</h2>
						<p class="text-sm text-muted-foreground">
							Generate images from text prompts using diffusion models
						</p>
					</div>
					<!-- The drawer trigger. Hidden from `md` up, where the sidebar is real. -->
					<div class="shrink-0 md:hidden">
						<ModelSidebarDrawer mode="image" />
					</div>
				</div>

				<a href="#/training/images" class="inline-block text-sm font-medium underline"
					>Train an image LoRA</a
				>
				{#if !diffusionModelsStore.loadedImageModel && !diffusionModelsStore.modelLoading}
					<div class="rounded-lg border bg-muted/30 p-3 text-sm" data-testid="image-no-model">
						<p class="font-medium">No image model loaded</p>
						<p>
							You can prepare a prompt or training dataset before loading an image model. Choose a
							model in the model panel when you are ready to generate.
						</p>
						<a href="#/models" class="mt-1 inline-block font-medium underline">Browse models</a>
					</div>
				{/if}

				<!-- Form -->
				<ImageGenerationForm />

				<!-- Error -->
				{#if error}
					<div
						class="rounded-lg border border-destructive/50 bg-destructive/10 p-4 text-sm text-destructive"
					>
						{error}
					</div>
				{/if}

				<!-- Progress -->
				<ImageGenerationProgress {progress} isGenerating={generating} />

				<!-- Results -->
				<ImageGenerationResults {generations} isGenerating={generating} {suppressEmptyState} />
			</div>
		</ScrollArea>
	</div>

	<!-- Model sidebar: the real one, from `md` up only. -->
	<div class="hidden md:flex">
		<DiffusionModelSidebar mode="image" />
	</div>
</div>
