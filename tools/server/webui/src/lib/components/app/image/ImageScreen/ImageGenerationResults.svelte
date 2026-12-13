<script lang="ts">
	import { Download, X, ZoomIn, ImagePlus, Sparkles, ChevronDown, ChevronUp } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import type { ImageGeneration } from '$lib/stores/image-generation.svelte';

	// ── RESULT-AS-STAGE, THE SUBTRACTIVE HALF (P2-2) ─────────────────────────
	//
	// Both reviewers hit this independently: the rectangle where the image is
	// about to appear was showing "Create your first image" and a set of shell
	// commands WHILE THE RENDER WAS AT 50%. The onboarding copy was rendered
	// against `generations.length === 0`, which is true for the entire duration
	// of a user's first render -- so the one moment the empty state was most
	// wrong was the one moment it was guaranteed to be on screen.
	//
	// `isGenerating` is now part of the condition. During and after a render the
	// result area contains no onboarding copy at all. (The CLI cards that used
	// to sit alongside it went in Phase 2, when this component was rewritten;
	// P2-3 is closed on this surface and `grep 'Recommended Models'` proves it.)
	//
	// This is only the SUBTRACTION. The additive half -- full-bleed presentation,
	// a metadata overlay, regenerate-with-tweaks -- is Phase 5 and depends on the
	// Library existing.
	let {
		generations,
		isGenerating = false,
		suppressEmptyState = false
	}: {
		generations: ImageGeneration[];
		isGenerating?: boolean;
		/**
		 * Phase 3 review, finding 10. `isGenerating` is false after a FAILED
		 * render and during one ADOPTED from another tab, and `generations` is
		 * empty in both -- so "Create your first image" came back on a surface
		 * that had just shown the user an error, and on one watching a live
		 * render it did not start. AC 2 says "during and after a render";
		 * neither of those is before one.
		 */
		suppressEmptyState?: boolean;
	} = $props();

	let lightboxImage = $state<string | null>(null);
	let lightboxPrompt = $state('');
	let expanded = $state<Record<string, boolean>>({});

	function downloadImage(base64: string, prompt: string) {
		const link = document.createElement('a');
		link.href = `data:image/png;base64,${base64}`;
		link.download = `${prompt.slice(0, 30).replace(/[^a-zA-Z0-9]/g, '_') || 'image'}.png`;
		link.click();
	}

	function openLightbox(image: string, prompt: string) {
		lightboxImage = image;
		lightboxPrompt = prompt;
	}
</script>

{#if generations.length > 0}
	<div class="space-y-8">
		{#each generations as generation (generation.id)}
			{@const revisedDiffers =
				!!generation.revised_prompt &&
				generation.revised_prompt.trim() !== generation.prompt.trim()}
			<div class="space-y-3">
				<!-- Generation header -->
				<div class="flex items-start justify-between gap-4">
					<div class="min-w-0">
						<p class="text-sm font-medium">{generation.prompt}</p>
						<p class="mt-0.5 text-xs text-muted-foreground">
							{generation.size} &middot; {generation.steps} steps &middot; CFG {generation.cfg_scale}
							{#if generation.sampler === 'euler_ancestral'}
								&middot; Euler Ancestral (eta {generation.eta}){/if}
						</p>
					</div>
				</div>

				<!-- What the server actually generated from (P1-3, image half) -->
				{#if revisedDiffers}
					<div class="rounded-lg border bg-muted/20 p-3" data-testid="image-enhancer-panel">
						<div class="flex items-start gap-2">
							<Sparkles class="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" />
							<div class="min-w-0 flex-1">
								<p class="text-xs text-muted-foreground">
									The server rewrote your prompt before generating.
								</p>
								<Button
									variant="ghost"
									size="sm"
									class="mt-1 h-6 gap-1 px-1 text-xs"
									aria-expanded={!!expanded[generation.id]}
									data-testid="image-revised-prompt-toggle"
									onclick={() =>
										(expanded = { ...expanded, [generation.id]: !expanded[generation.id] })}
								>
									{expanded[generation.id] ? 'Hide' : 'Show'} what was generated from
									{#if expanded[generation.id]}
										<ChevronUp class="h-3 w-3" />
									{:else}
										<ChevronDown class="h-3 w-3" />
									{/if}
								</Button>
								{#if expanded[generation.id]}
									<p
										data-testid="image-revised-prompt"
										class="mt-1 rounded border bg-background/60 p-2 text-xs whitespace-pre-wrap text-foreground"
									>
										{generation.revised_prompt}
									</p>
								{/if}
							</div>
						</div>
					</div>
				{/if}

				<!-- Image grid - responsive columns based on image count -->
				<div
					class="grid gap-4 {generation.images.length === 1
						? 'max-w-3xl grid-cols-1'
						: generation.images.length === 2
							? 'grid-cols-1 sm:grid-cols-2'
							: 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-3'}"
				>
					{#each generation.images as image, i}
						<figure
							class="overflow-hidden rounded-xl border bg-black/5 shadow-sm transition-shadow hover:shadow-md dark:bg-white/5"
						>
							<img
								src="data:image/png;base64,{image}"
								alt="{generation.prompt} #{i + 1}"
								class="w-full object-contain"
							/>
							<!--
								── SAVE IS A REAL TOOLBAR, NOT A HOVER OVERLAY (P1-6) ──────

								This used to be `opacity-0 group-hover:opacity-100` over the
								image. Three things were wrong with that, and under P0-5 it
								was the ONLY way to keep a three-minute render:

								  1. There is no hover on touch, so on a tablet or phone the
								     control did not exist at all.
								  2. Tab-focusing it left it invisible -- a keyboard user
								     could reach a button they could not see.
								  3. Neither button had an accessible name; an icon inside a
								     button is not a label.

								Always visible, in normal flow beneath the image, each with
								an aria-label naming the image it acts on. Nothing is
								hidden behind a pointer capability.
							-->
							<figcaption
								class="flex items-center justify-between gap-2 border-t bg-card/60 px-3 py-2"
							>
								<span class="truncate text-xs text-muted-foreground">
									Image {i + 1} of {generation.images.length}
								</span>
								<span class="flex shrink-0 gap-1">
									<Button
										variant="ghost"
										size="sm"
										class="h-8 gap-1.5 px-2 text-xs"
										data-testid="image-zoom"
										aria-label="View image {i + 1} full size"
										onclick={() => openLightbox(image, generation.prompt)}
									>
										<ZoomIn class="h-4 w-4" />
										<span class="hidden sm:inline">View</span>
									</Button>
									<Button
										variant="secondary"
										size="sm"
										class="h-8 gap-1.5 px-2 text-xs"
										data-testid="image-download"
										aria-label="Download image {i + 1} as PNG"
										onclick={() => downloadImage(image, generation.prompt)}
									>
										<Download class="h-4 w-4" />
										<span class="hidden sm:inline">Save</span>
									</Button>
								</span>
							</figcaption>
						</figure>
					{/each}
				</div>
			</div>
		{/each}
	</div>
{:else if !isGenerating && !suppressEmptyState}
	<!-- Empty state -- ONLY when nothing is rendering. See P2-2 above. -->
	<div
		class="flex flex-col items-center justify-center rounded-xl border border-dashed bg-muted/20 py-20"
		data-testid="image-empty-state"
	>
		<div class="mx-auto mb-6 flex h-20 w-20 items-center justify-center rounded-2xl bg-primary/10">
			<ImagePlus class="h-10 w-10 text-primary" />
		</div>
		<h3 class="mb-2 text-lg font-semibold">Create your first image</h3>
		<p class="mb-6 max-w-md text-center text-sm text-muted-foreground">
			Enter a prompt above and click Generate. Use Ctrl+Enter as a shortcut.
		</p>
	</div>
{/if}

<!--
	Lightbox. The outer element is a real <dialog>-shaped overlay rather than a
	<button> wrapping the whole viewport: a button containing other buttons is
	invalid, and it was what made the close and download controls inside it
	unreachable in the accessibility tree.
-->
{#if lightboxImage}
	<div
		class="fixed inset-0 z-50 flex items-center justify-center bg-black/90 p-8 backdrop-blur-sm"
		role="dialog"
		aria-modal="true"
		aria-label="Full size image"
		tabindex="-1"
		onkeydown={(e) => e.key === 'Escape' && (lightboxImage = null)}
	>
		<!-- svelte-ignore a11y_click_events_have_key_events -->
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div class="absolute inset-0" onclick={() => (lightboxImage = null)}></div>
		<div class="absolute top-4 right-4 z-10 flex gap-2">
			<Button
				variant="ghost"
				size="sm"
				class="h-10 w-10 rounded-full p-0 text-white/80 hover:bg-white/10 hover:text-white"
				aria-label="Download this image as PNG"
				onclick={() => downloadImage(lightboxImage!, lightboxPrompt)}
			>
				<Download class="h-5 w-5" />
			</Button>
			<Button
				variant="ghost"
				size="sm"
				class="h-10 w-10 rounded-full p-0 text-white/80 hover:bg-white/10 hover:text-white"
				aria-label="Close full size view"
				onclick={() => (lightboxImage = null)}
			>
				<X class="h-5 w-5" />
			</Button>
		</div>
		{#if lightboxPrompt}
			<div class="absolute right-4 bottom-4 left-4 z-10 text-center">
				<p
					class="mx-auto max-w-2xl rounded-lg bg-black/50 px-4 py-2 text-sm text-white/80 backdrop-blur"
				>
					{lightboxPrompt}
				</p>
			</div>
		{/if}
		<img
			src="data:image/png;base64,{lightboxImage}"
			alt="Full size"
			class="pointer-events-none relative max-h-[90vh] max-w-[90vw] rounded-lg object-contain shadow-2xl"
		/>
	</div>
{/if}
