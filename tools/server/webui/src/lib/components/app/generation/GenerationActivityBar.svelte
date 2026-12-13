<script lang="ts">
	import { ChevronUp, ChevronDown, X, Square, ImageIcon, Film, History } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import GenerationGallery from './GenerationGallery.svelte';
	import GenerationEta from './GenerationEta.svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import { imageStore } from '$lib/stores/image-generation.svelte';
	import { videoStore } from '$lib/stores/video-generation.svelte';

	let active = $derived(activityStore.activeGeneration);
	let isExpanded = $derived(activityStore.isExpanded);
	let isVisible = $derived(activityStore.isBarVisible);
	let hasGenerations = $derived(activityStore.recentGenerations.length > 0);

	let shouldShow = $derived(isVisible || active !== null);

	/**
	 * THE BAR PUBLISHES ITS OWN HEIGHT; THE SHELL READS IT.
	 *
	 * This bar is fixed to the bottom edge across the full width, so it sits on
	 * top of whatever the app shell has down there -- most visibly the app rail's
	 * Settings button, which is the last control in the rail footer. Rather than
	 * hardcoding a clearance somewhere else (which would be wrong the moment the
	 * bar is expanded, and would leave a permanent gap when it is absent), the
	 * bar measures itself into `--activity-bar-height` and `[data-app-shell]` in
	 * app.css pads by exactly that. Off screen, the value is 0px.
	 */
	let barHeight = $state(0);

	$effect(() => {
		const reserved = shouldShow ? barHeight : 0;
		document.documentElement.style.setProperty('--activity-bar-height', `${reserved}px`);
	});

	// Unmounting must not leave the shell padded for a bar that is gone.
	$effect(() => () => document.documentElement.style.setProperty('--activity-bar-height', '0px'));

	function handleCancel() {
		activityStore.cancelActive();
		if (active?.type === 'image') {
			imageStore.cancelGeneration();
		} else if (active?.type === 'video') {
			videoStore.cancelGeneration();
		}
	}

	// `formatEta` DELETED with its only call site (Phase 3 review, finding 3).
	// It formatted the server's hardcoded `remaining_work * 2.0f` as a single
	// precise figure; keeping a helper that exists only to make a constant look
	// like a measurement is how it comes back.
</script>

{#if shouldShow}
	<!--
		`bottom-14` below the `md` breakpoint clears AppRailMobile, which is the
		mobile bottom nav -- `fixed inset-x-0 bottom-0 z-50 h-14 md:hidden`, the
		same z-index as this bar and rendered before it, so a bar at `bottom-0`
		covered it outright. On a phone that nav's "More" sheet is the ONLY way to
		reach Settings.
	-->
	<div
		bind:clientHeight={barHeight}
		data-testid="generation-activity-bar"
		class="fixed inset-x-0 bottom-14 z-50 border-t bg-card/95 shadow-lg backdrop-blur-sm transition-all md:bottom-0"
	>
		<!-- Minimized bar -->
		<div class="flex items-center gap-3 px-4 py-2">
			{#if active}
				<!-- Active generation indicator -->
				<div class="flex items-center gap-2">
					{#if active.type === 'image'}
						<ImageIcon class="h-4 w-4 text-primary" />
					{:else}
						<Film class="h-4 w-4 text-primary" />
					{/if}
					<span class="max-w-[200px] truncate text-xs font-medium">
						{active.prompt}
					</span>
				</div>

				<!-- Progress bar -->
				<div class="flex min-w-[120px] flex-1 items-center gap-2">
					<div class="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
						<div
							class="h-full rounded-full bg-primary transition-all duration-300 ease-out"
							style="width: {active.progress * 100}%"
						></div>
					</div>
					<span class="shrink-0 text-xs text-muted-foreground tabular-nums">
						{Math.round(active.progress * 100)}%
					</span>
				</div>

				<!-- Step counter -->
				<span class="shrink-0 text-xs text-muted-foreground">
					Step {active.step}/{active.totalSteps}
				</span>

				<!--
					── ETA: THE HONEST BAND, NOT THE SERVER'S CONSTANT ─────────
					Phase 3 review, finding 3. This used to render `active.eta`
					-- `remaining_work * 2.0f` straight from
					/v1/videos/status -- through `formatEta` as a single precise
					"~Nm Ss". This bar is mounted globally, so during a video
					render the user saw the honest band on the page AND, beside
					it, an unlabelled precise figure derived from a hardcoded
					two-seconds-per-step constant nobody measured. Phase 3's own
					claim that the server value is "deliberately not used" was
					true of the estimator and false of the screen.
					`GenerationEta` is the same component the surfaces use, so
					there is one ETA in the product and it is the honest one.
				-->
				<div class="shrink-0">
					<GenerationEta />
				</div>

				<!-- Preview thumbnail -->
				{#if active.preview}
					<img
						src="data:image/png;base64,{active.preview}"
						alt="Preview"
						class="h-8 w-8 shrink-0 rounded object-cover"
					/>
				{/if}

				<!--
					P3-3, the other half. This cancel was an unnamed 28px icon button
					sitting beside an expand toggle with the same variant, the same
					size and the same colour -- two controls with very different
					consequences rendered identically, and neither with an accessible
					name. It keeps its modest weight (the form's Cancel is the loud
					one, and P3-3 is about that being TOO loud) but it now says what
					it is, in text, and is reachable by name.
				-->
				<Button
					variant="ghost"
					size="sm"
					aria-label="Cancel generation"
					data-testid="activity-cancel"
					class="h-7 shrink-0 gap-1 px-2 text-muted-foreground hover:text-destructive"
					onclick={handleCancel}
				>
					<Square class="h-3.5 w-3.5" />
					<span class="text-xs">Cancel</span>
				</Button>
			{:else if hasGenerations}
				<!-- No active generation, show history summary -->
				<div class="flex items-center gap-2">
					<History class="h-4 w-4 text-muted-foreground" />
					<span class="text-xs text-muted-foreground">
						{activityStore.recentGenerations.length} generation{activityStore.recentGenerations
							.length !== 1
							? 's'
							: ''}
					</span>
				</div>
				<div class="flex-1"></div>
			{/if}

			<!-- Expand/collapse toggle -->
			<Button
				variant="ghost"
				size="sm"
				aria-label={activityStore.isExpanded
					? 'Collapse activity details'
					: 'Expand activity details'}
				class="h-7 w-7 shrink-0 p-0 text-muted-foreground"
				onclick={() => activityStore.toggleExpanded()}
			>
				{#if isExpanded}
					<ChevronDown class="h-4 w-4" />
				{:else}
					<ChevronUp class="h-4 w-4" />
				{/if}
			</Button>

			<!-- Close bar (when no active generation) -->
			{#if !active}
				<Button
					variant="ghost"
					size="sm"
					class="h-7 w-7 shrink-0 p-0 text-muted-foreground"
					onclick={() => activityStore.hideBar()}
				>
					<X class="h-4 w-4" />
				</Button>
			{/if}
		</div>

		<!-- Expanded gallery -->
		{#if isExpanded}
			<div class="max-h-[40vh] overflow-y-auto">
				<GenerationGallery />
			</div>
		{/if}
	</div>
{/if}
