<script lang="ts">
	/**
	 * The full record of one generation: the artifact if this browser still has
	 * it, and every setting that produced it.
	 *
	 * P2-11 / the additive half of result-as-stage. The "Reuse settings" action
	 * lives here rather than on the grid cell because reusing a seed is a
	 * deliberate act taken after reading what the settings were.
	 */
	import { Repeat2, Download, X } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import type { StoredGeneration } from '$lib/types';
	import GalleryImage from './GalleryImage.svelte';
	import GalleryVideo from './GalleryVideo.svelte';
	import LabelEditor from '$lib/components/app/misc/LabelEditor.svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import { artifactMessage } from '$lib/services/image-artifacts';
	import { loadVideoArtifact, videoArtifact } from '$lib/services/video-artifacts';
	import {
		generationMetadata,
		hasArtifact,
		thumbnailSource,
		videoSource
	} from '$lib/utils/gallery';

	let {
		generation,
		onclose,
		onreuse,
		autoplay = false,
		/**
		 * The sheet already renders its own X (top-4 right-4). When this panel
		 * mounts inside one, this header's X would sit a few pixels away from
		 * it -- the doubled, skewed pair seen in the gallery's narrow layout --
		 * so the caller suppresses it there. The aside at md and above keeps it.
		 */
		hideClose = false
	}: {
		generation: StoredGeneration;
		onclose: () => void;
		onreuse: (generation: StoredGeneration) => void;
		/** Start the clip immediately: the reader pressed play on the grid cell. */
		autoplay?: boolean;
		hideClose?: boolean;
	} = $props();

	let imageSource = $state<string | null>(null);
	let lightboxOpen = $state(false);

	let imageIndex = $state(0);
	let imageCount = $derived(
		Math.max(generation.images?.length ?? 0, generation.artifacts?.length ?? 0)
	);
	$effect(() => {
		generation.id;
		imageIndex = 0;
		imageSource = null;
	});
	let rows = $derived(generationMetadata(generation));
	let artifact = $derived(hasArtifact(generation));
	let poster = $derived(thumbnailSource(generation));
	// THE CLIP, FROM WHEREVER IT STILL EXISTS.
	//
	// `videoSource` is the base64 this browser is holding; `retainedVideoSrc` is
	// the same clip fetched back from the server when it is not. Without the
	// second, a gallery row opened on any other machine had nothing to play.
	let retainedVideoSrc = $state<string | null>(null);
	let retainedVideoError = $state<string | null>(null);
	let videoSrc = $derived(videoSource(generation) ?? retainedVideoSrc);

	$effect(() => {
		const id = generation.id;
		retainedVideoSrc = null;
		retainedVideoError = null;
		if (generation.type !== 'video' || videoSource(generation)) return;
		if (!videoArtifact(generation)) return;
		const controller = new AbortController();
		let dispose: (() => void) | null = null;
		loadVideoArtifact(generation, controller.signal)
			.then((held) => {
				if (controller.signal.aborted || generation.id !== id) {
					held.dispose();
					return;
				}
				dispose = held.dispose;
				retainedVideoSrc = held.url;
			})
			.catch((e) => {
				if (!controller.signal.aborted) {
					retainedVideoError = e instanceof Error ? e.message : String(e);
				}
			});
		return () => {
			controller.abort();
			dispose?.();
		};
	});

	function download() {
		if (generation.type === 'image' && imageSource) {
			const link = document.createElement('a');
			link.href = imageSource;
			link.download = `${generation.id}-${imageIndex}.png`;
			link.click();
		} else if (videoSrc) {
			const link = document.createElement('a');
			link.href = videoSrc;
			link.download = `${generation.id}.mp4`;
			link.click();
		}
	}
</script>

<div
	class="flex h-full flex-col gap-3 overflow-y-auto border-l bg-card p-4"
	data-testid="gallery-detail"
	role="region"
	aria-label="Generation detail"
>
	<div class="flex items-start justify-between gap-2">
		<h2 class="text-sm font-semibold">Generation detail</h2>
		{#if !hideClose}
			<Button
				variant="ghost"
				size="sm"
				class="h-7 w-7 p-0"
				aria-label="Close detail"
				onclick={onclose}
			>
				<X class="h-4 w-4" />
			</Button>
		{/if}
	</div>

	<!-- FULL SIZE IS A CLICK AWAY. The panel preview is capped at max-h-72 so the
	     settings below it stay on screen, which makes it useless for looking at
	     what was actually rendered. The lightbox shows the artifact at its own
	     size, and plays a clip with controls. -->
		<!-- LABELS, WHERE THE RENDER IS. The prompt is how a picture is found by
	     accident; a label is how it is found on purpose. -->
	<div class="mb-3">
		<p class="mb-1 text-[11px] text-muted-foreground">Labels</p>
		<LabelEditor
			labels={generation.labels ?? []}
			onChange={(next) => activityStore.setLabels(generation.id, next)}
		/>
	</div>

	<div class="overflow-hidden rounded-lg border bg-muted/40">
		{#if videoSrc}
			<GalleryVideo
				{generation}
				controls
				{autoplay}
				testId="gallery-detail-video"
				class="max-h-[55vh] w-full bg-black object-contain"
			/>
		{:else if generation.type === 'image'}
			<button
				type="button"
				class="block w-full cursor-zoom-in"
				aria-label="View at full size"
				data-testid="gallery-detail-zoom"
				onclick={() => (lightboxOpen = true)}
			>
			<GalleryImage
				{generation}
				index={imageIndex}
				bind:source={imageSource}
				class="max-h-[55vh] w-full object-contain"
				testId="gallery-detail-image"
			/>
			</button>
		{:else if poster}
			<img
				data-testid="gallery-detail-image"
				src={poster}
				alt={generation.prompt || 'Generated image'}
				loading="lazy"
				class="max-h-[55vh] w-full object-contain"
			/>
		{:else if generation.type === 'video' && retainedVideoError}
			<p
				data-testid="gallery-detail-video-error"
				class="px-3 py-6 text-center text-xs text-muted-foreground"
			>
				{retainedVideoError}
			</p>
		{:else if generation.type === 'video' && videoArtifact(generation)}
			<p class="px-3 py-6 text-center text-xs text-muted-foreground">Loading the clip…</p>
		{:else}
			<!--
				NOT A BROKEN IMAGE AND NOT A SPINNER. The server records that this
				generation happened but never stored the bytes, so there is nothing
				that will ever load here. Saying so is the honest state.
			-->
			<p
				data-testid="gallery-detail-no-artifact"
				class="px-3 py-6 text-center text-xs text-muted-foreground"
			>
				{artifactMessage(generation)}
			</p>
		{/if}
	</div>

	{#if generation.type === 'image' && imageCount > 1}
		<label class="text-xs"
			>Image
			<select bind:value={imageIndex} aria-label="Image in generation">
				{#each Array.from({ length: imageCount }, (_, i) => i) as i}<option value={i}
						>{i + 1} of {imageCount}</option
					>{/each}
			</select>
		</label>
	{/if}
	<div class="flex flex-wrap gap-2">
		<Button size="sm" onclick={() => onreuse(generation)} data-testid="gallery-reuse">
			<Repeat2 class="mr-1 h-4 w-4" />
			Reuse settings
		</Button>
		{#if artifact}
			<Button
				disabled={generation.type === 'image' ? !imageSource : !videoSrc}
				variant="outline"
				size="sm"
				onclick={download}
				data-testid="gallery-detail-download"
			>
				<Download class="mr-1 h-4 w-4" />
				Download
			</Button>
		{/if}
	</div>

	<!-- THE SETTINGS ARE REFERENCE, NOT THE SUBJECT.
	     Twenty-odd rows of metadata pushed the picture into an 18rem strip and
	     then filled the rest of the panel, so opening a render showed mostly
	     numbers about it. They are a disclosure now, shut by default, and the
	     artifact's cap scales with the viewport. -->
	<details class="text-xs" data-testid="gallery-detail-settings">
		<summary class="cursor-pointer select-none py-1 text-muted-foreground hover:text-foreground">
			Settings ({rows.length})
		</summary>
		<dl class="mt-1 grid gap-1">
			{#each rows as row (row.label)}
				<div class="grid grid-cols-[7rem_1fr] gap-2 border-b py-1 last:border-b-0">
					<dt class="text-muted-foreground">{row.label}</dt>
					<dd class={row.absent ? 'break-words text-muted-foreground/70' : 'break-words'}>
						{row.value}
						{#if row.absent && row.note}
							<span class="block text-[11px] text-muted-foreground/70 italic">{row.note}</span>
						{/if}
					</dd>
				</div>
			{/each}
		</dl>
	</details>
</div>

<!-- THE FULL-SIZE VIEW. Rendered outside the panel so it is not clipped by the
     panel's own overflow, closed by click or Escape, and it shows the artifact
     at its natural size rather than scaled into a card. -->
{#if lightboxOpen}
	<div
		class="fixed inset-0 z-[120] flex items-center justify-center bg-black/90 p-6 backdrop-blur-sm"
		role="button"
		tabindex="0"
		data-testid="gallery-lightbox"
		onclick={() => (lightboxOpen = false)}
		onkeydown={(e: KeyboardEvent) => {
			if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') lightboxOpen = false;
		}}
	>
		{#if imageSource}
			<img
				src={imageSource}
				alt={generation.prompt || 'Generated image'}
				data-testid="gallery-lightbox-image"
				class="max-h-[92vh] max-w-[95vw] object-contain"
			/>
		{/if}
	</div>
{/if}
