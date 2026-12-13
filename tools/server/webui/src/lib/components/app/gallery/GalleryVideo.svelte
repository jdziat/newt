<script lang="ts">
	/**
	 * A clip from wherever it still exists: this browser's bytes, or the
	 * server's retained mp4 fetched on demand. The image side of the gallery has
	 * had this since the retention work; without it a video row rendered on any
	 * other machine was a placeholder while the server held the file.
	 */
	import type { StoredGeneration } from '$lib/types';
	import { videoSource } from '$lib/utils/gallery';
	import { loadVideoArtifact, videoArtifact } from '$lib/services/video-artifacts';
	import { videoThumbnailUrl } from '$lib/services/thumbnails';
	import LazyThumbnail from '$lib/components/app/misc/LazyThumbnail.svelte';

	let {
		generation,
		class: className = '',
		controls = false,
		autoplay = false,
		testId = 'gallery-video'
	}: {
		generation: StoredGeneration;
		class?: string;
		controls?: boolean;
		/** Play as soon as there are bytes: the reader asked for it by name. */
		autoplay?: boolean;
		testId?: string;
	} = $props();

	let remote = $state<string | null>(null);
	let error = $state<string | null>(null);

	let local = $derived(videoSource(generation));
	let src = $derived(local ?? remote);
	// A GRID CELL SHOWS A THUMBNAIL, NOT THE CLIP. Every cell used to download
	// its whole mp4 as a blob just to paint a first frame, so opening the
	// gallery pulled every retained clip. A cell (no controls, no autoplay)
	// with no local bytes now shows the server's cached thumbnail, fetched
	// when the cell nears the viewport; the clip loads only in the detail view.
	let preview = $derived(!local && !controls && !autoplay && videoArtifact(generation) ? videoThumbnailUrl(generation.id) : null);

	$effect(() => {
		const id = generation.id;
		remote = null;
		error = null;
		if (local || preview || !videoArtifact(generation)) return;
		const controller = new AbortController();
		let dispose: (() => void) | null = null;
		loadVideoArtifact(generation, controller.signal)
			.then((held) => {
				if (controller.signal.aborted || generation.id !== id) {
					held.dispose();
					return;
				}
				dispose = held.dispose;
				remote = held.url;
			})
			.catch((e) => {
				if (!controller.signal.aborted) error = e instanceof Error ? e.message : String(e);
			});
		return () => {
			controller.abort();
			dispose?.();
		};
	});
</script>

{#if preview}
	<LazyThumbnail src={preview} alt={generation.prompt || 'Generated video'} class={className} testId={testId} />
{:else if src}
	<!-- svelte-ignore a11y_media_has_caption -->
	<video
		data-testid={testId}
		src="{src}{controls ? '' : '#t=0.001'}"
		{controls}
		{autoplay}
		preload={autoplay ? 'auto' : 'metadata'}
		muted={!controls}
		playsinline
		class={className}
	></video>
{:else if error}
	<p class="px-2 text-center text-[10px] leading-tight text-muted-foreground">{error}</p>
{:else}
	<p class="px-2 text-center text-[10px] leading-tight text-muted-foreground">Loading the clip…</p>
{/if}
