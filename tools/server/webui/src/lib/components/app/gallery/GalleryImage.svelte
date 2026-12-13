<script lang="ts">
	import type { StoredGeneration } from '$lib/types';
	import { imageArtifact, loadImageArtifact, artifactMessage } from '$lib/services/image-artifacts';
	import { imageThumbnailUrl } from '$lib/services/thumbnails';
	import LazyThumbnail from '$lib/components/app/misc/LazyThumbnail.svelte';

	let {
		generation,
		index = 0,
		lazy = false,
		class: className = '',
		testId,
		source = $bindable<string | null>(null)
	}: {
		generation: StoredGeneration;
		index?: number;
		lazy?: boolean;
		class?: string;
		testId?: string;
		source?: string | null;
	} = $props();
	let host = $state<HTMLDivElement>();
	let visible = $state(false);
	let error = $state('');
	let loading = $state(false);
	let localBytes = $derived(
		generation.images?.[index] || (index === 0 ? generation.thumbnail : undefined)
	);
	let displayedSource = $derived(localBytes ? `data:image/png;base64,${localBytes}` : source);
	// A lazy (grid) tile with no local bytes shows the server's cached
	// thumbnail rather than downloading the full PNG; the full image is
	// fetched only where it is displayed large (not lazy).
	let preview = $derived(lazy && !localBytes && imageArtifact(generation, index) ? imageThumbnailUrl(generation.id, index) : null);

	$effect(() => {
		if (!lazy) {
			visible = true;
			return;
		}
		if (!host) return;
		visible = false;
		const observer = new IntersectionObserver(([entry]) => {
			visible = entry.isIntersecting;
		});
		observer.observe(host);
		return () => observer.disconnect();
	});

	$effect(() => {
		const record = generation;
		const selectedIndex = index;
		const local =
			record.images?.[selectedIndex] || (selectedIndex === 0 ? record.thumbnail : undefined);
		source = local ? `data:image/png;base64,${local}` : null;
		error = '';
		loading = false;
		if (local || preview || !visible || !imageArtifact(record, selectedIndex)) return;
		const controller = new AbortController();
		let owned: { dispose: () => void } | undefined;
		loading = true;
		void loadImageArtifact(record, selectedIndex, controller.signal)
			.then((image) => {
				if (controller.signal.aborted) {
					image.dispose();
					return;
				}
				owned = image;
				source = image.url;
				loading = false;
			})
			.catch((cause: unknown) => {
				if (!controller.signal.aborted) {
					error = cause instanceof Error ? cause.message : 'Unable to load the retained image.';
					loading = false;
				}
			});
		return () => {
			controller.abort();
			owned?.dispose();
		};
	});
</script>

<div bind:this={host} class="flex h-full w-full items-center justify-center">
	{#if preview}
		<LazyThumbnail src={preview} alt={generation.prompt || 'Generated image'} class={className} testId={testId} />
	{:else if displayedSource && !error}
		<img
			src={displayedSource}
			alt={generation.prompt || 'Generated image'}
			loading={lazy ? 'lazy' : 'eager'}
			decoding="async"
			class={className}
			data-testid={testId}
			onerror={() => {
				error = 'The retained image could not be decoded.';
				source = null;
			}}
		/>
	{:else}
		<p
			class="px-3 py-6 text-center text-xs text-muted-foreground"
			data-testid="gallery-image-state"
			role={error ? 'alert' : undefined}
		>
			{error ||
				(loading
					? 'Loading retained image…'
					: imageArtifact(generation, index)
						? 'Image preview loads when visible.'
						: artifactMessage(generation))}
		</p>
	{/if}
</div>
