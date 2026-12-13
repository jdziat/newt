<script lang="ts">
	import GalleryImage from '$lib/components/app/gallery/GalleryImage.svelte';
	import GalleryVideo from '$lib/components/app/gallery/GalleryVideo.svelte';
	import { imageArtifact } from '$lib/services/image-artifacts';
	import { videoArtifact } from '$lib/services/video-artifacts';
	import { Download, Trash2, ImageIcon, Film, ZoomIn } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import type { StoredGeneration } from '$lib/types';

	let {
		generation,
		ondelete,
		onview
	}: {
		generation: StoredGeneration;
		ondelete: (id: string) => void;
		onview: (generation: StoredGeneration) => void;
	} = $props();

	let thumbnail = $derived(
		generation.thumbnail ??
		generation.images?.[0] ??
		generation.frameData?.[0] ??
		''
	);

	function download() {
		if (generation.type === 'image' && generation.images?.[0]) {
			const link = document.createElement('a');
			link.href = `data:image/png;base64,${generation.images[0]}`;
			link.download = `${generation.prompt.slice(0, 30).replace(/[^a-zA-Z0-9]/g, '_')}.png`;
			link.click();
		} else if (generation.type === 'video' && generation.videoData) {
			const link = document.createElement('a');
			link.href = `data:video/mp4;base64,${generation.videoData}`;
			link.download = `${generation.prompt.slice(0, 30).replace(/[^a-zA-Z0-9]/g, '_')}.mp4`;
			link.click();
		}
	}
</script>

<div class="group relative h-20 w-20 shrink-0 cursor-pointer overflow-hidden rounded-lg border bg-muted/50 transition-all hover:ring-2 hover:ring-primary">
	{#if thumbnail}
		<button class="h-full w-full" onclick={() => onview(generation)}>
			<img
				src="data:image/png;base64,{thumbnail}"
				alt={generation.prompt}
				class="h-full w-full object-cover"
			/>
		</button>
	{:else if generation.type === 'image' && imageArtifact(generation)}
		<!-- THE SERVER HAS IT. This strip only ever drew local bytes, so a row
		     loaded from history was an icon even though the PNG was one fetch
		     away. Same component the gallery grid uses. -->
		<button class="h-full w-full" onclick={() => onview(generation)}>
			<GalleryImage {generation} lazy class="h-full w-full object-cover" />
		</button>
	{:else if generation.type === 'video' && videoArtifact(generation)}
		<button class="h-full w-full" onclick={() => onview(generation)}>
			<GalleryVideo {generation} class="h-full w-full bg-black object-cover" />
		</button>
	{:else}
		<button
			class="flex h-full w-full items-center justify-center"
			onclick={() => onview(generation)}
		>
			{#if generation.type === 'image'}
				<ImageIcon class="h-6 w-6 text-muted-foreground" />
			{:else}
				<Film class="h-6 w-6 text-muted-foreground" />
			{/if}
		</button>
	{/if}

	<!-- Type badge -->
	<div class="absolute left-1 top-1 rounded-sm bg-black/60 px-1 py-0.5 text-[9px] font-medium text-white">
		{generation.type === 'image' ? 'IMG' : 'VID'}
	</div>

	<!-- Hover actions -->
	<div class="absolute inset-0 flex items-center justify-center gap-1 bg-black/50 opacity-0 transition-opacity group-hover:opacity-100">
		<Button
			variant="ghost"
			size="sm"
			class="h-7 w-7 p-0 text-white hover:bg-white/20"
			onclick={(e: MouseEvent) => { e.stopPropagation(); onview(generation); }}
		>
			<ZoomIn class="h-3.5 w-3.5" />
		</Button>
		<Button
			variant="ghost"
			size="sm"
			class="h-7 w-7 p-0 text-white hover:bg-white/20"
			onclick={(e: MouseEvent) => { e.stopPropagation(); download(); }}
		>
			<Download class="h-3.5 w-3.5" />
		</Button>
		<Button
			variant="ghost"
			size="sm"
			class="h-7 w-7 p-0 text-white hover:bg-red-500/80"
			onclick={(e: MouseEvent) => { e.stopPropagation(); ondelete(generation.id); }}
		>
			<Trash2 class="h-3.5 w-3.5" />
		</Button>
	</div>
</div>
