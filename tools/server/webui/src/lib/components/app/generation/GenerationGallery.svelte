<script lang="ts">
	import GalleryImage from '$lib/components/app/gallery/GalleryImage.svelte';
	import GalleryVideo from '$lib/components/app/gallery/GalleryVideo.svelte';
	import { imageArtifact } from '$lib/services/image-artifacts';
	import { videoArtifact } from '$lib/services/video-artifacts';
	import { X, Download, Trash2 } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import GenerationThumbnail from './GenerationThumbnail.svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import type { StoredGeneration } from '$lib/types';

	let lightboxGeneration = $state<StoredGeneration | null>(null);

	function handleView(generation: StoredGeneration) {
		lightboxGeneration = generation;
	}

	function handleDelete(id: string) {
		activityStore.deleteGeneration(id);
		if (lightboxGeneration?.id === id) {
			lightboxGeneration = null;
		}
	}

	function downloadLightbox() {
		if (!lightboxGeneration) return;
		const link = document.createElement('a');
		if (lightboxGeneration.type === 'image' && lightboxGeneration.images?.[0]) {
			link.href = `data:image/png;base64,${lightboxGeneration.images[0]}`;
			link.download = `${lightboxGeneration.prompt.slice(0, 30).replace(/[^a-zA-Z0-9]/g, '_')}.png`;
		} else if (lightboxGeneration.type === 'video' && lightboxGeneration.videoData) {
			link.href = `data:video/mp4;base64,${lightboxGeneration.videoData}`;
			link.download = `${lightboxGeneration.prompt.slice(0, 30).replace(/[^a-zA-Z0-9]/g, '_')}.mp4`;
		}
		link.click();
	}

	function createVideoBlobUrl(base64: string): string {
		const binary = atob(base64);
		const bytes = new Uint8Array(binary.length);
		for (let i = 0; i < binary.length; i++) {
			bytes[i] = binary.charCodeAt(i);
		}
		const blob = new Blob([bytes], { type: 'video/mp4' });
		return URL.createObjectURL(blob);
	}

	let generations = $derived(activityStore.recentGenerations);
</script>

<div class="border-t bg-card/95 backdrop-blur-sm">
	<div class="flex items-center justify-between px-4 py-2">
		<span class="text-xs font-medium text-muted-foreground">
			{generations.length} generation{generations.length !== 1 ? 's' : ''}
		</span>
		{#if generations.length > 0}
			<Button
				variant="ghost"
				size="sm"
				class="h-6 text-xs text-muted-foreground hover:text-destructive"
				onclick={() => activityStore.clearAll()}
			>
				Clear all
			</Button>
		{/if}
	</div>

	{#if generations.length > 0}
		<div class="flex gap-2 overflow-x-auto px-4 pb-3">
			{#each generations as gen (gen.id)}
				<GenerationThumbnail
					generation={gen}
					ondelete={handleDelete}
					onview={handleView}
				/>
			{/each}
		</div>
	{:else}
		<div class="flex items-center justify-center py-6 text-xs text-muted-foreground">
			No generations yet
		</div>
	{/if}
</div>

<!-- Lightbox -->
{#if lightboxGeneration}
	<button
		class="fixed inset-0 z-[100] flex items-center justify-center bg-black/90 p-8 backdrop-blur-sm"
		onclick={() => (lightboxGeneration = null)}
		onkeydown={(e) => e.key === 'Escape' && (lightboxGeneration = null)}
	>
		<div class="absolute right-4 top-4 flex gap-2">
			<Button
				variant="ghost"
				size="sm"
				class="h-10 w-10 rounded-full p-0 text-white/80 hover:bg-white/10 hover:text-white"
				onclick={(e: MouseEvent) => { e.stopPropagation(); downloadLightbox(); }}
			>
				<Download class="h-5 w-5" />
			</Button>
			<Button
				variant="ghost"
				size="sm"
				class="h-10 w-10 rounded-full p-0 text-white/80 hover:bg-white/10 hover:text-white"
				onclick={(e: MouseEvent) => { e.stopPropagation(); handleDelete(lightboxGeneration!.id); }}
			>
				<Trash2 class="h-5 w-5" />
			</Button>
			<Button
				variant="ghost"
				size="sm"
				class="h-10 w-10 rounded-full p-0 text-white/80 hover:bg-white/10 hover:text-white"
				onclick={() => (lightboxGeneration = null)}
			>
				<X class="h-5 w-5" />
			</Button>
		</div>

		{#if lightboxGeneration.prompt}
			<div class="absolute bottom-4 left-4 right-4 text-center">
				<p class="mx-auto max-w-2xl rounded-lg bg-black/50 px-4 py-2 text-sm text-white/80 backdrop-blur">
					{lightboxGeneration.prompt}
				</p>
			</div>
		{/if}

		{#if lightboxGeneration.type === 'image' && !lightboxGeneration.images?.[0] && imageArtifact(lightboxGeneration)}
			<!-- The retained PNG, fetched. Without this the lightbox opened black
			     for every row this browser did not render. -->
			<GalleryImage
				generation={lightboxGeneration}
				class="max-h-[85vh] max-w-[90vw] rounded-lg object-contain shadow-2xl"
			/>
		{:else if lightboxGeneration.type === 'video' && !lightboxGeneration.videoData && videoArtifact(lightboxGeneration)}
			<GalleryVideo
				generation={lightboxGeneration}
				controls
				class="max-h-[85vh] max-w-[90vw] rounded-lg shadow-2xl"
			/>
		{:else if lightboxGeneration.type === 'image' && lightboxGeneration.images?.[0]}
			<img
				src="data:image/png;base64,{lightboxGeneration.images[0]}"
				alt="Full size"
				class="max-h-[85vh] max-w-[90vw] rounded-lg object-contain shadow-2xl"
			/>
		{:else if lightboxGeneration.type === 'video' && lightboxGeneration.videoData}
			<!-- svelte-ignore a11y_media_has_caption -->
			<video
				src={createVideoBlobUrl(lightboxGeneration.videoData)}
				controls
				autoplay
				loop
				class="max-h-[85vh] max-w-[90vw] rounded-lg shadow-2xl"
			>
				<track kind="captions" />
			</video>
		{/if}
	</button>
{/if}
