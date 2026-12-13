<script lang="ts">
	/**
	 * A clip shown as its cached thumbnail until the viewer asks to play it.
	 * Mounting a <video> per clip made a page of sixteen segments fetch every
	 * mp4 up front; this fetches one only when its Play button is pressed.
	 */
	import LazyThumbnail from './LazyThumbnail.svelte';

	let {
		src,
		thumbnail,
		label = 'Play clip',
		class: className = 'aspect-video w-full bg-black',
		testId
	}: {
		/** The full clip, loaded only after the viewer presses play. */
		src: string;
		/** Server thumbnail route for the clip. */
		thumbnail: string | null | undefined;
		label?: string;
		class?: string;
		testId?: string;
	} = $props();

	let playing = $state(false);
</script>

{#if playing}
	<!-- svelte-ignore a11y_media_has_caption -->
	<video {src} controls autoplay preload="auto" playsinline class={className} data-testid={testId}></video>
{:else}
	<button
		type="button"
		class="group relative block {className}"
		aria-label={label}
		data-testid={testId ? testId + '-poster' : undefined}
		onclick={() => (playing = true)}
	>
		<LazyThumbnail src={thumbnail} alt="" class="h-full w-full object-cover" />
		<span
			class="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/10 transition group-hover:bg-black/25"
			aria-hidden="true"
		>
			<span class="flex h-12 w-12 items-center justify-center rounded-full bg-black/60 text-white shadow">
				<svg viewBox="0 0 24 24" class="ml-1 h-6 w-6 fill-current"><path d="M8 5v14l11-7z" /></svg>
			</span>
		</span>
	</button>
{/if}
