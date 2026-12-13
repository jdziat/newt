<script lang="ts">
	/**
	 * A server thumbnail that is fetched only when its tile comes near the
	 * viewport, then kept in the shared thumbnail cache ($lib/services/thumbnails)
	 * so scrolling back or returning to the page shows it instantly.
	 */
	import { cachedThumbnail, isThumbnailUrl, loadThumbnail } from '$lib/services/thumbnails';

	let {
		src,
		alt = '',
		class: className = '',
		testId,
		rootMargin = '400px'
	}: {
		/** A server thumbnail route (see isThumbnailUrl). */
		src: string | null | undefined;
		alt?: string;
		class?: string;
		testId?: string;
		/** How far outside the viewport a tile starts loading. */
		rootMargin?: string;
	} = $props();

	let host = $state<HTMLDivElement>();
	let near = $state(false);
	let url = $state<string | null>(null);
	let failed = $state(false);

	$effect(() => {
		if (!host || near) return;
		const observer = new IntersectionObserver(
			(entries) => {
				if (entries.some((e) => e.isIntersecting)) {
					near = true;
					observer.disconnect();
				}
			},
			{ rootMargin }
		);
		observer.observe(host);
		return () => observer.disconnect();
	});

	$effect(() => {
		const wanted = src;
		failed = false;
		url = isThumbnailUrl(wanted) ? (cachedThumbnail(wanted) ?? null) : null;
		if (!near || url || !isThumbnailUrl(wanted)) return;
		let cancelled = false;
		loadThumbnail(wanted)
			.then((objectURL) => {
				if (!cancelled && src === wanted) url = objectURL;
			})
			.catch(() => {
				if (!cancelled) failed = true;
			});
		return () => {
			cancelled = true;
		};
	});
</script>

<div bind:this={host} class="relative h-full w-full overflow-hidden bg-muted" data-testid={testId}>
	{#if url}
		<img src={url} {alt} decoding="async" class={className} data-testid={testId ? testId + '-img' : undefined} />
	{:else}
		<div
			class="flex h-full w-full items-center justify-center text-[10px] text-muted-foreground {failed ? '' : 'animate-pulse'}"
			aria-label={failed ? 'Preview unavailable' : 'Loading preview'}
		>
			{failed ? 'Preview unavailable' : ''}
		</div>
	{/if}
</div>
