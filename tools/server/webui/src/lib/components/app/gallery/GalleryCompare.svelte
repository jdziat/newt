<script lang="ts">
	/**
	 * Two generations, side by side, with their settings under each.
	 *
	 * P2-11's compare half. The minimum the plan asked for is A/B of two picked
	 * generations with SYNCHRONISED PLAYBACK when both are videos — because
	 * comparing two clips that are 400 ms out of phase compares the phase, not
	 * the models.
	 *
	 * Synchronisation here is deliberately the simple kind: one play/pause/seek
	 * drives both, and a `timeupdate` on A nudges B only when they have drifted
	 * past a threshold. Frame-exact lockstep would need a rendering pipeline;
	 * this keeps two clips of possibly different lengths and frame rates within
	 * a tolerance an eye cannot resolve, and does not fight the browser.
	 */
	import { X, Play, Pause, RotateCcw } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import type { StoredGeneration } from '$lib/types';
	import GalleryImage from './GalleryImage.svelte';
	import {
		compareMode,
		comparedRows,
		thumbnailSource,
		videoSource,
		modelDisplayName
	} from '$lib/utils/gallery';

	let {
		a,
		b,
		onclose
	}: {
		a: StoredGeneration;
		b: StoredGeneration;
		onclose: () => void;
	} = $props();

	let mode = $derived(compareMode(a, b));

	let videoA = $state<HTMLVideoElement | null>(null);
	let videoB = $state<HTMLVideoElement | null>(null);
	let playing = $state(false);

	/** Past this many seconds apart, B is snapped to A. */
	const DRIFT_TOLERANCE_S = 0.12;

	function srcFor(g: StoredGeneration): string | null {
		return videoSource(g) ?? thumbnailSource(g);
	}

	function bothVideos(): [HTMLVideoElement, HTMLVideoElement] | null {
		return videoA && videoB ? [videoA, videoB] : null;
	}

	/**
	 * Review finding 7: the follower correctly had no `controls`, but the LEADER
	 * kept its native ones beside the custom transport — the most prominent
	 * affordance on the panel — and pressing native play started A alone while B
	 * sat paused being seeked at 4 Hz, silently contradicting the copy that says
	 * one transport drives both. A's own controls are now A TRANSPORT rather
	 * than a competing one: whatever starts or stops A starts or stops B.
	 */
	function onLeaderPlay() {
		const pair = bothVideos();
		if (!pair) return;
		pair[1].currentTime = pair[0].currentTime;
		void pair[1].play();
		playing = true;
	}

	function onLeaderPause() {
		const pair = bothVideos();
		if (!pair) return;
		pair[1].pause();
		playing = false;
	}

	function togglePlay() {
		const pair = bothVideos();
		if (!pair) return;
		if (playing) {
			pair[0].pause();
			pair[1].pause();
			playing = false;
		} else {
			pair[1].currentTime = pair[0].currentTime;
			void pair[0].play();
			void pair[1].play();
			playing = true;
		}
	}

	function restart() {
		const pair = bothVideos();
		if (!pair) return;
		pair[0].currentTime = 0;
		pair[1].currentTime = 0;
	}

	/** A drives B. Only corrects on real drift, so B is not seeked every frame. */
	function syncFromA() {
		const pair = bothVideos();
		if (!pair) return;
		const [lead, follow] = pair;

		// Review finding 10: both elements `loop`, so seeking the follower past
		// its OWN duration clamped to the end, wrapped to 0, and repeated at
		// ~4 Hz -- a shorter clip flickered end-to-start for the rest of A. Wrap
		// into the follower's timeline instead, which is what a looping clip
		// beside a longer one is actually doing.
		const span = Number.isFinite(follow.duration) && follow.duration > 0 ? follow.duration : 0;
		const target = span > 0 ? lead.currentTime % span : lead.currentTime;

		if (Math.abs(follow.currentTime - target) > DRIFT_TOLERANCE_S) {
			follow.currentTime = target;
		}
	}

	/**
	 * Only the settings that DIFFER, because a compare view whose metadata
	 * columns are 90% identical hides the one line that explains the difference.
	 *
	 * Paired BY LABEL. Review finding 2: zipping by index over a
	 * variable-length row list shifted every row after a conditional one, so
	 * the panel printed B's steps under "Seed" — confidently, under a correct
	 * label. See `comparedRows`.
	 */
	let differing = $derived(comparedRows(a, b));
</script>

<div
	class="flex h-full flex-col gap-3 overflow-y-auto p-4"
	data-testid="gallery-compare"
	role="region"
	aria-label="Compare two generations"
>
	<div class="flex items-center justify-between gap-2">
		<h2 class="text-sm font-semibold">Compare</h2>
		<Button
			variant="ghost"
			size="sm"
			class="h-7 w-7 p-0"
			aria-label="Close compare"
			onclick={onclose}
		>
			<X class="h-4 w-4" />
		</Button>
	</div>

	{#if mode === 'video'}
		<div class="flex items-center gap-2" data-testid="gallery-compare-transport">
			<Button
				size="sm"
				variant="outline"
				onclick={togglePlay}
				aria-label={playing ? 'Pause both' : 'Play both'}
			>
				{#if playing}
					<Pause class="mr-1 h-4 w-4" />Pause both
				{:else}
					<Play class="mr-1 h-4 w-4" />Play both
				{/if}
			</Button>
			<Button size="sm" variant="ghost" onclick={restart} aria-label="Restart both">
				<RotateCcw class="mr-1 h-4 w-4" />Restart
			</Button>
			<span class="text-xs text-muted-foreground">
				Playback is synchronised: one transport drives both clips.
			</span>
		</div>
	{:else if mode === 'mixed'}
		<p class="text-xs text-muted-foreground" data-testid="gallery-compare-mixed">
			One image and one video. They are shown side by side, but there is no shared timeline to
			synchronise.
		</p>
	{/if}

	<div class="grid gap-3 md:grid-cols-2">
		{#each [{ g: a, side: 'A', bind: true }, { g: b, side: 'B', bind: false }] as pane (pane.side)}
			<div class="flex flex-col gap-2">
				<div class="flex items-baseline gap-2">
					<span class="rounded bg-primary px-1.5 text-xs font-semibold text-primary-foreground">
						{pane.side}
					</span>
					<span class="truncate text-xs text-muted-foreground">
						{modelDisplayName(pane.g.model)}
					</span>
				</div>
				<div class="overflow-hidden rounded-lg border bg-muted/40">
					{#if pane.g.type === 'video' && pane.g.videoData}
						{#if pane.bind}
							<!-- svelte-ignore a11y_media_has_caption -->
							<video
								bind:this={videoA}
								data-testid="compare-video-a"
								src={srcFor(pane.g)}
								controls
								loop
								ontimeupdate={syncFromA}
								onplay={onLeaderPlay}
								onpause={onLeaderPause}
								class="aspect-video w-full bg-black object-contain"
							></video>
						{:else}
							<!-- svelte-ignore a11y_media_has_caption -->
							<video
								bind:this={videoB}
								data-testid="compare-video-b"
								src={srcFor(pane.g)}
								loop
								muted
								class="aspect-video w-full bg-black object-contain"
							></video>
						{/if}
					{:else if pane.g.type === 'image'}
						<GalleryImage generation={pane.g} class="aspect-video w-full object-contain" />
					{:else if srcFor(pane.g)}
						<img
							src={srcFor(pane.g)}
							alt={pane.g.prompt || 'Generated image'}
							loading="lazy"
							class="aspect-video w-full object-contain"
						/>
					{:else}
						<p class="px-3 py-8 text-center text-xs text-muted-foreground">
							Artifact not retained — settings only.
						</p>
					{/if}
				</div>
				<p class="line-clamp-3 text-xs text-muted-foreground">{pane.g.prompt || '(no prompt)'}</p>
			</div>
		{/each}
	</div>

	<div>
		<h3 class="mb-1 text-xs font-semibold">What differs</h3>
		{#if differing.length === 0}
			<p class="text-xs text-muted-foreground" data-testid="gallery-compare-identical">
				Every recorded setting is identical.
			</p>
		{:else}
			<dl class="grid gap-1 text-xs" data-testid="gallery-compare-diff">
				<div class="grid grid-cols-[6rem_1fr_1fr] gap-2 font-medium text-muted-foreground">
					<span></span><span>A</span><span>B</span>
				</div>
				{#each differing as row (row.label)}
					<div class="grid grid-cols-[6rem_1fr_1fr] gap-2 border-b py-1 last:border-b-0">
						<dt class="text-muted-foreground">{row.label}</dt>
						<dd class="break-words">{row.left}</dd>
						<dd class="break-words">{row.right}</dd>
					</div>
				{/each}
			</dl>
		{/if}
	</div>
</div>
