<script lang="ts">
	import { ImageIcon, Film, Server, Columns2, RefreshCw, Play, Pin, Trash2 } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import { generationPrefill } from '$lib/stores/generation-prefill.svelte';
	import type { StoredGeneration } from '$lib/types';
	import {
		filterGallery,
		modelsInGallery,
		modelDisplayName,
		galleryPreview,
		toggleCompare,
		prefillFromGeneration,
		prefillRoute,
		type GalleryTypeFilter
	} from '$lib/utils/gallery';
	import GalleryImage from './GalleryImage.svelte';
	import GalleryVideo from './GalleryVideo.svelte';
	import { artifactMessage } from '$lib/services/image-artifacts';
	import GalleryDetail from './GalleryDetail.svelte';
	import * as Sheet from '$lib/components/ui/sheet';
	import GalleryCompare from './GalleryCompare.svelte';

	let typeFilter = $state<GalleryTypeFilter>('all');
	let modelFilter = $state('');
	let query = $state('');
	let selectedId = $state<string | null>(null);
	/** Set when the reader pressed play, so the detail panel starts the clip. */
	let autoplayId = $state<string | null>(null);
	let compareIds = $state<string[]>([]);
	let deleteIds = $state<string[]>([]);
	let comparing = $state(false);
	let refreshing = $state(false);
	let actionError = $state('');

	let all = $derived(activityStore.recentGenerations);
	let truncated = $derived(activityStore.truncated);
	let models = $derived(modelsInGallery(all));
	let shown = $derived(filterGallery(all, { type: typeFilter, model: modelFilter, query }));
	let selected = $derived(shown.find((g) => g.id === selectedId) ?? null);
	let comparePair = $derived(
		compareIds.length === 2
			? (compareIds.map((id) => all.find((g) => g.id === id)).filter(Boolean) as StoredGeneration[])
			: null
	);

	function reuse(generation: StoredGeneration) {
		const prefill = prefillFromGeneration(generation);
		generationPrefill.set(prefill);
		// Hash navigation, matching every other link in this SPA.
		window.location.hash = prefillRoute(prefill).replace(/^#/, '');
	}

	async function refresh() {
		refreshing = true;
		try {
			await activityStore.loadServerHistory();
		} finally {
			refreshing = false;
		}
	}
	async function deleteSelected() {
		if (!selectedId) return;
		const what = selected?.type === 'video' ? 'this video' : 'this generation and its saved images';
		if (!confirm(`Delete ${what}? This affects every browser.`)) return;
		try { await activityStore.deleteGeneration(selectedId); selectedId = null; }
		catch (error) { actionError = error instanceof Error ? error.message : String(error); }
	}

	function toggleDelete(id: string) {
		deleteIds = deleteIds.includes(id)
			? deleteIds.filter((candidate) => candidate !== id)
			: [...deleteIds, id];
	}

	async function deleteMarked() {
		const ids = deleteIds.filter((id) => all.some((generation) => generation.id === id));
		if (ids.length === 0) return;
		const images = ids.filter((id) => all.find((generation) => generation.id === id)?.type === 'image').length;
		const videos = ids.length - images;
		const parts = [images && `${images} image${images === 1 ? '' : 's'}`, videos && `${videos} video${videos === 1 ? '' : 's'}`].filter(Boolean);
		if (!confirm(`Delete ${parts.join(' and ')}? This removes saved artifacts and history for every browser.`)) return;
		try {
			for (const id of ids) await activityStore.deleteGeneration(id);
			deleteIds = [];
			if (selectedId && ids.includes(selectedId)) selectedId = null;
		} catch (error) {
			actionError = error instanceof Error ? error.message : String(error);
		}
	}
	// One clear per type, both server-backed: images through the artifact
	// store, videos through DELETE /v1/videos/history/:id (2026-09-14; until
	// then the gallery could clear images only and videos came back on reload).
	/**
	 * THE PROMPT NAMES WHAT SURVIVES, not only what goes. "Delete all videos"
	 * next to a clip the user pinned makes the pin a promise the confirmation
	 * contradicts.
	 */
	async function clearGallery(type: 'image' | 'video') {
		const rows = all.filter((g) => g.type === type);
		const pinned = rows.filter((g) => g.pinned).length;
		const doomed = rows.length - pinned;
		if (doomed === 0) {
			actionError = `Every ${type} here is pinned, so there is nothing to clear.`;
			return;
		}
		const noun = type === 'video' ? 'clip' : 'image';
		const question =
			pinned > 0
				? `Delete ${doomed} ${noun}${doomed === 1 ? '' : 's'} and keep ${pinned} pinned? This affects every browser.`
				: `Delete ${doomed} ${noun}${doomed === 1 ? '' : 's'} in the gallery? This affects every browser.`;
		if (!confirm(question)) return;
		try { await activityStore.clearByType(type); selectedId = null; }
		catch (error) { actionError = error instanceof Error ? error.message : String(error); }
	}

	async function togglePin(generation: StoredGeneration) {
		try { await activityStore.setPinned(generation.id, !generation.pinned); }
		catch (error) { actionError = error instanceof Error ? error.message : String(error); }
	}

	let imageCountAll = $derived(all.filter((g) => g.type === 'image').length);
	let videoCountAll = $derived(all.filter((g) => g.type === 'video').length);
	let pinnedImages = $derived(all.filter((g) => g.type === 'image' && g.pinned).length);
	let pinnedVideos = $derived(all.filter((g) => g.type === 'video' && g.pinned).length);

</script>

<div class="flex h-full min-h-0 flex-col">
	<header class="flex flex-wrap items-center gap-2 border-b p-3">
		<h1 class="mr-2 text-base font-semibold">Gallery</h1>
        <Button variant="outline" onclick={() => clearGallery('image')} disabled={imageCountAll === pinnedImages} data-testid="gallery-clear-images">
          {pinnedImages > 0 ? 'Clear unpinned images' : 'Clear images'}
        </Button>
        <Button variant="outline" onclick={() => clearGallery('video')} disabled={videoCountAll === pinnedVideos} data-testid="gallery-clear-videos">
          {pinnedVideos > 0 ? 'Clear unpinned videos' : 'Clear videos'}
        </Button>
		{#if deleteIds.length > 0}
			<Button variant="destructive" onclick={deleteMarked} data-testid="gallery-delete-marked">
				<Trash2 class="mr-1 h-3.5 w-3.5" /> Delete selected ({deleteIds.length})
			</Button>
		{/if}
		{#if selected}<Button variant="destructive" onclick={deleteSelected} data-testid="gallery-delete-selected">Delete open item</Button>{/if}
        {#if actionError}<p role="alert">{actionError}</p>{/if}

		<div class="flex rounded-md border" role="group" aria-label="Filter by type">
			{#each [{ id: 'all', label: 'All' }, { id: 'image', label: 'Images' }, { id: 'video', label: 'Videos' }] as opt (opt.id)}
				<button
					type="button"
					data-testid="gallery-filter-{opt.id}"
					aria-pressed={typeFilter === opt.id}
					class="px-2.5 py-1 text-xs first:rounded-l-md last:rounded-r-md {typeFilter === opt.id
						? 'bg-primary text-primary-foreground'
						: 'text-muted-foreground hover:bg-muted'}"
					onclick={() => (typeFilter = opt.id as GalleryTypeFilter)}
				>
					{opt.label}
				</button>
			{/each}
		</div>

		<label class="flex items-center gap-1 text-xs text-muted-foreground">
			<span class="sr-only">Filter by model</span>
			<select
				data-testid="gallery-filter-model"
				aria-label="Filter by model"
				bind:value={modelFilter}
				class="rounded-md border bg-background px-2 py-1 text-xs"
			>
				<option value="">All models</option>
				{#each models as model (model)}
					<option value={model}>{modelDisplayName(model)}</option>
				{/each}
			</select>
		</label>

		<Input
			data-testid="gallery-search"
			aria-label="Search prompts"
			placeholder="Search prompts…"
			bind:value={query}
			class="h-8 w-40 text-xs"
		/>

		<div class="ml-auto flex items-center gap-2">
			<!--
				Review finding 5: "N of M" was truthful about the array and silent
				that the array is itself a truncation. It says so now, when it is.
			-->
			<span class="text-xs text-muted-foreground" data-testid="gallery-count">
				{shown.length} of {all.length}{truncated ? ' most recent' : ''}
			</span>
			<Button
				variant="outline"
				size="sm"
				class="h-8"
				onclick={refresh}
				disabled={refreshing}
				data-testid="gallery-refresh"
			>
				<RefreshCw class="mr-1 h-3.5 w-3.5 {refreshing ? 'animate-spin' : ''}" />
				Refresh
			</Button>
			<Button
				size="sm"
				class="h-8"
				disabled={compareIds.length !== 2}
				onclick={() => (comparing = true)}
				data-testid="gallery-compare-open"
			>
				<Columns2 class="mr-1 h-3.5 w-3.5" />
				Compare ({compareIds.length}/2)
			</Button>
		</div>
	</header>

	{#if comparing && comparePair}
		<GalleryCompare a={comparePair[0]} b={comparePair[1]} onclose={() => (comparing = false)} />
	{:else}
		<div class="flex min-h-0 flex-1">
			<div class="min-w-0 flex-1 overflow-y-auto p-3">
				{#if shown.length === 0}
					<p class="py-12 text-center text-sm text-muted-foreground" data-testid="gallery-empty">
						{#if all.length === 0}
							No generations yet. Anything you render on the Images or Videos surface appears here,
							along with whatever this server has recorded in its own history.
						{:else}
							No generation matches these filters.
						{/if}
					</p>
				{:else}
					<ul
						class="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5"
						data-testid="gallery-grid"
					>
						{#each shown as generation (generation.id)}
							{@const preview = galleryPreview(generation)}
							{@const inCompare = compareIds.includes(generation.id)}
							{@const markedForDelete = deleteIds.includes(generation.id)}
							<li class="group relative">
								<button
									type="button"
									data-testid="gallery-cell"
									data-generation-id={generation.id}
									aria-label="Open {generation.type} generation: {generation.prompt || 'no prompt'}"
									class="block w-full overflow-hidden rounded-lg border bg-muted/40 text-left transition-all hover:ring-2 hover:ring-primary {selectedId ===
									generation.id
										? 'ring-2 ring-primary'
										: ''}"
									onclick={() => (selectedId = generation.id)}
								>
									<div class="flex aspect-square items-center justify-center overflow-hidden">
										{#if generation.type === 'image' && preview.kind !== 'none'}
											<GalleryImage {generation} lazy class="h-full w-full object-cover" />
										{:else if preview.kind === 'image'}
											<img
												src={preview.src}
												alt={generation.prompt || 'Generated artifact'}
												loading="lazy"
												decoding="async"
												class="h-full w-full object-cover"
											/>
										{:else if preview.kind === 'video' || preview.kind === 'remote-video'}
											<!--
												Review finding 3: a video with no still frame is not
												artifact-less, it is a video. `preload="metadata"` paints
												the first frame without fetching or decoding the clip.
											-->
											<GalleryVideo
												{generation}
												testId="gallery-cell-video"
												class="h-full w-full bg-black object-cover"
											/>
										{:else}
											<div
												class="flex h-full w-full flex-col items-center justify-center gap-1 px-2 text-center"
												data-testid="gallery-cell-record"
											>
												{#if generation.type === 'image'}
													<ImageIcon class="h-6 w-6 text-muted-foreground" />
												{:else}
													<Film class="h-6 w-6 text-muted-foreground" />
												{/if}
												<span class="text-[10px] leading-tight text-muted-foreground">
													{artifactMessage(generation)}
												</span>
											</div>
										{/if}
									</div>
									<div class="space-y-0.5 p-2">
										<p class="line-clamp-2 text-xs">{generation.prompt || '(no prompt)'}</p>
										<p class="flex items-center gap-1 text-[10px] text-muted-foreground">
											<span class="uppercase">{generation.type}</span>
											{#if generation.model}
												<span class="truncate">· {modelDisplayName(generation.model)}</span>
											{/if}
											{#if generation.fromServer}
												<Server class="h-3 w-3" aria-label="from server history" />
											{/if}
											{#if generation.status === 'failed'}
												<span class="text-destructive">· failed</span>
											{/if}
										</p>
									</div>
								</button>

								<label
									class="absolute right-1.5 bottom-1.5 flex items-center gap-1 rounded bg-background/90 px-1.5 py-0.5 text-[10px] shadow-sm opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100 {markedForDelete ? 'opacity-100 ring-1 ring-destructive' : ''}"
								>
									<input
										type="checkbox"
										data-testid="gallery-delete-toggle"
										data-generation-id={generation.id}
										checked={markedForDelete}
										aria-label="Select {generation.type} for deletion: {generation.prompt || generation.id}"
										onchange={() => toggleDelete(generation.id)}
									/>
									Delete
								</label>

								<!-- PLAY IS ITS OWN AFFORDANCE.
								     A click on the cell opens the details; getting a clip to
								     actually play used to mean going through Compare, because
								     the detail panel is the only player and it was dropped
								     entirely below the md breakpoint. This button opens the
								     details AND starts the clip. -->
								{#if generation.type === 'video'}
									<button
										type="button"
										data-testid="gallery-cell-play"
										data-generation-id={generation.id}
										aria-label="Play {generation.prompt || 'this clip'}"
										class="absolute top-1/2 left-1/2 flex h-11 w-11 -translate-x-1/2 -translate-y-[calc(50%+1.25rem)] items-center justify-center rounded-full bg-background/80 opacity-0 shadow-md backdrop-blur-sm transition-opacity hover:bg-background group-hover:opacity-100 focus-visible:opacity-100"
										onclick={(e) => {
											e.stopPropagation();
											selectedId = generation.id;
											autoplayId = generation.id;
										}}
									>
										<Play class="ml-0.5 h-5 w-5" />
									</button>
								{/if}

								<!-- PIN, VISIBLE WITHOUT OPENING ANYTHING, because it changes
								     what "Clear images" does to this cell. -->
								<button
									type="button"
									data-testid="gallery-cell-pin"
									data-generation-id={generation.id}
									aria-label={generation.pinned ? 'Unpin this render' : 'Pin this render, keeping it when the gallery is cleared'}
									class="absolute top-1.5 left-1.5 rounded bg-background/90 p-1 shadow-sm transition-opacity {generation.pinned
										? 'opacity-100'
										: 'opacity-0 group-hover:opacity-100 focus-visible:opacity-100'}"
									onclick={(e) => {
										e.stopPropagation();
										togglePin(generation);
									}}
								>
									<Pin class="h-3 w-3 {generation.pinned ? 'text-foreground' : 'text-muted-foreground'}" />
								</button>

								<label
									class="absolute top-1.5 right-1.5 flex items-center gap-1 rounded bg-background/90 px-1.5 py-0.5 text-[10px] shadow-sm"
								>
									<input
										type="checkbox"
										data-testid="gallery-compare-toggle"
										data-generation-id={generation.id}
										checked={inCompare}
										aria-label="Select for compare: {generation.prompt || generation.id}"
										onchange={() => (compareIds = toggleCompare(compareIds, generation.id))}
									/>
									A/B
								</label>
							</li>
						{/each}
					</ul>
				{/if}
			</div>

			<!-- THE DETAILS ARE REACHABLE AT EVERY WIDTH.
			     This aside was `hidden md:block`, so below that breakpoint a click
			     selected a row and showed nothing at all, and the only way to play
			     a clip was to put it in a Compare. Narrow viewports get the same
			     panel in a sheet. -->
			{#if selected}
				<aside class="hidden w-80 shrink-0 md:block">
					<GalleryDetail
						generation={selected}
						autoplay={autoplayId === selected.id}
						onclose={() => ((selectedId = null), (autoplayId = null))}
						onreuse={reuse}
					/>
				</aside>
			{/if}
		</div>

		<div class="md:hidden">
			<Sheet.Root
				open={!!selected}
				onOpenChange={(open) => {
					if (!open) {
						selectedId = null;
						autoplayId = null;
					}
				}}
			>
				<Sheet.Content side="bottom" class="max-h-[85vh] overflow-y-auto">
					{#if selected}
						<GalleryDetail
							generation={selected}
							autoplay={autoplayId === selected.id}
							hideClose
							onclose={() => ((selectedId = null), (autoplayId = null))}
							onreuse={reuse}
						/>
					{/if}
				</Sheet.Content>
			</Sheet.Root>
		</div>
	{/if}
</div>
