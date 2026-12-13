<script lang="ts">
	import { Plus, Trash2, Server, AlertTriangle, ImageIcon } from '@lucide/svelte';
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import * as Sidebar from '$lib/components/ui/sidebar';
	import Button from '$lib/components/ui/button/button.svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import { getPreviewText } from '$lib/utils/text';

	// THE PERSISTED LIST, NOT THE VOLATILE ONE.
	//
	// P0-5. This read `imageGenerations()` -- the image store's in-memory array,
	// which is empty on every fresh page load. The identical records were already
	// in IndexedDB and already rehydrated into activityStore by its constructor;
	// nothing read them back, so a three-minute render was destroyed by F5 while
	// the model dropdown survived it.
	let generations = $derived(activityStore.images);
	// P1-12. Null until the first probe answers; false means the server has no
	// database and this browser's IndexedDB is the whole of history.
	let serverBacked = $derived(activityStore.serverHistoryAvailable);
	let historyError = $derived(activityStore.historyError);
	let actionError = $state('');

	async function clearImages() {
		if (!confirm('Delete all unpinned images? This affects every browser.')) return;
		try {
			actionError = '';
			await activityStore.clearByType('image');
		} catch (error) {
			actionError = error instanceof Error ? error.message : String(error);
		}
	}

	async function deleteImage(id: string) {
		if (!confirm('Delete this image? This affects every browser.')) return;
		try {
			actionError = '';
			await activityStore.deleteGeneration(id);
		} catch (error) {
			actionError = error instanceof Error ? error.message : String(error);
		}
	}
</script>

<ScrollArea class="h-full">
	<Sidebar.Header class="top-0 z-10 gap-6 bg-sidebar/50 px-4 py-4 pb-2 backdrop-blur-lg md:sticky">
		<div>
			<h1 class="inline-flex items-center gap-1 px-2 text-xl font-semibold">Images</h1>
		</div>

		<div class="flex gap-2">
			<Button variant="outline" size="sm" class="flex-1" href="#/images">
				<Plus class="mr-1 h-4 w-4" />
				New Generation
			</Button>
			{#if generations.length > 0}
				<Button
					variant="ghost"
					size="sm"
					class="h-8 w-8 p-0"
					title="Clear all"
					onclick={clearImages}
				>
					<Trash2 class="h-4 w-4" />
				</Button>
			{/if}
		</div>
	</Sidebar.Header>

	<Sidebar.Group class="mt-4 space-y-2 p-0 px-4">
		<Sidebar.GroupLabel>Generation History</Sidebar.GroupLabel>
		<Sidebar.GroupContent>
			<Sidebar.Menu>
				{#each generations as generation (generation.id)}
					<Sidebar.MenuItem class="mb-1">
						<div class="flex items-center gap-3 rounded-lg px-2 py-2 hover:bg-accent">
							{#if generation.images?.[0]}
								<img
									src="data:image/png;base64,{generation.images[0]}"
									alt=""
									class="h-10 w-10 rounded object-cover"
								/>
							{:else}
								<!--
									A SERVER ROW HAS NO PIXELS, AND SAYS SO. The server
									persists the generation record, never the artifact bytes,
									so a row recovered from /v1/images/history has a prompt and
									settings and no image. A placeholder that looked like a
									thumbnail would read as "still loading"; this reads as
									"this happened, the file is not in this browser".
								-->
								<div
									class="flex h-10 w-10 items-center justify-center rounded bg-muted"
									title="Recorded on the server; the image is not stored in this browser."
								>
									<ImageIcon class="h-5 w-5 text-muted-foreground" />
								</div>
							{/if}
							<div class="min-w-0 flex-1">
								<p class="truncate text-sm">{getPreviewText(generation.prompt)}</p>
								<p class="flex items-center gap-1 text-xs text-muted-foreground">
									{#if generation.status === 'failed'}
										<!--
											P1-14. A generation the server's startup sweep failed,
											because the process died mid-render. Shown as what it
											is rather than as a row that is still going.
										-->
										<span class="text-destructive" title={generation.error}>failed</span>
									{:else if generation.status === 'pending'}
										<span class="text-amber-600 dark:text-amber-500">in progress</span>
									{:else if generation.size}
										{generation.size}
									{:else}
										{generation.steps > 0 ? `${generation.steps} steps` : 'recorded'}
									{/if}
									{#if generation.fromServer}
										<Server class="h-3 w-3 shrink-0 opacity-60" aria-label="From server history" />
									{/if}
								</p>
							</div>
							<Button
								variant="ghost"
								size="sm"
								class="h-7 w-7 shrink-0 p-0"
								title="Delete image"
								aria-label="Delete image"
								data-testid="image-history-delete-{generation.id}"
								onclick={() => deleteImage(generation.id)}><Trash2 class="h-3.5 w-3.5" /></Button
							>
						</div>
					</Sidebar.MenuItem>
				{/each}

				{#if generations.length === 0}
					<div class="px-2 py-4 text-center">
						<p class="p-4 text-sm text-muted-foreground">No generations yet</p>
					</div>
				{/if}

				{#if historyError}
					<p class="flex items-start gap-1.5 px-2 py-2 text-xs text-amber-600 dark:text-amber-500">
						<AlertTriangle class="mt-0.5 h-3 w-3 shrink-0" />
						Server history could not be loaded ({historyError}). Showing this browser's records
						only.
					</p>
				{:else if serverBacked === false}
					<p class="px-2 py-2 text-xs text-muted-foreground">
						This server has no database configured, so history lives only in this browser. Clearing
						site data will lose it.
					</p>
				{/if}
			</Sidebar.Menu>
			{#if actionError}<p class="px-2 py-2 text-xs text-destructive" role="alert">
					{actionError}
				</p>{/if}
		</Sidebar.GroupContent>
	</Sidebar.Group>
</ScrollArea>
