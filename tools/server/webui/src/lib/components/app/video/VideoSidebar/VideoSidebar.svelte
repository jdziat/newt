<script lang="ts">
	import { Plus, Trash2, Film, Server, AlertTriangle } from '@lucide/svelte';
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import * as Sidebar from '$lib/components/ui/sidebar';
	import Button from '$lib/components/ui/button/button.svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import { getPreviewText } from '$lib/utils/text';

	// The PERSISTED list; see the same note in ImageSidebar.svelte (P0-5).
	let generations = $derived(activityStore.videos);
	// P1-12; see the same note in ImageSidebar.svelte.
	let serverBacked = $derived(activityStore.serverHistoryAvailable);
	let historyError = $derived(activityStore.historyError);
	let actionError = $state('');

	async function clearVideos() {
		if (!confirm('Delete all unpinned videos? This affects every browser.')) return;
		try {
			actionError = '';
			await activityStore.clearByType('video');
		} catch (error) {
			actionError = error instanceof Error ? error.message : String(error);
		}
	}

	async function deleteVideo(id: string) {
		if (!confirm('Delete this video? This affects every browser.')) return;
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
			<h1 class="inline-flex items-center gap-1 px-2 text-xl font-semibold">Videos</h1>
		</div>

		<div class="flex gap-2">
			<Button variant="outline" size="sm" class="flex-1" href="#/videos">
				<Plus class="mr-1 h-4 w-4" />
				New Generation
			</Button>
			{#if generations.length > 0}
				<Button
					variant="ghost"
					size="sm"
					class="h-8 w-8 p-0"
					title="Clear all"
					onclick={clearVideos}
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
							<div class="flex h-10 w-10 items-center justify-center rounded bg-muted">
								<Film class="h-5 w-5 text-muted-foreground" />
							</div>
							<div class="min-w-0 flex-1">
								<p class="truncate text-sm">{getPreviewText(generation.prompt)}</p>
								<p class="flex items-center gap-1 text-xs text-muted-foreground">
									{#if generation.status === 'failed'}
										<!--
											P1-14. A row the server's startup sweep failed because
											the process died mid-render. Every crash used to leave
											one of these claiming to still be running, forever.
										-->
										<span class="text-destructive" title={generation.error}>failed</span>
									{:else if generation.status === 'pending'}
										<span class="text-amber-600 dark:text-amber-500">in progress</span>
									{:else}
										<!--
											Both are nullable and neither is defaulted. The count the
											UI would have had to invent to fill this in is the one that
											core-dumped the server; "unknown" is the honest render.
										-->
										{generation.frames ?? '?'}f @ {generation.fps ?? '?'}fps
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
								title="Delete video"
								aria-label="Delete video"
								data-testid="video-history-delete-{generation.id}"
								onclick={() => deleteVideo(generation.id)}><Trash2 class="h-3.5 w-3.5" /></Button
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
