<script lang="ts">
	import { RefreshCw, HardDrive } from '@lucide/svelte';
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import * as Sidebar from '$lib/components/ui/sidebar';
	import Button from '$lib/components/ui/button/button.svelte';
	import { hfStore, hfCachedModels } from '$lib/stores/huggingface.svelte';
	import { formatFileSize } from '$lib/utils/formatters';

	let cached = $derived(hfCachedModels());

	$effect(() => {
		hfStore.fetchCached();
	});
</script>

<ScrollArea class="h-full">
	<Sidebar.Header class="top-0 z-10 gap-6 bg-sidebar/50 px-4 py-4 pb-2 backdrop-blur-lg md:sticky">
		<div>
			<h1 class="inline-flex items-center gap-1 px-2 text-xl font-semibold">Models</h1>
		</div>

		<div class="flex gap-2">
			<Button
				variant="outline"
				size="sm"
				class="flex-1"
				disabled={hfStore.loadingCached}
				onclick={() => hfStore.fetchCached()}
			>
				<RefreshCw class="mr-1 h-4 w-4" />
				{hfStore.loadingCached
					? 'Refreshing…'
					: hfStore.cachedError
						? 'Retry Cache'
						: 'Refresh Cache'}
			</Button>
		</div>
	</Sidebar.Header>

	<Sidebar.Group class="mt-4 space-y-2 p-0 px-4">
		<Sidebar.GroupLabel>Cached Models</Sidebar.GroupLabel>
		<Sidebar.GroupContent>
			<Sidebar.Menu>
				{#each cached as model (model.id)}
					<Sidebar.MenuItem class="mb-1">
						<div class="flex items-center gap-3 rounded-lg px-2 py-2 hover:bg-accent">
							<HardDrive class="h-4 w-4 shrink-0 text-muted-foreground" />
							<div class="min-w-0 flex-1">
								<p class="truncate text-sm">{model.model || model.id}</p>
								<p class="text-xs text-muted-foreground">
									{#if model.tag}{model.tag}{/if}
									{#if model.size > 0}
										{#if model.tag}
											&middot;
										{/if}
										{formatFileSize(model.size)}
									{/if}
								</p>
							</div>
						</div>
					</Sidebar.MenuItem>
				{/each}

				{#if hfStore.cachedError}
					<p role="alert" class="px-2 py-4 text-sm text-destructive">{hfStore.cachedError}</p>
				{:else if hfStore.loadingCached && cached.length === 0}
					<p class="px-2 py-4 text-sm text-muted-foreground">Loading cached models…</p>
				{:else if cached.length === 0}
					<div class="px-2 py-4 text-center">
						<p class="p-4 text-sm text-muted-foreground">No cached models</p>
					</div>
				{/if}
			</Sidebar.Menu>
		</Sidebar.GroupContent>
	</Sidebar.Group>
</ScrollArea>
