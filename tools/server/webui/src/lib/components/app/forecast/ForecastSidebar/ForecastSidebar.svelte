<script lang="ts">
	import { Plus, Trash2 } from '@lucide/svelte';
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import * as Sidebar from '$lib/components/ui/sidebar';
	import Button from '$lib/components/ui/button/button.svelte';
	import { forecastModelsStore, forecastStore } from '$lib/stores/forecast.svelte';

	let history = $derived(forecastWorkspace.runs);
	import { forecastWorkspace } from '$lib/stores/forecast-workspace.svelte';
	let modelLoaded = $derived(forecastModelsStore.modelLoaded);
	let loadedPath = $derived(forecastModelsStore.loadedModel);
</script>

<ScrollArea class="h-full">
	<Sidebar.Header class="top-0 z-10 gap-6 bg-sidebar/50 px-4 py-4 pb-2 backdrop-blur-lg md:sticky">
		<div>
			<h1 class="inline-flex items-center gap-1 px-2 text-xl font-semibold">Forecast</h1>
		</div>

		<div class="flex gap-2">
			<Button
				variant="outline"
				size="sm"
				class="flex-1"
				href="#/forecast"
				disabled={forecastStore.isForecasting}
				onclick={() => forecastStore.newDraft()}
			>
				<Plus class="mr-1 h-4 w-4" />
				New Forecast
			</Button>
		</div>

		{#if modelLoaded && loadedPath}
			<div class="px-2">
				<p class="truncate text-xs text-muted-foreground" title={loadedPath}>
					<span class="font-medium">Model:</span>
					{loadedPath.split('/').pop() ?? loadedPath}
				</p>
			</div>
		{/if}
	</Sidebar.Header>

	<Sidebar.Group class="mt-4 space-y-2 p-0 px-4">
		<Sidebar.GroupLabel>Saved forecasts · latest 20</Sidebar.GroupLabel>
		<Sidebar.GroupContent>
			<Sidebar.Menu>
				{#if history.length}
					{#each history as run (run.id)}
						<Sidebar.MenuItem class="mb-1">
							<div
								class="flex items-center gap-1 rounded-lg"
								class:bg-accent={forecastWorkspace.selectedRunId === run.id}
							>
								<Button
									variant="ghost"
									class="h-auto min-w-0 flex-1 justify-start px-2 py-2 text-left"
									href="#/forecast"
									disabled={forecastStore.isForecasting}
									onclick={() => forecastStore.openRun(run)}
									aria-label="Open forecast {run.draft.seriesId} from {new Date(
										run.createdAt
									).toLocaleString()}"
								>
									<span class="min-w-0">
										<span class="block truncate text-sm">{run.draft.seriesId}</span>
										<span class="block text-xs text-muted-foreground"
											>{new Date(run.createdAt).toLocaleString()}</span
										>
										<span class="block text-xs text-muted-foreground"
											>Horizon {run.response.horizon} · {run.response.forecasts.length} series</span
										>
									</span>
								</Button>
								<Button
									variant="ghost"
									size="icon"
									onclick={() => forecastWorkspace.deleteRun(run.id)}
									aria-label="Delete saved forecast {run.draft.seriesId}"
									><Trash2 class="h-4 w-4" /></Button
								>
							</div>
						</Sidebar.MenuItem>
					{/each}
				{:else}
					<div class="px-2 py-4 text-center">
						<p class="p-4 text-sm text-muted-foreground">No forecasts yet</p>
					</div>
				{/if}
			</Sidebar.Menu>
		</Sidebar.GroupContent>
	</Sidebar.Group>
</ScrollArea>
