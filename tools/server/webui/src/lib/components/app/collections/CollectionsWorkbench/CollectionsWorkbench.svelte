<script lang="ts">
	import { Boxes, Database, BrainCircuit, Activity, Plus } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';

	// P3-7. The create dialog belongs to CollectionsSidebar. Rather than build a
	// second one here -- two dialogs that must validate identically and will not
	// stay identical -- this clicks the one that already exists. If the sidebar
	// is not mounted (a viewport where it is collapsed away) there is nothing to
	// click, so the button is simply absent rather than dead.
	function startNewCollection(): void {
		const btn = document.querySelector<HTMLElement>('[data-testid="new-collection-btn"]');
		btn?.click();
	}
	import { activeCollection, activeCollectionId } from '$lib/stores/collections.svelte';
	import CollectionDatasetPanel from '$lib/components/app/collections/CollectionDatasetPanel.svelte';
	import CollectionTrainPanel from '$lib/components/app/collections/CollectionTrainPanel.svelte';
	import CollectionTrainingMonitor from '$lib/components/app/collections/CollectionTrainingMonitor.svelte';
	import { persistJobId, getPersistedJobId } from '$lib/utils/collections-job-storage';

	type CollectionView = 'datasets' | 'train' | 'monitor';

	let view = $state<CollectionView>('datasets');
	/** Most recent run, including its terminal result, retained until a new run replaces it. */
	let activeJobId = $state<string | null>(null);
	let active = $derived(activeCollection());
	let activeColId = $derived(activeCollectionId());

	// When the selected collection changes, the held job id belongs to the PREVIOUS
	// collection — clear it (and drop back to Datasets) so the Monitor never renders a
	// mismatched (newCollectionId, oldJobId) pair that would 404 and stall in "queued".
	// On the way in, rehydrate the activeJobId from localStorage so a page reload or
	// navigate-away-and-back restores the Monitor tab for the new collection (without
	// auto-switching to the Monitor view — the user stays on Datasets).
	let _lastColId: string | null = null;
	$effect(() => {
		const id = activeColId;
		if (id !== _lastColId) {
			_lastColId = id;
			activeJobId = null;
			view = 'datasets';
			// Rehydrate: restore the persisted job for the (new) active collection.
			if (id) {
				const saved = getPersistedJobId(id);
				if (saved) {
					activeJobId = saved;
					// Intentionally do NOT switch to 'monitor' — leave the user on Datasets.
				}
			}
		}
	});

	/** Called by CollectionTrainPanel after a 202. Persist + switch to monitor. */
	function handleJobLaunch(collectionId: string, jobId: string): void {
		// A launch may finish after its form was unmounted by navigation.
		// Persist for its original collection without changing the current view.
		persistJobId(collectionId, jobId);
		if (activeColId !== collectionId) return;
		activeJobId = jobId;
		view = 'monitor';
	}

	/** Called by CollectionTrainingMonitor's "Train again" button. */
	function handleTrainAgain(): void {
		view = 'train';
	}

	const views: { id: CollectionView; label: string }[] = [
		{ id: 'datasets', label: 'Datasets' },
		{ id: 'train', label: 'Train' },
		{ id: 'monitor', label: 'Monitor' }
	];
</script>

<div
	class="flex h-full flex-col overflow-y-auto md:flex-row md:overflow-hidden"
	data-testid="collections-workbench"
>
	<!-- Left pane: controls -->
	<div
		class="flex w-full shrink-0 flex-col border-b bg-sidebar/30 md:w-80 md:border-r md:border-b-0"
	>
		<div class="flex items-center gap-2 border-b px-4 py-3">
			<Boxes class="h-4 w-4 text-muted-foreground" />
			<span class="text-sm font-medium">Collections</span>
		</div>

		<div class="flex flex-1 flex-col gap-4 p-4">
			{#if active}
				<!-- Active collection name -->
				<div data-testid="active-collection-name">
					<p class="text-xs text-muted-foreground">Active collection</p>
					<p class="truncate font-medium" title={active.name}>{active.name}</p>
				</div>

				<!-- Segmented view control -->
				<div class="flex rounded-md border" data-testid="view-segmented-control">
					{#each views as v (v.id)}
						<button
							type="button"
							class="flex-1 px-2 py-1.5 text-xs font-medium transition-colors
								{view === v.id
								? 'bg-secondary text-secondary-foreground'
								: 'text-muted-foreground hover:bg-accent hover:text-foreground'}"
							onclick={() => (view = v.id)}
							data-testid="view-btn-{v.id}"
						>
							{v.label}
						</button>
					{/each}
				</div>
			{:else}
				<!--
					P3-7. This pane and the one on the right BOTH rendered
					the same select-or-create sentence, on the same condition, side by
					side — the same sentence twice on one screen, which reads as a
					rendering fault rather than as guidance. The right pane keeps the
					full empty state (it is the larger surface and the one the eye
					lands on); this one is reduced to the view switcher's own absence.
				-->
				<p
					class="px-1 py-2 text-xs text-muted-foreground"
					role="status"
					data-testid="no-collection-state"
				>
					Views appear once a collection is selected.
				</p>
			{/if}
		</div>
	</div>

	<!-- Right pane: view content -->
	<div class="flex min-w-0 flex-none flex-col md:min-h-0 md:flex-1 md:overflow-y-auto">
		<div class="flex items-center gap-2 border-b px-4 py-3">
			{#if view === 'datasets'}
				<Database class="h-4 w-4 text-muted-foreground" />
				<span class="text-sm font-medium">Datasets</span>
			{:else if view === 'train'}
				<BrainCircuit class="h-4 w-4 text-muted-foreground" />
				<span class="text-sm font-medium">Train</span>
			{:else}
				<Activity class="h-4 w-4 text-muted-foreground" />
				<span class="text-sm font-medium">Monitor</span>
			{/if}
		</div>

		<div class="flex flex-1 flex-col gap-4 p-4">
			{#if !active}
				<!-- No collection selected — right pane empty state -->
				<!--
					P3-7, the other half: neither empty state offered a way to create
					anything, and the only create control lives in the sidebar — which
					is collapsed on a narrow screen. This one now carries the action,
					by driving the sidebar's own "New Collection" button rather than
					by opening a second dialog: one create path, so the two cannot
					drift apart in what they validate or what they name.
				-->
				<div
					class="flex flex-1 flex-col items-center justify-center gap-3 py-16 text-center text-muted-foreground"
					role="status"
					data-testid="right-pane-empty-state"
				>
					<Boxes class="h-12 w-12 opacity-30" />
					<div>
						<p class="font-medium">No collection selected</p>
						<p class="mt-1 text-sm">Pick one from the sidebar, or start a new one.</p>
					</div>
					<Button
						variant="outline"
						size="sm"
						data-testid="empty-state-new-collection"
						onclick={startNewCollection}
					>
						<Plus class="mr-1.5 h-3.5 w-3.5" />
						New Collection
					</Button>
				</div>
			{:else if view === 'datasets'}
				<CollectionDatasetPanel />
			{:else if view === 'train'}
				<CollectionTrainPanel onLaunch={handleJobLaunch} />
			{:else if activeJobId && activeColId}
				<CollectionTrainingMonitor
					collectionId={activeColId}
					jobId={activeJobId}
					onTrainAgain={handleTrainAgain}
				/>
			{:else}
				<!-- No active training job yet -->
				<div
					class="flex flex-1 flex-col items-center justify-center gap-3 py-16 text-center text-muted-foreground"
					role="status"
					data-testid="monitor-no-job"
				>
					<Activity class="h-12 w-12 opacity-30" />
					<div>
						<p class="font-medium">No active training job</p>
						<p class="mt-1 text-sm">Launch a training run from the Train tab to monitor it here.</p>
					</div>
				</div>
			{/if}
		</div>
	</div>
</div>
