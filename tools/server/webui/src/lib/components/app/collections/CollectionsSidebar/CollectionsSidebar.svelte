<script lang="ts">
	import { onMount } from 'svelte';
	import { Plus, Trash2 } from '@lucide/svelte';
	import { toast } from 'svelte-sonner';
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import * as Sidebar from '$lib/components/ui/sidebar';
	import * as Dialog from '$lib/components/ui/dialog';
	import * as AlertDialog from '$lib/components/ui/alert-dialog';
	import Button from '$lib/components/ui/button/button.svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import {
		collectionsStore,
		collections,
		activeCollectionId
	} from '$lib/stores/collections.svelte';

	let allCollections = $derived(collections());
	let activeId = $derived(activeCollectionId());

	// New Collection dialog state
	let newDialogOpen = $state(false);
	let newName = $state('');
	let creating = $state(false);

	// Delete AlertDialog state
	let deleteDialogOpen = $state(false);
	let deleteTargetId = $state<string | null>(null);
	let deleteTargetName = $state('');
	let deleting = $state(false);

	async function handleCreate() {
		const name = newName.trim();
		if (!name) return;

		creating = true;
		try {
			const id = await collectionsStore.create(name);
			if (id) {
				toast.success(`Collection "${name}" created`);
				newName = '';
				newDialogOpen = false;
				collectionsStore.select(id);
			} else {
				toast.error(collectionsStore.error ?? 'Failed to create collection');
			}
		} finally {
			creating = false;
		}
	}

	function openDeleteDialog(id: string, name: string) {
		deleteTargetId = id;
		deleteTargetName = name;
		deleteDialogOpen = true;
	}

	async function handleDelete() {
		if (!deleteTargetId) return;

		const name = deleteTargetName;
		deleting = true;
		try {
			await collectionsStore.remove(deleteTargetId);
			if (!collectionsStore.error) {
				toast.success(`Collection "${name}" deleted`);
				deleteDialogOpen = false;
				deleteTargetId = null;
				deleteTargetName = '';
			} else {
				toast.error(collectionsStore.error);
			}
		} finally {
			deleting = false;
		}
	}

	onMount(() => {
		collectionsStore.refresh();
	});
</script>

<ScrollArea class="h-full">
	<Sidebar.Header class="top-0 z-10 gap-6 bg-sidebar/50 px-4 py-4 pb-2 backdrop-blur-lg md:sticky">
		<div>
			<h1 class="inline-flex items-center gap-1 px-2 text-xl font-semibold">Collections</h1>
		</div>

		<div class="flex gap-2">
			<!-- New Collection Dialog trigger -->
			<Dialog.Root bind:open={newDialogOpen}>
				<Dialog.Trigger>
					{#snippet child({ props })}
						<Button
							variant="outline"
							size="sm"
							class="flex-1"
							{...props}
							data-testid="new-collection-btn"
						>
							<Plus class="mr-1 h-4 w-4" />
							New Collection
						</Button>
					{/snippet}
				</Dialog.Trigger>

				<Dialog.Content>
					<Dialog.Header>
						<Dialog.Title>New Collection</Dialog.Title>
						<Dialog.Description>
							Give this collection a name to group related datasets and training runs.
						</Dialog.Description>
					</Dialog.Header>

					<div class="py-2">
						<Input
							placeholder="Collection name"
							bind:value={newName}
							data-testid="new-collection-name-input"
							onkeydown={(e: KeyboardEvent) => {
								if (e.key === 'Enter') handleCreate();
							}}
						/>
					</div>

					<Dialog.Footer>
						<Dialog.Close>
							{#snippet child({ props })}
								<Button variant="outline" size="sm" {...props}>Cancel</Button>
							{/snippet}
						</Dialog.Close>
						<Button
							size="sm"
							onclick={handleCreate}
							disabled={!newName.trim() || creating}
							data-testid="create-collection-confirm-btn"
						>
							{creating ? 'Creating…' : 'Create'}
						</Button>
					</Dialog.Footer>
				</Dialog.Content>
			</Dialog.Root>
		</div>
	</Sidebar.Header>

	<Sidebar.Group class="mt-4 space-y-2 p-0 px-4">
		<Sidebar.GroupLabel>Collections</Sidebar.GroupLabel>
		<Sidebar.GroupContent>
			<Sidebar.Menu data-testid="collections-list">
				{#if collectionsStore.loading}
					<div class="px-2 py-4 text-center">
						<p class="text-sm text-muted-foreground">Loading…</p>
					</div>
				{:else if allCollections.length === 0}
					<div class="px-2 py-4 text-center">
						<p class="p-4 text-sm text-muted-foreground">No collections yet</p>
					</div>
				{:else}
					{#each allCollections as col (col.id)}
						<Sidebar.MenuItem class="group mb-1">
							<div
								class="flex items-center gap-1 rounded-lg transition-colors
									{activeId === col.id ? 'bg-accent' : 'hover:bg-accent'}"
							>
								<!-- Select button fills available space -->
								<button
									type="button"
									class="min-w-0 flex-1 px-2 py-2 text-left"
									onclick={() => collectionsStore.select(col.id)}
									data-testid="collection-item-{col.id}"
								>
									<p class="truncate text-sm font-medium">{col.name}</p>
									{#if col.base_model}
										<p class="truncate text-xs text-muted-foreground">{col.base_model}</p>
									{/if}
								</button>
								<!-- Delete affordance: separate from select button -->
								<button
									type="button"
									class="mr-1 shrink-0 rounded p-1 text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100 hover:bg-destructive/10 hover:text-destructive"
									onclick={() => openDeleteDialog(col.id, col.name)}
									aria-label="Delete {col.name}"
									data-testid="delete-collection-btn-{col.id}"
								>
									<Trash2 class="h-3.5 w-3.5" />
								</button>
							</div>
						</Sidebar.MenuItem>
					{/each}
				{/if}
			</Sidebar.Menu>
		</Sidebar.GroupContent>
	</Sidebar.Group>
</ScrollArea>

<!-- Delete confirmation AlertDialog -->
<AlertDialog.Root bind:open={deleteDialogOpen}>
	<AlertDialog.Content>
		<AlertDialog.Header>
			<AlertDialog.Title>Delete Collection</AlertDialog.Title>
			<AlertDialog.Description>
				Are you sure you want to delete "<strong>{deleteTargetName}</strong>"? This will permanently
				remove the collection and all its datasets. This action cannot be undone.
			</AlertDialog.Description>
		</AlertDialog.Header>
		<AlertDialog.Footer>
			<AlertDialog.Cancel data-testid="delete-cancel-btn">Cancel</AlertDialog.Cancel>
			<AlertDialog.Action
				onclick={handleDelete}
				disabled={deleting}
				data-testid="delete-confirm-btn"
			>
				{deleting ? 'Deleting…' : 'Delete'}
			</AlertDialog.Action>
		</AlertDialog.Footer>
	</AlertDialog.Content>
</AlertDialog.Root>
