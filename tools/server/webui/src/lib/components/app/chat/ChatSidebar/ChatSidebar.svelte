<script lang="ts">
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { Trash2 } from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import { ChatSidebarConversationItem, DialogConfirmation } from '$lib/components/app';
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import * as Sidebar from '$lib/components/ui/sidebar';
	import * as AlertDialog from '$lib/components/ui/alert-dialog';
	import Input from '$lib/components/ui/input/input.svelte';
	import { conversationsStore, conversations } from '$lib/stores/conversations.svelte';
	import { chatStore } from '$lib/stores/chat.svelte';
	import { getPreviewText } from '$lib/utils/text';
	import ChatSidebarActions from './ChatSidebarActions.svelte';
	import LabelEditor from '$lib/components/app/misc/LabelEditor.svelte';
	import { collectLabels } from '$lib/services/search';

	const sidebar = Sidebar.useSidebar();

	let currentChatId = $derived(page.params.id);
	let isSearchModeActive = $state(false);
	let searchQuery = $state('');
	let showDeleteDialog = $state(false);
	let showDeleteAllDialog = $state(false);
	let showEditDialog = $state(false);
	let selectedConversation = $state<DatabaseConversation | null>(null);
	let editedName = $state('');
	let editedLabels = $state<string[]>([]);
	let labelSuggestions = $derived(collectLabels(conversations(), []).map((l) => l.label));
	let selectedConversationNamePreview = $derived.by(() =>
		selectedConversation ? getPreviewText(selectedConversation.name) : ''
	);

	let filteredConversations = $derived.by(() => {
		if (searchQuery.trim().length > 0) {
			return conversations().filter((conversation: { name: string }) =>
				conversation.name.toLowerCase().includes(searchQuery.toLowerCase())
			);
		}

		return conversations();
	});

	async function handleDeleteConversation(id: string) {
		const conversation = conversations().find((conv) => conv.id === id);
		if (conversation) {
			selectedConversation = conversation;
			showDeleteDialog = true;
		}
	}

	async function handleEditConversation(id: string) {
		const conversation = conversations().find((conv) => conv.id === id);
		if (conversation) {
			selectedConversation = conversation;
			editedName = conversation.name;
			editedLabels = [...(conversation.labels ?? [])];
			showEditDialog = true;
		}
	}

	function handleConfirmDelete() {
		if (selectedConversation) {
			showDeleteDialog = false;

			setTimeout(() => {
				conversationsStore.deleteConversation(selectedConversation.id);
				selectedConversation = null;
			}, 100); // Wait for animation to finish
		}
	}

	function handleConfirmEdit() {
		if (!editedName.trim() || !selectedConversation) return;

		showEditDialog = false;

		conversationsStore.updateConversationName(selectedConversation.id, editedName);
		conversationsStore.setLabels(selectedConversation.id, editedLabels);
		selectedConversation = null;
	}

	export function handleMobileSidebarItemClick() {
		if (sidebar.isMobile) {
			sidebar.toggle();
		}
	}

	export function activateSearchMode() {
		isSearchModeActive = true;
	}

	export function editActiveConversation() {
		if (currentChatId) {
			const activeConversation = filteredConversations.find((conv) => conv.id === currentChatId);

			if (activeConversation) {
				const event = new CustomEvent('edit-active-conversation', {
					detail: { conversationId: currentChatId }
				});
				document.dispatchEvent(event);
			}
		}
	}

	async function selectConversation(id: string) {
		if (isSearchModeActive) {
			isSearchModeActive = false;
			searchQuery = '';
		}

		await goto(`#/chat/${id}`);
	}

	function handleStopGeneration(id: string) {
		chatStore.stopGenerationForChat(id);
	}

	let sortedConversations = $derived(
		[...filteredConversations].sort((a, b) => Number(!!b.pinned) - Number(!!a.pinned))
	);

	let pinnedCount = $derived(conversations().filter((c) => c.pinned).length);
	let doomedCount = $derived(conversations().length - pinnedCount);

	async function handleDeleteAll() {
		await conversationsStore.deleteAll();
		showDeleteAllDialog = false;
	}

	async function handleTogglePin(id: string, pinned: boolean) {
		await conversationsStore.setPinned(id, pinned);
	}
</script>

<ScrollArea class="h-full">
	<Sidebar.Header class=" top-0 z-10 gap-6 bg-sidebar/50 px-4 py-4 pb-2 backdrop-blur-lg md:sticky">
		<div>
			<a href="#/" onclick={handleMobileSidebarItemClick}>
				<h1 class="inline-flex items-center gap-1 px-2 text-xl font-semibold">llama.cpp</h1>
			</a>
		</div>

		<ChatSidebarActions {handleMobileSidebarItemClick} bind:isSearchModeActive bind:searchQuery />
	</Sidebar.Header>

	<Sidebar.Group class="mt-4 space-y-2 p-0 px-4">
		{#if (filteredConversations.length > 0 && isSearchModeActive) || !isSearchModeActive}
			<Sidebar.GroupLabel>
				{isSearchModeActive ? 'Search results' : 'Conversations'}
			</Sidebar.GroupLabel>
		{/if}

		<Sidebar.GroupContent>
			<Sidebar.Menu>
				<!-- PINNED FIRST. A chat the user protected from a sweep is one they
				     come back to, so it sorts above the rest; within each group the
				     existing recency order is untouched. -->
				{#each sortedConversations as conversation (conversation.id)}
					<Sidebar.MenuItem class="mb-1">
						<ChatSidebarConversationItem
							conversation={{
								id: conversation.id,
								name: conversation.name,
								lastModified: conversation.lastModified,
								currNode: conversation.currNode,
								pinned: conversation.pinned
							}}
							{handleMobileSidebarItemClick}
							isActive={currentChatId === conversation.id}
							onSelect={selectConversation}
							onEdit={handleEditConversation}
							onDelete={handleDeleteConversation}
							onStop={handleStopGeneration}
							onTogglePin={handleTogglePin}
						/>
					</Sidebar.MenuItem>
				{/each}

				{#if filteredConversations.length === 0}
					<div class="px-2 py-4 text-center">
						<p class="mb-4 p-4 text-sm text-muted-foreground">
							{searchQuery.length > 0
								? 'No results found'
								: isSearchModeActive
									? 'Start typing to see results'
									: 'No conversations yet'}
						</p>
					</div>
				{/if}
			</Sidebar.Menu>
		</Sidebar.GroupContent>

		<!-- BELOW THE LIST, not above it. A clear-everything control at the top
		     sits next to "New chat" and one slip costs every conversation; here
		     you reach it only after scrolling past what it would delete. Hidden
		     while searching, because "delete all" next to a filtered list reads
		     as "delete these". -->
		{#if conversations().length > 0 && !isSearchModeActive}
			<div class="px-2 pb-4 pt-2">
				<Button
					variant="ghost"
					size="sm"
					class="h-8 w-full justify-start gap-2 text-xs text-muted-foreground hover:text-destructive"
					onclick={() => (showDeleteAllDialog = true)}
					data-testid="delete-all-conversations"
				>
					<Trash2 class="h-3.5 w-3.5" />
					{pinnedCount > 0 ? 'Delete unpinned chats' : 'Delete all chats'}
				</Button>
			</div>
		{/if}
	</Sidebar.Group>
</ScrollArea>

<DialogConfirmation
	bind:open={showDeleteDialog}
	title="Delete Conversation"
	description={selectedConversation
		? `Are you sure you want to delete "${selectedConversationNamePreview}"? This action cannot be undone and will permanently remove all messages in this conversation.`
		: ''}
	confirmText="Delete"
	cancelText="Cancel"
	variant="destructive"
	icon={Trash2}
	onConfirm={handleConfirmDelete}
	onCancel={() => {
		showDeleteDialog = false;
		selectedConversation = null;
	}}
/>

<!-- THE MODAL SAYS WHAT SURVIVES, not just what goes. "Delete all" next to a
     list containing chats the user pinned has to name the exception, or the
     pin is a promise the confirmation contradicts. -->
<DialogConfirmation
	bind:open={showDeleteAllDialog}
	title={pinnedCount > 0 ? 'Delete unpinned chats' : 'Delete all chats'}
	description={pinnedCount > 0
		? `This deletes ${doomedCount} ${doomedCount === 1 ? 'conversation' : 'conversations'} and every message in them, on this device. ${pinnedCount} pinned ${pinnedCount === 1 ? 'chat is' : 'chats are'} kept. It cannot be undone.`
		: `This deletes ${doomedCount} ${doomedCount === 1 ? 'conversation' : 'conversations'} and every message in them, on this device. It cannot be undone.`}
	confirmText={pinnedCount > 0 ? `Delete ${doomedCount}` : 'Delete all'}
	variant="destructive"
	icon={Trash2}
	onConfirm={handleDeleteAll}
	onCancel={() => (showDeleteAllDialog = false)}
/>

<AlertDialog.Root bind:open={showEditDialog}>
	<AlertDialog.Content>
		<AlertDialog.Header>
			<AlertDialog.Title>Edit conversation</AlertDialog.Title>
			<AlertDialog.Description>
				<Input
					class="mt-4 text-foreground"
					onkeydown={(e) => {
						if (e.key === 'Enter') {
							e.preventDefault();
							handleConfirmEdit();
						}
					}}
					placeholder="Enter a new name"
					type="text"
					bind:value={editedName}
				/>

				<!-- LABELS LIVE WHERE THE NAME LIVES. They are the other way a
				     conversation is found, so editing one without the other would
				     mean two dialogs for one idea. -->
				<div class="mt-3 text-left">
					<p class="mb-1 text-[11px] text-muted-foreground">Labels</p>
					<LabelEditor
						labels={editedLabels}
						suggestions={labelSuggestions}
						onChange={(next) => (editedLabels = next)}
					/>
				</div>
			</AlertDialog.Description>
		</AlertDialog.Header>
		<AlertDialog.Footer>
			<AlertDialog.Cancel
				onclick={() => {
					showEditDialog = false;
					selectedConversation = null;
				}}>Cancel</AlertDialog.Cancel
			>
			<AlertDialog.Action onclick={handleConfirmEdit}>Save</AlertDialog.Action>
		</AlertDialog.Footer>
	</AlertDialog.Content>
</AlertDialog.Root>
