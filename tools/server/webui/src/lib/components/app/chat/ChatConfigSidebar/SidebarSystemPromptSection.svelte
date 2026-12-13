<script lang="ts">
	import { FileText } from '@lucide/svelte';
	import ConfigSection from './ConfigSection.svelte';
	import { Save, Trash2, Search, ChevronDown, ChevronRight } from '@lucide/svelte';
	import { settingsStore } from '$lib/stores/settings.svelte';
	import { systemPromptsStore, type SavedSystemPrompt } from '$lib/stores/system-prompts.svelte';

	let cfg = $derived(settingsStore.config);
	let libraryOpen = $state(false);
	let searchQuery = $state('');
	let saveName = $state('');
	let showSaveInput = $state(false);

	let filteredPrompts = $derived(systemPromptsStore.search(searchQuery));

	function handleSystemMessageChange(e: Event) {
		const value = (e.currentTarget as HTMLTextAreaElement).value;
		settingsStore.updateConfig('systemMessage', value);
	}

	function handleSave() {
		const name = saveName.trim();
		if (!name || !cfg.systemMessage) return;
		systemPromptsStore.add(name, cfg.systemMessage as string);
		saveName = '';
		showSaveInput = false;
	}

	function handleApply(prompt: SavedSystemPrompt) {
		settingsStore.updateConfig('systemMessage', prompt.content);
	}

	function handleDelete(id: string) {
		systemPromptsStore.remove(id);
	}

	function handleSaveKeydown(e: KeyboardEvent) {
		if (e.key === 'Enter') {
			handleSave();
		} else if (e.key === 'Escape') {
			showSaveInput = false;
			saveName = '';
		}
	}
</script>

<ConfigSection
	id="system"
	title="System Prompt"
	icon={FileText}
	defaultOpen={false}
	badge={String(cfg.systemMessage ?? '').trim() ? 'set' : 'none'}
	keywords="instructions persona role"
>

	<textarea
		value={cfg.systemMessage}
		oninput={handleSystemMessageChange}
		placeholder="Enter system prompt..."
		rows="3"
		class="w-full resize-y rounded border bg-background px-2 py-1.5 text-xs placeholder:text-muted-foreground/50"
	></textarea>

	<!-- Save current prompt -->
	<div class="flex items-center gap-1">
		{#if showSaveInput}
			<input
				type="text"
				placeholder="Prompt name..."
				bind:value={saveName}
				onkeydown={handleSaveKeydown}
				class="h-5 min-w-0 flex-1 rounded border bg-background px-1.5 text-[10px] placeholder:text-muted-foreground/50"
			/>
			<button
				type="button"
				class="flex h-5 items-center rounded border bg-background px-1 text-[10px] text-muted-foreground hover:bg-accent hover:text-accent-foreground disabled:opacity-50"
				onclick={handleSave}
				disabled={!saveName.trim() || !cfg.systemMessage}
				title="Save prompt"
			>
				<Save class="h-3 w-3" />
			</button>
		{:else}
			<button
				type="button"
				class="flex items-center gap-0.5 text-[10px] text-muted-foreground hover:text-foreground disabled:opacity-50"
				onclick={() => (showSaveInput = true)}
				disabled={!cfg.systemMessage}
			>
				<Save class="h-3 w-3" />
				Save to library
			</button>
		{/if}
	</div>

	<!-- Prompt library -->
	<button
		type="button"
		class="flex w-full items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground"
		onclick={() => (libraryOpen = !libraryOpen)}
	>
		{#if libraryOpen}
			<ChevronDown class="h-3 w-3" />
		{:else}
			<ChevronRight class="h-3 w-3" />
		{/if}
		Prompt Library ({systemPromptsStore.prompts.length})
	</button>

	{#if libraryOpen}
		<div class="space-y-1.5 border-l-2 border-muted pl-2">
			{#if systemPromptsStore.prompts.length > 3}
				<div class="relative">
					<Search class="absolute left-1.5 top-1 h-3 w-3 text-muted-foreground/50" />
					<input
						type="text"
						placeholder="Search..."
						bind:value={searchQuery}
						class="h-5 w-full rounded border bg-background pl-5 pr-1.5 text-[10px] placeholder:text-muted-foreground/50"
					/>
				</div>
			{/if}

			{#if filteredPrompts.length === 0}
				<p class="text-[10px] text-muted-foreground/70">
					{systemPromptsStore.prompts.length === 0 ? 'No saved prompts' : 'No matches'}
				</p>
			{:else}
				{#each filteredPrompts as prompt (prompt.id)}
					<div class="group rounded border bg-background p-1.5">
						<div class="flex items-center justify-between gap-1">
							<button
								type="button"
								class="min-w-0 flex-1 truncate text-left text-[10px] font-medium hover:text-primary"
								onclick={() => handleApply(prompt)}
								title="Click to apply: {prompt.content.slice(0, 100)}"
							>
								{prompt.name}
							</button>
							<button
								type="button"
								class="shrink-0 rounded p-0.5 text-muted-foreground opacity-0 hover:bg-destructive/10 hover:text-destructive group-hover:opacity-100"
								onclick={() => handleDelete(prompt.id)}
								title="Delete"
							>
								<Trash2 class="h-2.5 w-2.5" />
							</button>
						</div>
						<p class="line-clamp-2 text-[9px] text-muted-foreground">
							{prompt.content}
						</p>
					</div>
				{/each}
			{/if}
		</div>
	{/if}
</ConfigSection>
