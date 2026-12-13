<script lang="ts">
	import { Search, Loader2 } from '@lucide/svelte';
	import { hfStore, hfSearchResults, hfSearching } from '$lib/stores/huggingface.svelte';
	import ModelBrowserCard from './ModelBrowserCard.svelte';

	let query = $state('');
	let searchTimeout: ReturnType<typeof setTimeout> | null = null;
	let results = $derived(hfSearchResults());
	let searching = $derived(hfSearching());

	function handleInput() {
		if (searchTimeout) clearTimeout(searchTimeout);
		searchTimeout = setTimeout(() => {
			if (query.trim()) {
				hfStore.search(query.trim());
			} else {
				hfStore.clearSearch();
			}
		}, 400);
	}

	function handleKeydown(event: KeyboardEvent) {
		if (event.key === 'Enter') {
			if (searchTimeout) clearTimeout(searchTimeout);
			if (query.trim()) {
				hfStore.search(query.trim());
			}
		}
	}
</script>

<div class="space-y-4">
	<!-- Search input -->
	<div class="relative">
		<Search class="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
		<input
			type="text"
			placeholder="Search HuggingFace models (e.g., llama, qwen, phi)..."
			class="w-full rounded-lg border bg-background px-4 py-2.5 pl-10 text-sm outline-none ring-offset-background placeholder:text-muted-foreground focus:ring-2 focus:ring-ring focus:ring-offset-2"
			bind:value={query}
			oninput={handleInput}
			onkeydown={handleKeydown}
		/>
		{#if searching}
			<Loader2 class="absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 animate-spin text-muted-foreground" />
		{/if}
	</div>

	<!-- Results -->
	{#if results.length > 0}
		<div class="space-y-3">
			{#each results as model (model._id)}
				<ModelBrowserCard {model} />
			{/each}
		</div>
	{:else if !searching && query.trim()}
		<div class="py-12 text-center">
			<p class="text-sm text-muted-foreground">No GGUF models found for "{query}"</p>
		</div>
	{:else if !query.trim()}
		<div class="py-12 text-center">
			<Search class="mx-auto mb-3 h-8 w-8 text-muted-foreground" />
			<p class="text-sm text-muted-foreground">Search for models to get started</p>
		</div>
	{/if}
</div>
