<script lang="ts">
	import { hfStore, hfError } from '$lib/stores/huggingface.svelte';
	import { routerModels } from '$lib/stores/models.svelte';
	import ModelBrowserSearch from './ModelBrowserSearch.svelte';
	import ModelBrowserCached from './ModelBrowserCached.svelte';
	import ModelBrowserLocal from './ModelBrowserLocal.svelte';
	import ModelBrowserRecommended from './ModelBrowserRecommended.svelte';

	let models = $derived(routerModels());
	let activeTab = $state<'recommended' | 'local' | 'search' | 'cached'>(
		models.length > 0 ? 'local' : 'recommended'
	);
	let error = $derived(hfError());

	$effect(() => {
		if (activeTab === 'cached') {
			hfStore.fetchCached();
		}
	});
</script>

<div class="flex h-full flex-col overflow-hidden">
	<div class="mx-auto flex w-full max-w-5xl flex-col gap-4 overflow-hidden p-6">
		<!-- Header -->
		<div>
			<h1 class="text-2xl font-semibold">Model Browser</h1>
			<p class="text-sm text-muted-foreground">Manage local models and download GGUF models from HuggingFace</p>
		</div>

		<!-- Tab bar -->
		<div class="flex gap-1 border-b">
			<button
				class="px-4 py-2 text-sm font-medium transition-colors {activeTab === 'recommended'
					? 'border-b-2 border-primary text-primary'
					: 'text-muted-foreground hover:text-foreground'}"
				onclick={() => (activeTab = 'recommended')}
			>
				Recommended
			</button>
			<button
				class="px-4 py-2 text-sm font-medium transition-colors {activeTab === 'local'
					? 'border-b-2 border-primary text-primary'
					: 'text-muted-foreground hover:text-foreground'}"
				onclick={() => (activeTab = 'local')}
			>
				Local Models
			</button>
			<button
				class="px-4 py-2 text-sm font-medium transition-colors {activeTab === 'search'
					? 'border-b-2 border-primary text-primary'
					: 'text-muted-foreground hover:text-foreground'}"
				onclick={() => (activeTab = 'search')}
			>
				Search HuggingFace
			</button>
			<button
				class="px-4 py-2 text-sm font-medium transition-colors {activeTab === 'cached'
					? 'border-b-2 border-primary text-primary'
					: 'text-muted-foreground hover:text-foreground'}"
				onclick={() => (activeTab = 'cached')}
			>
				Cached Models
			</button>
		</div>

		<!-- Error display -->
		{#if error}
			<div class="rounded-lg border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive">
				{error}
			</div>
		{/if}

		<!-- Tab content -->
		<div class="flex-1 overflow-y-auto">
			{#if activeTab === 'recommended'}
				<ModelBrowserRecommended />
			{:else if activeTab === 'local'}
				<ModelBrowserLocal />
			{:else if activeTab === 'search'}
				<ModelBrowserSearch />
			{:else}
				<ModelBrowserCached />
			{/if}
		</div>
	</div>
</div>
