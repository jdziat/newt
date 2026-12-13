<script lang="ts">
	import { RefreshCw, HardDrive, Loader2 } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import { hfStore, hfCachedModels } from '$lib/stores/huggingface.svelte';
	import { formatFileSize } from '$lib/utils/formatters';

	let models = $derived(hfCachedModels());
	let loading = $derived(hfStore.loadingCached);
	let error = $derived(hfStore.cachedError);
</script>

<div class="space-y-4">
	<div class="flex items-center justify-between">
		<p class="text-sm text-muted-foreground">
			{models.length} cached model{models.length !== 1 ? 's' : ''}
		</p>
		<Button
			variant="outline"
			size="sm"
			class="h-8"
			onclick={() => hfStore.fetchCached()}
			disabled={loading}
		>
			{#if loading}
				<Loader2 class="mr-1 h-3.5 w-3.5 animate-spin" />
			{:else}
				<RefreshCw class="mr-1 h-3.5 w-3.5" />
			{/if}
			{error ? 'Retry' : 'Refresh'}
		</Button>
	</div>

	{#if error}
		<p
			role="alert"
			class="rounded-lg border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive"
		>
			{error}
		</p>
	{/if}

	{#if models.length > 0}
		<div class="space-y-2">
			{#each models as model (model.id)}
				<div class="flex items-center gap-3 rounded-lg border bg-card p-3">
					<div class="min-w-0 flex-1">
						<p class="truncate text-sm font-medium">{model.id}</p>
						<div class="flex items-center gap-3 text-xs text-muted-foreground">
							{#if model.tag}
								<span class="rounded bg-muted px-1.5 py-0.5">{model.tag}</span>
							{/if}
							{#if model.size > 0}
								<span>{formatFileSize(model.size)}</span>
							{/if}
						</div>
					</div>
				</div>
			{/each}
		</div>
	{:else if !loading && !error}
		<div class="py-12 text-center">
			<HardDrive class="mx-auto mb-3 h-8 w-8 text-muted-foreground" />
			<p class="text-sm text-muted-foreground">No cached models</p>
			<p class="text-xs text-muted-foreground">Download models from the Search tab</p>
		</div>
	{/if}
</div>
