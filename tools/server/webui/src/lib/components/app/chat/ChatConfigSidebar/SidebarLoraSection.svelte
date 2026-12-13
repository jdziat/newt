<script lang="ts">
	import { Layers } from '@lucide/svelte';
	import ConfigSection from './ConfigSection.svelte';
	import { Button } from '$lib/components/ui/button';
	import LoraPicker from './LoraPicker.svelte';
	import * as Tooltip from '$lib/components/ui/tooltip';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';

	// A PATH OR A PICK. Typing a .gguf path still works, and the host's own
	// adapters are offered in a datalist so nobody has to remember one.
	let knownAdapters = $derived(diffusionModelsStore.loraModels);


	import { Trash2, Plus, Loader2 } from '@lucide/svelte';
	import { loraStore, loraAdapters, loraLoading, loraError } from '$lib/stores/lora.svelte';
	import { onMount } from 'svelte';

	let adapters = $derived(loraAdapters());
	let loading = $derived(loraLoading());
	let error = $derived(loraError());

	let newPath = $state('');
	let newScale = $state(1.0);

	onMount(() => {
		loraStore.fetch();
		if (diffusionModelsStore.allModels.length === 0) diffusionModelsStore.fetchModels();
	});

	async function handleAdd() {
		const path = newPath.trim();
		if (!path) return;
		await loraStore.loadAdapter(path, newScale);
		newPath = '';
		newScale = 1.0;
	}

	function handleScaleChange(id: number, scale: number) {
		loraStore.setScale(id, scale);
	}

	function handleRemove(id: number) {
		loraStore.setScale(id, 0);
	}

	function handleKeydown(e: KeyboardEvent) {
		if (e.key === 'Enter') {
			handleAdd();
		}
	}
</script>

<ConfigSection
	id="lora"
	title="LoRA Adapters"
	icon={Layers}
	defaultOpen={false}
	badge={adapters.length ? `${adapters.length} active` : "none"}
	keywords="adapter weights style"
>

	{#if error}
		<p class="text-xs text-destructive">{error}</p>
	{/if}

	<!-- Loaded adapters -->
	{#if adapters.length > 0}
		<div class="space-y-1.5">
			{#each adapters as adapter (adapter.id)}
				<div class="space-y-1 rounded-md border bg-background p-1.5">
					<div class="flex items-center justify-between gap-1">
						<Tooltip.Provider delayDuration={300}>
							<Tooltip.Root>
								<Tooltip.Trigger class="min-w-0 flex-1 truncate text-left text-sm font-medium">
									{adapter.path.split('/').pop()}
								</Tooltip.Trigger>
								<Tooltip.Content side="left" class="max-w-xs break-all">
									{adapter.path}
								</Tooltip.Content>
							</Tooltip.Root>
						</Tooltip.Provider>
						<button
							type="button"
							class="shrink-0 rounded p-0.5 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
							onclick={() => handleRemove(adapter.id)}
							title="Remove adapter"
						>
							<Trash2 class="h-3 w-3" />
						</button>
					</div>
					<div class="flex items-center gap-1.5">
						<span class="text-xs text-muted-foreground">Scale</span>
						<input
							type="range"
							min="0"
							max="2"
							step="0.05"
							value={adapter.scale}
							oninput={(e) =>
								handleScaleChange(
									adapter.id,
									parseFloat((e.currentTarget as HTMLInputElement).value)
								)}
							class="h-1 flex-1 cursor-pointer accent-primary"
						/>
						<span class="w-9 text-right text-xs tabular-nums text-muted-foreground">
							{adapter.scale.toFixed(2)}
						</span>
					</div>
				</div>
			{/each}
		</div>
	{:else}
		<p class="text-xs text-muted-foreground/70">No adapters loaded</p>
	{/if}

	<!-- Add an adapter: type a path, or browse what the host has. -->
	<div class="space-y-1.5">
		<div class="flex gap-1.5">
			<div class="min-w-0 flex-1">
				<LoraPicker
					bind:value={newPath}
					options={knownAdapters}
					onSelect={() => handleAdd()}
				/>
			</div>
			<Button
				variant="outline"
				size="icon"
				class="h-9 w-9 shrink-0"
				onclick={handleAdd}
				disabled={loading || !newPath.trim()}
				aria-label="Add adapter"
			>
				{#if loading}
					<Loader2 class="h-4 w-4 animate-spin" />
				{:else}
					<Plus class="h-4 w-4" />
				{/if}
			</Button>
		</div>
		{#if knownAdapters.length > 0}
			<p class="text-xs text-muted-foreground/70">
				{knownAdapters.length} on this host, or type any path
			</p>
		{/if}
	</div>
</ConfigSection>
