<script lang="ts">
	import { Loader2, Plus, Trash2 } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import Label from '$lib/components/ui/label/label.svelte';
	import { loraStore, loraAdapters, loraLoading, loraError } from '$lib/stores/lora.svelte';

	let adapters = $derived(loraAdapters());
	let loading = $derived(loraLoading());
	let error = $derived(loraError());

	let newPath = $state('');
	let newScale = $state(1.0);

	$effect(() => {
		loraStore.fetch();
	});

	async function handleLoadAdapter() {
		if (!newPath.trim()) return;
		await loraStore.loadAdapter(newPath.trim(), newScale);
		newPath = '';
		newScale = 1.0;
	}

	async function handleScaleChange(id: number, value: string) {
		const scale = parseFloat(value);
		if (!isNaN(scale) && scale >= 0 && scale <= 2) {
			await loraStore.setScale(id, scale);
		}
	}

	async function handleRemoveAdapter(id: number) {
		await loraStore.setScale(id, 0);
		await loraStore.fetch();
	}
</script>

<div class="space-y-6">
	{#if error}
		<div class="rounded-lg border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">
			{error}
		</div>
	{/if}

	<!-- Loaded Adapters -->
	<div class="space-y-3">
		<h4 class="text-sm font-medium">Loaded Adapters</h4>

		{#if loading}
			<div class="flex items-center gap-2 py-4 text-sm text-muted-foreground">
				<Loader2 class="h-4 w-4 animate-spin" />
				Loading...
			</div>
		{:else if adapters.length === 0}
			<p class="py-4 text-sm text-muted-foreground">No LoRA adapters loaded</p>
		{:else}
			<div class="space-y-2">
				{#each adapters as adapter (adapter.id)}
					<div class="flex items-center gap-3 rounded-lg border bg-muted/30 p-3">
						<div class="min-w-0 flex-1">
							<p class="truncate text-sm font-mono">{adapter.path}</p>
							{#if adapter.type}
								<p class="text-xs text-muted-foreground">{adapter.type}</p>
							{/if}
						</div>
						<div class="flex items-center gap-2">
							<Label class="text-xs text-muted-foreground">Scale</Label>
							<Input
								type="number"
								min={0}
								max={2}
								step={0.1}
								value={adapter.scale}
								class="w-20"
								onchange={(e: Event) => handleScaleChange(adapter.id, (e.target as HTMLInputElement).value)}
							/>
							<Button
								variant="ghost"
								size="sm"
								class="h-8 w-8 p-0 text-destructive hover:bg-destructive/10"
								onclick={() => handleRemoveAdapter(adapter.id)}
							>
								<Trash2 class="h-4 w-4" />
							</Button>
						</div>
					</div>
				{/each}
			</div>
		{/if}
	</div>

	<!-- Load New Adapter -->
	<div class="space-y-3 border-t pt-4">
		<h4 class="text-sm font-medium">Load Adapter</h4>
		<div class="flex gap-2">
			<div class="flex-1 space-y-1">
				<Input
					placeholder="Path to LoRA adapter file (.gguf)"
					bind:value={newPath}
					onkeydown={(e: KeyboardEvent) => {
						if (e.key === 'Enter') handleLoadAdapter();
					}}
				/>
			</div>
			<div class="w-24 space-y-1">
				<Input
					type="number"
					min={0}
					max={2}
					step={0.1}
					bind:value={newScale}
					placeholder="Scale"
				/>
			</div>
			<Button
				variant="outline"
				size="sm"
				class="h-9"
				onclick={handleLoadAdapter}
				disabled={!newPath.trim() || loading}
			>
				<Plus class="mr-1 h-4 w-4" />
				Add
			</Button>
		</div>
	</div>
</div>
