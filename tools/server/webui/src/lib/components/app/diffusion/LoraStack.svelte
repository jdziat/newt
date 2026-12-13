<script lang="ts">
	import { Plus, Trash2 } from '@lucide/svelte';
	import DiffusionModelSelector from './DiffusionModelSelector.svelte';
	import type { DiffusionModelInfo } from '$lib/types';

	interface LoraEntry {
		path: string;
		name: string;
		scale: number;
	}

	interface Props {
		loras: LoraEntry[];
		availableModels: DiffusionModelInfo[];
		onAdd: (path: string, scale: number) => void;
		onRemove: (index: number) => void;
		onScaleChange: (index: number, scale: number) => void;
		disabled?: boolean;
	}

	let {
		loras,
		availableModels,
		onAdd,
		onRemove,
		onScaleChange,
		disabled = false
	}: Props = $props();

	let showSelector = $state(false);

	function handleLoraSelect(model: DiffusionModelInfo) {
		onAdd(model.path, 1.0);
		showSelector = false;
	}

	function handleScaleInput(index: number, event: Event) {
		const target = event.target as HTMLInputElement;
		const value = parseFloat(target.value);
		if (!isNaN(value)) {
			onScaleChange(index, value);
		}
	}
</script>

<div class="space-y-2">
	<!-- Current LoRA list -->
	{#if loras.length > 0}
		<div class="space-y-1.5">
			{#each loras as lora, index (lora.path + '-' + index)}
				<div class="flex items-center gap-2 rounded-md border bg-background px-2 py-1.5">
					<!-- LoRA name -->
					<span class="min-w-0 flex-1 truncate text-xs font-medium" title={lora.path}>
						{lora.name}
					</span>

					<!-- Scale slider -->
					<div class="flex shrink-0 items-center gap-1.5">
						<input
							type="range"
							min="0"
							max="2"
							step="0.05"
							value={lora.scale}
							oninput={(e) => handleScaleInput(index, e)}
							class="h-1 w-16 cursor-pointer accent-primary"
							{disabled}
						/>
						<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
							{lora.scale.toFixed(2)}
						</span>
					</div>

					<!-- Remove button -->
					<button
						type="button"
						class="shrink-0 rounded p-0.5 text-muted-foreground hover:bg-destructive/10 hover:text-destructive disabled:cursor-not-allowed disabled:opacity-50"
						onclick={() => onRemove(index)}
						{disabled}
						title="Remove LoRA"
					>
						<Trash2 class="h-3.5 w-3.5" />
					</button>
				</div>
			{/each}
		</div>
	{/if}

	<!-- Add LoRA button / selector -->
	{#if showSelector}
		<div class="space-y-1.5">
			<DiffusionModelSelector
				models={availableModels}
				selected={null}
				placeholder="Select a LoRA..."
				onSelect={handleLoraSelect}
				{disabled}
			/>
			<button
				type="button"
				class="text-xs text-muted-foreground hover:text-foreground"
				onclick={() => (showSelector = false)}
			>
				Cancel
			</button>
		</div>
	{:else}
		<button
			type="button"
			class="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50"
			onclick={() => (showSelector = true)}
			{disabled}
		>
			<Plus class="h-3.5 w-3.5" />
			Add LoRA
		</button>
	{/if}
</div>
