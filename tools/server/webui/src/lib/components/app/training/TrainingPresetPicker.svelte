<script lang="ts">
	import { ChevronDown, Save, Trash2 } from '@lucide/svelte';
	import { trainingPresetsStore } from '$lib/stores/training-presets.svelte';
	import type { TrainingJobParams } from '$lib/types/training';

	interface Props {
		onSelect: (params: Partial<TrainingJobParams>) => void;
		getCurrentSettings: () => Partial<TrainingJobParams>;
	}

	let { onSelect, getCurrentSettings }: Props = $props();

	let open = $state(false);
	let saveName = $state('');
	let showSaveInput = $state(false);
	let saveError = $state('');

	let presets = $derived(trainingPresetsStore.allPresets);

	function handleSelect(name: string) {
		const params = trainingPresetsStore.loadPreset(name);
		if (params) onSelect(params);
		open = false;
	}

	function handleSave() {
		if (saveName.trim()) {
			const name = saveName.trim();
			if (presets.some((preset) => preset.builtin && preset.name === name)) {
				saveError = 'Choose a name different from the built-in presets.';
				return;
			}
			const saved = trainingPresetsStore.savePreset(name, getCurrentSettings());
			saveError = saved
				? ''
				: 'Preset is available for this session, but could not be saved on this device.';
			saveName = '';
			showSaveInput = false;
		}
	}

	function handleDelete(name: string) {
		trainingPresetsStore.deletePreset(name);
	}
</script>

<div class="relative">
	{#if saveError}<p role="alert" class="text-xs text-destructive">{saveError}</p>{/if}
	<button
		type="button"
		class="flex items-center gap-1.5 rounded border px-3 py-1.5 text-sm text-muted-foreground hover:bg-accent hover:text-foreground"
		onclick={() => (open = !open)}
	>
		<ChevronDown class="h-3.5 w-3.5" />
		Presets
	</button>

	{#if open}
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div
			class="absolute top-full left-0 z-50 mt-1 w-56 rounded-lg border bg-popover p-1 shadow-lg"
			onmouseleave={() => (open = false)}
		>
			{#each presets as preset}
				<div class="flex items-center gap-1">
					<button
						type="button"
						class="flex-1 rounded px-3 py-1.5 text-left text-sm hover:bg-accent"
						onclick={() => handleSelect(preset.name)}
					>
						{preset.name}
						{#if preset.builtin}
							<span class="ml-1 text-[10px] text-muted-foreground">(built-in)</span>
						{/if}
					</button>
					{#if !preset.builtin}
						<button
							type="button"
							class="rounded p-1 text-muted-foreground hover:text-destructive"
							onclick={() => handleDelete(preset.name)}
						>
							<Trash2 class="h-3 w-3" />
						</button>
					{/if}
				</div>
			{/each}

			<div class="mt-1 border-t pt-1">
				{#if showSaveInput}
					<div class="flex items-center gap-1 px-2">
						<input
							type="text"
							aria-label="Preset name"
							placeholder="Preset name..."
							bind:value={saveName}
							class="flex-1 rounded border bg-background px-2 py-1 text-xs"
							onkeydown={(e) => e.key === 'Enter' && handleSave()}
						/>
						<button
							type="button"
							class="rounded p-1 text-primary hover:bg-accent"
							aria-label="Save preset"
							onclick={handleSave}
						>
							<Save class="h-3.5 w-3.5" />
						</button>
					</div>
				{:else}
					<button
						type="button"
						class="w-full rounded px-3 py-1.5 text-left text-sm text-muted-foreground hover:bg-accent hover:text-foreground"
						onclick={() => (showSaveInput = true)}
					>
						+ Save Current as Preset
					</button>
				{/if}
			</div>
		</div>
	{/if}
</div>
