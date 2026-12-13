<script lang="ts">
	import ConfigSection from './ConfigSection.svelte';
	import { Button } from '$lib/components/ui/button';
	import Input from '$lib/components/ui/input/input.svelte';
	import { Badge } from '$lib/components/ui/badge';
	import * as DropdownMenu from '$lib/components/ui/dropdown-menu';
	import * as Tooltip from '$lib/components/ui/tooltip';
	import { MoreHorizontal, Pencil, Star } from '@lucide/svelte';

	let defaultId = $derived(presetsStore.defaultPresetId);
	let renamingId = $state<string | null>(null);
	let renameValue = $state('');

	function startRename(id: string, current: string) {
		renamingId = id;
		renameValue = current;
	}

	function commitRename() {
		if (renamingId) presetsStore.renamePreset(renamingId, renameValue);
		renamingId = null;
	}

	function handleRenameKeydown(e: KeyboardEvent) {
		if (e.key === 'Enter') commitRename();
		if (e.key === 'Escape') renamingId = null;
	}
	import { Save, Trash2, Download, FolderOpen, Check } from '@lucide/svelte';
	import { presetsStore } from '$lib/stores/presets.svelte';

	let saveName = $state('');
	let showSaveInput = $state(false);
	let importError = $state('');

	let presets = $derived(presetsStore.presets);
	let activeId = $derived(presetsStore.activePresetId);

	function handleSave() {
		const name = saveName.trim();
		if (!name) return;
		presetsStore.saveCurrentAsPreset(name);
		saveName = '';
		showSaveInput = false;
	}

	function handleLoad(id: string) {
		presetsStore.loadPreset(id);
	}

	function handleUpdate(id: string) {
		presetsStore.updatePreset(id);
	}

	function handleDelete(id: string) {
		presetsStore.removePreset(id);
	}

	function handleExport() {
		const json = presetsStore.exportPresets();
		const blob = new Blob([json], { type: 'application/json' });
		const url = URL.createObjectURL(blob);
		const a = document.createElement('a');
		a.href = url;
		a.download = 'chat-presets.json';
		a.click();
		URL.revokeObjectURL(url);
	}

	function handleImport() {
		const input = document.createElement('input');
		input.type = 'file';
		input.accept = '.json';
		input.onchange = async (e) => {
			const file = (e.target as HTMLInputElement).files?.[0];
			if (!file) return;
			try {
				const text = await file.text();
				presetsStore.importPresets(text);
				importError = '';
			} catch (err) {
				importError = 'Invalid preset file';
			}
		};
		input.click();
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

<ConfigSection id="preset" title="Presets" icon={Save} keywords="save load default import export config">
	<div class="flex gap-1.5">
		{#if showSaveInput}
			<Input
				placeholder="Preset name"
				bind:value={saveName}
				onkeydown={handleSaveKeydown}
				class="h-7 min-w-0 flex-1 text-xs"
				aria-label="Preset name"
			/>
			<Button
				variant="default"
				size="sm"
				class="h-7 px-2 text-[11px]"
				onclick={handleSave}
				disabled={!saveName.trim()}
			>
				Save
			</Button>
		{:else}
			<Button
				variant="outline"
				size="sm"
				class="h-7 flex-1 justify-start gap-1.5 px-2 text-[11px]"
				onclick={() => (showSaveInput = true)}
			>
				<Save class="h-3 w-3" /> Save current config
			</Button>
			<!-- BOTH, ALWAYS. `Upload` alone read as "share this" and did the
			     opposite, and hiding export until a preset exists meant the only
			     icon a new user saw was the misleading one. -->
			<Button
				variant="ghost"
				size="icon"
				class="h-7 w-7"
				onclick={handleImport}
				aria-label="Import presets"
			>
				<FolderOpen class="h-3.5 w-3.5" />
			</Button>
			<Button
				variant="ghost"
				size="icon"
				class="h-7 w-7"
				onclick={handleExport}
				disabled={presets.length === 0}
				aria-label="Export presets"
			>
				<Download class="h-3.5 w-3.5" />
			</Button>
		{/if}
	</div>

	{#if importError}
		<p class="text-[10px] text-destructive">{importError}</p>
	{/if}

	<!-- Preset list -->
	{#if presets.length > 0}
		<div class="space-y-1">
			{#each presets as preset (preset.id)}
				<div
					class="group flex items-center gap-1.5 rounded-md border p-1.5 {activeId === preset.id
						? 'border-primary/50 bg-primary/5'
						: 'bg-background'}"
					data-testid="preset-row"
				>
					{#if renamingId === preset.id}
						<Input
							bind:value={renameValue}
							onkeydown={handleRenameKeydown}
							onblur={commitRename}
							class="h-6 min-w-0 flex-1 text-xs"
							aria-label="Preset name"
						/>
					{:else}
						<Tooltip.Provider delayDuration={400}>
							<Tooltip.Root>
								<Tooltip.Trigger
									class="min-w-0 flex-1 truncate text-left text-xs font-medium hover:text-primary"
									onclick={() => handleLoad(preset.id)}
								>
									{#if activeId === preset.id}
										<Check class="mr-0.5 inline h-3 w-3 text-primary" />
									{/if}
									{preset.name}
								</Tooltip.Trigger>
								<Tooltip.Content side="left" class="max-w-xs break-all">
									{preset.name}
								</Tooltip.Content>
							</Tooltip.Root>
						</Tooltip.Provider>

						{#if defaultId === preset.id}
							<Badge
								variant="secondary"
								class="h-4 shrink-0 px-1 text-[9px] font-normal"
								data-testid="preset-default-badge">default</Badge
							>
						{/if}

						<!-- EVERY ACTION IN ONE MENU. Save, rename and set-default were
						     three hover-only icons of different sizes; a menu is one
						     target, always visible, and it names what it does. -->
						<DropdownMenu.Root>
							<DropdownMenu.Trigger>
								{#snippet child({ props })}
									<Button
										{...props}
										variant="ghost"
										size="icon"
										class="h-6 w-6 shrink-0"
										aria-label="Preset options"
										data-testid="preset-menu"
									>
										<MoreHorizontal class="h-3.5 w-3.5" />
									</Button>
								{/snippet}
							</DropdownMenu.Trigger>
							<DropdownMenu.Content align="end" class="w-48">
								<DropdownMenu.Item onclick={() => handleLoad(preset.id)}>
									<Check class="mr-2 h-3.5 w-3.5" /> Load
								</DropdownMenu.Item>
								<DropdownMenu.Item onclick={() => handleUpdate(preset.id)}>
									<Save class="mr-2 h-3.5 w-3.5" /> Save current into this
								</DropdownMenu.Item>
								<DropdownMenu.Item onclick={() => startRename(preset.id, preset.name)}>
									<Pencil class="mr-2 h-3.5 w-3.5" /> Rename
								</DropdownMenu.Item>
								<DropdownMenu.Item
									onclick={() =>
										presetsStore.setDefaultPreset(defaultId === preset.id ? null : preset.id)}
								>
									<Star class="mr-2 h-3.5 w-3.5" />
									{defaultId === preset.id ? 'Clear default' : 'Set as default'}
								</DropdownMenu.Item>
								<DropdownMenu.Separator />
								<DropdownMenu.Item
									class="text-destructive data-highlighted:text-destructive"
									onclick={() => handleDelete(preset.id)}
								>
									<Trash2 class="mr-2 h-3.5 w-3.5" /> Delete
								</DropdownMenu.Item>
							</DropdownMenu.Content>
						</DropdownMenu.Root>
					{/if}
				</div>
			{/each}
		</div>
	{:else}
		<p class="text-[10px] text-muted-foreground/70">No saved presets</p>
	{/if}
</ConfigSection>
