<script lang="ts">
	import { ChevronDown, Search, X, Loader2, Check } from '@lucide/svelte';
	import { formatFileSize } from '$lib/utils';
	import { diffusionDisplayName } from '$lib/utils/model-names';
	import type { DiffusionModelInfo } from '$lib/types';

	interface Props {
		models: DiffusionModelInfo[];
		selected: DiffusionModelInfo | null;
		loading?: boolean;
		disabled?: boolean;
		placeholder?: string;
		onSelect: (model: DiffusionModelInfo) => void;
		onUnload?: () => void;
	}

	let {
		models,
		selected,
		loading = false,
		disabled = false,
		placeholder = 'Select a model...',
		onSelect,
		onUnload
	}: Props = $props();

	let open = $state(false);
	let searchQuery = $state('');
	let dropdownRef: HTMLDivElement | undefined = $state();
	let searchInputRef: HTMLInputElement | undefined = $state();

	let filteredModels = $derived(
		searchQuery.trim()
			? models.filter((m) => {
					const q = searchQuery.toLowerCase();
					const name = getModelName(m).toLowerCase();
					const arch = m.architecture.toLowerCase();
					return name.includes(q) || m.id.toLowerCase().includes(q) || arch.includes(q);
				})
			: models
	);

	// P3-6: one implementation, in $lib/utils/model-names, alongside the
	// function that returns the id the API actually needs. This was one of
	// three hand-written copies of the same regex.
	const getModelName = diffusionDisplayName;

	function toggleDropdown() {
		if (disabled || loading) return;
		open = !open;
		if (open) {
			searchQuery = '';
			// Focus search input after dropdown opens
			requestAnimationFrame(() => {
				searchInputRef?.focus();
			});
		}
	}

	function handleSelect(model: DiffusionModelInfo) {
		onSelect(model);
		open = false;
		searchQuery = '';
	}

	function handleUnload() {
		onUnload?.();
		open = false;
		searchQuery = '';
	}

	function handleClickOutside(event: MouseEvent) {
		if (dropdownRef && !dropdownRef.contains(event.target as Node)) {
			open = false;
			searchQuery = '';
		}
	}

	function handleKeydown(event: KeyboardEvent) {
		if (event.key === 'Escape') {
			open = false;
			searchQuery = '';
		}
	}

	$effect(() => {
		if (open) {
			document.addEventListener('click', handleClickOutside, true);
			document.addEventListener('keydown', handleKeydown);
		}

		return () => {
			document.removeEventListener('click', handleClickOutside, true);
			document.removeEventListener('keydown', handleKeydown);
		};
	});
</script>

<div class="relative" bind:this={dropdownRef}>
	<!-- Trigger button -->
	<button
		type="button"
		class="flex h-9 w-full items-center justify-between rounded-md border border-input bg-background px-3 py-2 text-sm shadow-sm transition-colors hover:bg-accent hover:text-accent-foreground focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50"
		{disabled}
		onclick={toggleDropdown}
	>
		<span class="truncate {selected ? '' : 'text-muted-foreground'}">
			{#if loading}
				<span class="flex items-center gap-2">
					<Loader2 class="h-3.5 w-3.5 animate-spin" />
					Loading...
				</span>
			{:else if selected}
				{getModelName(selected)}
			{:else}
				{placeholder}
			{/if}
		</span>
		<ChevronDown class="ml-2 h-4 w-4 shrink-0 opacity-50" />
	</button>

	<!-- Dropdown panel -->
	{#if open}
		<div class="absolute right-0 z-50 mt-1 w-full min-w-0 rounded-md border bg-popover shadow-lg">
			<!-- Search input -->
			<div class="border-b p-2">
				<div class="flex items-center gap-2 rounded-md border bg-background px-2">
					<Search class="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
					<input
						bind:this={searchInputRef}
						bind:value={searchQuery}
						type="text"
						placeholder="Search models..."
						class="h-8 w-full bg-transparent text-sm outline-none placeholder:text-muted-foreground"
					/>
					{#if searchQuery}
						<button
							type="button"
							class="shrink-0 text-muted-foreground hover:text-foreground"
							onclick={() => (searchQuery = '')}
						>
							<X class="h-3.5 w-3.5" />
						</button>
					{/if}
				</div>
			</div>

			<!-- Model list -->
			<div class="max-h-[300px] overflow-y-auto p-1">
				<!-- Unload option -->
				{#if selected && onUnload}
					<button
						type="button"
						class="flex w-full items-center gap-2 rounded-sm px-2 py-1.5 text-sm text-destructive hover:bg-destructive/10"
						onclick={handleUnload}
					>
						<X class="h-3.5 w-3.5" />
						Unload current model
					</button>
					<div class="my-1 border-t"></div>
				{/if}

				{#if filteredModels.length === 0}
					<div class="px-2 py-4 text-center text-sm text-muted-foreground">
						{searchQuery ? 'No models match your search' : 'No models available'}
					</div>
				{:else}
					{#each filteredModels as model (model.id)}
						<button
							type="button"
							class="flex w-full items-start gap-2 rounded-sm px-2 py-2 text-left text-sm hover:bg-accent hover:text-accent-foreground {selected?.id ===
							model.id
								? 'bg-accent/50'
								: ''}"
							onclick={() => handleSelect(model)}
						>
							<!-- Checkmark for selected -->
							<div class="mt-0.5 w-4 shrink-0">
								{#if selected?.id === model.id}
									<Check class="h-3.5 w-3.5 text-primary" />
								{/if}
							</div>

							<!-- Model info -->
							<div class="min-w-0 flex-1">
								<div class="flex items-center gap-2">
									<span class="truncate font-medium">{getModelName(model)}</span>
									{#if model.status === 'loaded'}
										<span
											class="shrink-0 rounded-full bg-green-500/20 px-1.5 py-0.5 text-[10px] font-medium text-green-400"
										>
											loaded
										</span>
									{:else if model.status === 'loading'}
										<span
											class="shrink-0 rounded-full bg-yellow-500/20 px-1.5 py-0.5 text-[10px] font-medium text-yellow-400"
										>
											loading
										</span>
									{/if}
								</div>
								<div class="mt-0.5 flex items-center gap-2 text-xs text-muted-foreground">
									{#if model.architecture}
										<span>{model.architecture}</span>
									{/if}
									{#if model.quantization}
										<span class="rounded bg-muted px-1 py-0.5 text-[10px]"
											>{model.quantization}</span
										>
									{/if}
									{#if model.size_bytes > 0}
										<span>{formatFileSize(model.size_bytes)}</span>
									{/if}
								</div>
							</div>
						</button>
					{/each}
				{/if}
			</div>
		</div>
	{/if}
</div>
