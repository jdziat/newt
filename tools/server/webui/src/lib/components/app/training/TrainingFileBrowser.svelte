<script lang="ts">
	import { Folder, File, ChevronRight, X } from '@lucide/svelte';
	import { TrainingService } from '$lib/services/training';

	interface Props {
		open: boolean;
		onSelect: (path: string) => void;
		onClose: () => void;
	}

	let { open, onSelect, onClose }: Props = $props();

	let currentPath = $state('');
	let entries = $state<
		Array<{ name: string; type: 'file' | 'dir'; size: number; modified: number }>
	>([]);
	let loading = $state(false);
	let error = $state<string | null>(null);

	$effect(() => {
		if (open) loadDir('');
	});

	async function loadDir(dir: string) {
		loading = true;
		error = null;
		try {
			const result = await TrainingService.listFiles(dir || undefined);
			currentPath = result.path;
			entries = result.entries;
		} catch (e) {
			error = e instanceof Error ? e.message : 'Failed to load directory';
		} finally {
			loading = false;
		}
	}

	function navigateUp() {
		const parent = currentPath.split('/').slice(0, -1).join('/') || '/';
		loadDir(parent);
	}

	function handleClick(entry: (typeof entries)[0]) {
		if (entry.type === 'dir') {
			loadDir(currentPath + '/' + entry.name);
		} else {
			onSelect(currentPath + '/' + entry.name);
			onClose();
		}
	}

	function formatSize(bytes: number): string {
		if (bytes < 1024) return `${bytes} B`;
		if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
		return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
	}

	// Breadcrumb segments
	let breadcrumbs = $derived(currentPath ? currentPath.split('/').filter(Boolean) : []);
</script>

{#if open}
	<!-- svelte-ignore a11y_no_static_element_interactions -->
	<div
		class="fixed inset-0 z-50 flex items-center justify-center bg-black/50"
		onclick={onClose}
	>
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div
			class="max-h-[70vh] w-full max-w-lg overflow-hidden rounded-lg border bg-card shadow-xl"
			onclick={(e) => e.stopPropagation()}
		>
			<!-- Header -->
			<div class="flex items-center justify-between border-b px-4 py-3">
				<h3 class="text-sm font-semibold">Select Training File</h3>
				<button type="button" class="rounded p-1 hover:bg-accent" onclick={onClose}>
					<X class="h-4 w-4" />
				</button>
			</div>

			<!-- Breadcrumb -->
			<div class="flex items-center gap-1 overflow-x-auto border-b px-4 py-2 text-xs">
				<button
					type="button"
					class="text-muted-foreground hover:text-foreground"
					onclick={() => loadDir('/')}
				>
					/
				</button>
				{#each breadcrumbs as segment, i}
					<ChevronRight class="h-3 w-3 shrink-0 text-muted-foreground" />
					<button
						type="button"
						class="shrink-0 text-muted-foreground hover:text-foreground"
						onclick={() => loadDir('/' + breadcrumbs.slice(0, i + 1).join('/'))}
					>
						{segment}
					</button>
				{/each}
			</div>

			<!-- Content -->
			<div class="max-h-[50vh] overflow-y-auto">
				{#if loading}
					<div class="flex items-center justify-center py-8 text-sm text-muted-foreground">
						Loading...
					</div>
				{:else if error}
					<div class="p-4 text-sm text-destructive">{error}</div>
				{:else}
					<!-- Parent directory -->
					{#if currentPath !== '/'}
						<button
							type="button"
							class="flex w-full items-center gap-2 px-4 py-2 text-sm hover:bg-accent"
							onclick={navigateUp}
						>
							<Folder class="h-4 w-4 text-muted-foreground" />
							<span class="text-muted-foreground">..</span>
						</button>
					{/if}

					{#each entries as entry}
						<button
							type="button"
							class="flex w-full items-center gap-2 px-4 py-2 text-sm hover:bg-accent"
							onclick={() => handleClick(entry)}
						>
							{#if entry.type === 'dir'}
								<Folder class="h-4 w-4 text-blue-400" />
							{:else}
								<File class="h-4 w-4 text-muted-foreground" />
							{/if}
							<span class="flex-1 truncate text-left">{entry.name}</span>
							{#if entry.type === 'file'}
								<span class="text-[10px] text-muted-foreground"
									>{formatSize(entry.size)}</span
								>
							{/if}
						</button>
					{/each}

					{#if entries.length === 0}
						<div class="py-8 text-center text-sm text-muted-foreground">
							Empty directory
						</div>
					{/if}
				{/if}
			</div>
		</div>
	</div>
{/if}
