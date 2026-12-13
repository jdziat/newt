<script lang="ts">
	import { ChevronDown, ChevronUp, Download, Check, Loader2, ArrowDownToLine, Heart } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import { hfStore } from '$lib/stores/huggingface.svelte';
	import { formatCompactNumber, formatFileSize } from '$lib/utils/formatters';
	import type { HFModelSearchResult } from '$lib/types';

	let { model }: { model: HFModelSearchResult } = $props();

	let isExpanded = $derived(hfStore.expandedRepo === model.id);
	let files = $derived(hfStore.repoFiles.get(model.id) ?? []);
	let loadingFiles = $derived(hfStore.loadingFiles.has(model.id));

	function toggleExpand() {
		hfStore.fetchFiles(model.id);
	}

	function downloadFile(filename: string) {
		hfStore.download(model.id, filename);
	}

	function isDownloading(filename: string): boolean {
		return hfStore.downloading.get(`${model.id}/${filename}`) ?? false;
	}

	function isDownloaded(filename: string): boolean {
		return hfStore.downloadResults.has(`${model.id}/${filename}`) || hfStore.isFileDownloaded(model.id, filename);
	}

	function getProgress(filename: string) {
		return hfStore.getDownloadProgress(model.id, filename);
	}
</script>

<div class="rounded-lg border bg-card transition-colors hover:bg-accent/30">
	<!-- Card header (always visible) -->
	<button
		class="flex w-full items-center gap-3 p-4 text-left"
		onclick={toggleExpand}
	>
		<div class="min-w-0 flex-1">
			<div class="flex items-center gap-2">
				<h3 class="truncate font-medium">{model.id}</h3>
				{#if model.pipeline_tag}
					<span class="shrink-0 rounded-full bg-primary/10 px-2 py-0.5 text-xs text-primary">
						{model.pipeline_tag}
					</span>
				{/if}
			</div>
			{#if model.author}
				<p class="text-sm text-muted-foreground">{model.author}</p>
			{/if}
		</div>

		<!-- Stats -->
		<div class="flex shrink-0 items-center gap-4 text-sm text-muted-foreground">
			<span class="flex items-center gap-1" title="{model.downloads} downloads">
				<ArrowDownToLine class="h-3.5 w-3.5" />
				{formatCompactNumber(model.downloads)}
			</span>
			<span class="flex items-center gap-1" title="{model.likes} likes">
				<Heart class="h-3.5 w-3.5" />
				{formatCompactNumber(model.likes)}
			</span>
		</div>

		<!-- Expand icon -->
		<div class="shrink-0 text-muted-foreground">
			{#if isExpanded}
				<ChevronUp class="h-4 w-4" />
			{:else}
				<ChevronDown class="h-4 w-4" />
			{/if}
		</div>
	</button>

	<!-- Expanded file list -->
	{#if isExpanded}
		<div class="border-t px-4 pb-4 pt-3">
			{#if loadingFiles}
				<div class="flex items-center gap-2 py-4 text-sm text-muted-foreground">
					<Loader2 class="h-4 w-4 animate-spin" />
					Loading files...
				</div>
			{:else if files.length > 0}
				<div class="space-y-1.5">
					<p class="mb-2 text-xs font-medium text-muted-foreground">
						{files.length} GGUF file{files.length !== 1 ? 's' : ''}
					</p>
					{#each files as filename}
						<div class="flex items-center justify-between gap-3 rounded-md bg-muted/50 px-3 py-2">
							<span class="min-w-0 truncate font-mono text-xs">{filename}</span>
							<div class="shrink-0">
								{#if isDownloaded(filename)}
									<span class="flex items-center gap-1 text-xs text-green-600 dark:text-green-400">
										<Check class="h-3.5 w-3.5" />
										Downloaded
									</span>
								{:else if isDownloading(filename)}
									{@const progress = getProgress(filename)}
									{#if progress && progress.bytes_total > 0}
										<div class="flex items-center gap-2">
											<span class="text-xs text-muted-foreground">
												{formatFileSize(progress.bytes_downloaded)} / {formatFileSize(progress.bytes_total)}
											</span>
											<div class="h-1.5 w-24 overflow-hidden rounded-full bg-muted">
												<div
													class="h-full rounded-full bg-primary transition-all duration-300"
													style="width: {Math.round(progress.progress * 100)}%"
												></div>
											</div>
											<span class="text-xs font-medium">
												{Math.round(progress.progress * 100)}%
											</span>
										</div>
									{:else}
										<Button variant="ghost" size="sm" class="h-7 px-2" disabled>
											<Loader2 class="mr-1 h-3.5 w-3.5 animate-spin" />
											Starting...
										</Button>
									{/if}
								{:else}
									<Button
										variant="outline"
										size="sm"
										class="h-7 px-2"
										onclick={() => downloadFile(filename)}
									>
										<Download class="mr-1 h-3.5 w-3.5" />
										Download
									</Button>
								{/if}
							</div>
						</div>
					{/each}
				</div>
			{:else}
				<p class="py-4 text-sm text-muted-foreground">No GGUF files found in this repository</p>
			{/if}
		</div>
	{/if}
</div>
