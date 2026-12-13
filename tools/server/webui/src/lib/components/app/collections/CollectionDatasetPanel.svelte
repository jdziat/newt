<script lang="ts">
	import { onDestroy } from 'svelte';
	import { Upload, FileText, CheckCircle, XCircle, Database } from '@lucide/svelte';
	import { toast } from 'svelte-sonner';
	import { Button } from '$lib/components/ui/button';
	import { Skeleton } from '$lib/components/ui/skeleton';
	import ChatFormFileInputInvisible from '$lib/components/app/chat/ChatForm/ChatFormFileInputInvisible.svelte';
	import { activeCollection } from '$lib/stores/collections.svelte';
	import { CollectionsService } from '$lib/services/collections';
	import { validateDatasetJsonl } from '$lib/utils/collections-jsonl';
	import type { Dataset } from '$lib/types/collections';

	// ── State ──────────────────────────────────────────────────────────────────

	let jsonlText = $state('');
	let fileInputRef = $state<ReturnType<typeof ChatFormFileInputInvisible> | null>(null);
	let uploading = $state(false);
	let datasets = $state<Dataset[]>([]);
	let loadingDatasets = $state(false);
	let datasetError = $state('');
	let listRevision = 0;
	let draftRevision = 0;
	let disposed = false;
	onDestroy(() => {
		disposed = true;
		listRevision++;
	});

	let active = $derived(activeCollection());

	// Live validation result (recomputed whenever text changes)
	let validation = $derived(validateDatasetJsonl(jsonlText));

	// ── Dataset list ───────────────────────────────────────────────────────────

	async function loadDatasets(collectionId: string) {
		const revision = ++listRevision;
		const current = () => !disposed && revision === listRevision && active?.id === collectionId;
		loadingDatasets = true;
		datasetError = '';
		try {
			const result = await CollectionsService.listDatasets(collectionId);
			if (current()) datasets = result;
		} catch (err) {
			if (current()) datasetError = err instanceof Error ? err.message : 'Failed to load datasets';
		} finally {
			if (current()) loadingDatasets = false;
		}
	}

	// Reload the dataset list whenever the active collection changes.
	// $effect runs on mount AND on every active-collection change, so it fully
	// covers the initial load — no separate onMount (which would double-fetch).
	$effect(() => {
		const id = active?.id;
		listRevision++;
		datasets = [];
		datasetError = '';
		loadingDatasets = false;
		if (id) void loadDatasets(id);
	});

	// ── File picker ────────────────────────────────────────────────────────────

	async function handleFileSelect(files: File[]) {
		const file = files[0];
		if (!file) return;
		const revision = ++draftRevision;
		const collectionId = active?.id;
		try {
			const text = await file.text();
			if (!disposed && revision === draftRevision && collectionId === active?.id) jsonlText = text;
		} catch {
			toast.error('Failed to read file');
		}
	}

	// ── Upload ─────────────────────────────────────────────────────────────────

	async function handleUpload() {
		const id = active?.id;
		if (!id || !validation.ok || uploading) return;

		const text = jsonlText;
		const revision = draftRevision;
		const summary = validation;
		const collectionName = active?.name ?? id;
		uploading = true;
		try {
			await CollectionsService.uploadDataset(id, text);
			toast.success(
				`Dataset uploaded to ${collectionName} — ${summary.nSeries} series, ${summary.nTargets} points`
			);
			if (!disposed && active?.id === id) {
				if (draftRevision === revision) jsonlText = '';
				await loadDatasets(id);
			}
		} catch (err) {
			const msg = err instanceof Error ? err.message : 'Upload failed';
			toast.error(msg);
		} finally {
			uploading = false;
		}
	}

	// ── Formatters ─────────────────────────────────────────────────────────────

	function formatDate(ts: number | undefined): string {
		if (ts === undefined) return '—';
		return new Date(ts * 1000).toLocaleString(undefined, {
			month: 'short',
			day: 'numeric',
			hour: '2-digit',
			minute: '2-digit'
		});
	}

	function shortId(id: string): string {
		return id.length > 12 ? id.slice(0, 8) + '…' : id;
	}
</script>

<div class="flex flex-col gap-6" data-testid="collection-dataset-panel">
	<!-- ── Upload section ─────────────────────────────────────────────────── -->
	<div class="rounded-lg border bg-card p-4">
		<div class="mb-3 flex items-center gap-2">
			<Upload class="h-4 w-4 text-muted-foreground" />
			<h3 class="text-sm font-semibold">Upload Dataset</h3>
		</div>

		<p class="mb-3 text-xs text-muted-foreground">
			Paste JSONL below or pick a <code>.jsonl</code> / <code>.txt</code> file. Each line is one
			target series:
			<code>&lbrace;"id":"t0","values":[…], "covariates"?:[…]&rbrace;</code>.
		</p>

		<!-- Textarea + file button row -->
		<div class="mb-3 flex flex-col gap-2">
			<div class="flex items-center gap-2">
				<Button
					size="sm"
					variant="outline"
					onclick={() => fileInputRef?.click()}
					data-testid="pick-file-btn"
				>
					<FileText class="mr-1.5 h-3.5 w-3.5" />
					Pick file
				</Button>
				{#if jsonlText}
					<button
						type="button"
						class="text-xs text-muted-foreground underline-offset-2 hover:underline"
						onclick={() => {
							draftRevision++;
							jsonlText = '';
						}}
					>
						Clear
					</button>
				{/if}
			</div>

			<textarea
				class="min-h-[120px] w-full resize-y rounded-md border bg-background px-3 py-2 font-mono text-xs placeholder:text-muted-foreground/50 focus:ring-1 focus:ring-ring focus:outline-none"
				placeholder={'{"id":"t0","values":[1.0, 2.5, 3.1], "covariates":[{"role":"past_covariate","values":[0,1,0]}]}\n{"id":"t1","values":[4.0, null, 6.0]}'}
				bind:value={jsonlText}
				oninput={() => draftRevision++}
				aria-label="Dataset JSONL"
				data-testid="jsonl-textarea"
			></textarea>
		</div>

		<!-- Validation preview -->
		{#if jsonlText.trim()}
			<div
				class="mb-3 rounded-md border px-3 py-2 text-xs {validation.ok
					? 'border-green-500/30 bg-green-500/5 text-green-700 dark:text-green-400'
					: 'border-destructive/30 bg-destructive/5 text-destructive'}"
				data-testid="validation-preview"
			>
				{#if validation.ok}
					<div class="flex items-center gap-1.5">
						<CheckCircle class="h-3.5 w-3.5 shrink-0" />
						<span>
							Valid — <strong>{validation.nSeries}</strong> series,
							<strong>{validation.nTargets}</strong> total points
						</span>
					</div>
				{:else}
					<div class="flex items-start gap-1.5">
						<XCircle class="mt-0.5 h-3.5 w-3.5 shrink-0" />
						<div>
							<p class="font-medium">
								{validation.errors.length} validation error{validation.errors.length === 1
									? ''
									: 's'}
								{#if validation.nSeries > 0}
									({validation.nSeries} series parsed so far)
								{/if}
							</p>
							<ul class="mt-1 space-y-0.5 pl-2">
								{#each validation.errors.slice(0, 8) as err (err)}
									<li class="text-[11px]">• {err}</li>
								{/each}
								{#if validation.errors.length > 8}
									<li class="text-[11px] italic">
										… and {validation.errors.length - 8} more
									</li>
								{/if}
							</ul>
						</div>
					</div>
				{/if}
			</div>
		{/if}

		<!-- Upload button -->
		<Button
			size="sm"
			onclick={handleUpload}
			disabled={!active || !validation.ok || !jsonlText.trim() || uploading}
			data-testid="upload-btn"
		>
			<Upload class="mr-1.5 h-3.5 w-3.5" />
			{uploading ? 'Uploading…' : 'Upload'}
		</Button>

		{#if !active}
			<p class="mt-2 text-xs text-muted-foreground">Select a collection first.</p>
		{/if}
	</div>

	<!-- ── Dataset list ───────────────────────────────────────────────────── -->
	<div class="rounded-lg border bg-card p-4">
		<div class="mb-3 flex items-center gap-2">
			<Database class="h-4 w-4 text-muted-foreground" />
			<h3 class="text-sm font-semibold">Datasets</h3>
			{#if !loadingDatasets && datasets.length > 0}
				<span class="ml-auto text-xs text-muted-foreground"
					>{datasets.length} dataset{datasets.length === 1 ? '' : 's'}</span
				>
			{/if}
		</div>

		{#if loadingDatasets}
			<!-- Skeleton rows -->
			<div class="space-y-2" data-testid="datasets-skeleton">
				{#each [1, 2, 3] as n (n)}
					<Skeleton class="h-8 w-full" />
				{/each}
			</div>
		{:else if datasetError}
			<div role="alert" class="space-y-2 py-3 text-sm text-destructive">
				<p>{datasetError}</p>
				<Button variant="outline" size="sm" onclick={() => active && loadDatasets(active.id)}
					>Retry dataset list</Button
				>
			</div>
		{:else if datasets.length === 0}
			<p class="py-6 text-center text-sm text-muted-foreground" data-testid="datasets-empty">
				No datasets yet — upload one above.
			</p>
		{:else}
			<div class="overflow-x-auto rounded-md border" data-testid="datasets-table">
				<table class="w-full text-xs">
					<thead>
						<tr class="border-b bg-muted/30 text-left text-muted-foreground">
							<th class="px-3 py-2 font-medium">ID</th>
							<th class="px-3 py-2 font-medium">Series</th>
							<th class="px-3 py-2 font-medium">Points</th>
							<th class="px-3 py-2 font-medium">Length range</th>
							<th class="px-3 py-2 font-medium">Created</th>
						</tr>
					</thead>
					<tbody class="divide-y">
						{#each datasets as ds (ds.id)}
							<tr class="hover:bg-muted/10" data-testid="dataset-row-{ds.id}">
								<td class="px-3 py-2 font-mono text-[11px] text-muted-foreground" title={ds.id}>
									{shortId(ds.id)}
								</td>
								<td class="px-3 py-2 tabular-nums">{ds.n_series}</td>
								<td class="px-3 py-2 tabular-nums">{ds.n_points.toLocaleString()}</td>
								<td class="px-3 py-2 tabular-nums">
									{ds.stats.length_min}–{ds.stats.length_max}
								</td>
								<td class="px-3 py-2 text-muted-foreground">{formatDate(ds.created_at)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		{/if}
	</div>
</div>

<!-- Hidden file input -->
<ChatFormFileInputInvisible
	bind:this={fileInputRef}
	multiple={false}
	onFileSelect={handleFileSelect}
/>
