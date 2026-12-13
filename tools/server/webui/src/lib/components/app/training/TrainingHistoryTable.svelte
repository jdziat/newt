<script lang="ts">
	import { Eye, ChevronDown, ChevronRight } from '@lucide/svelte';
	import * as Select from '$lib/components/ui/select';

	const STATUS_FILTERS = [
		{ value: '', label: 'All Statuses' },
		{ value: 'completed', label: 'Completed' },
		{ value: 'failed', label: 'Failed' },
		{ value: 'running', label: 'Running' },
		{ value: 'queued', label: 'Queued' },
		{ value: 'cancelled', label: 'Cancelled' }
	] as const;
	import { TrainingService } from '$lib/services/training';
	import { trainingStore } from '$lib/stores/training.svelte';
	import type { TrainingJob } from '$lib/types/training';

	let jobs = $state<TrainingJob[]>([]);
	let total = $state(0);
	let loading = $state(false);
	let error = $state<string | null>(null);

	// Filters
	let filterStatus = $state('');
	let filterSweep = $state('');
	let searchText = $state('');
	let sortBy = $state('created_at');
	let offset = $state(0);
	const limit = 25;

	// Expanded row
	let expandedId = $state<string | null>(null);

	// Comparison checkboxes
	let selectedIds = $derived(trainingStore.comparisonJobIds);

	async function fetchJobs() {
		loading = true;
		error = null;
		try {
			const result = await TrainingService.listJobs({
				status: filterStatus || undefined,
				sweep_id: filterSweep || undefined,
				sort: sortBy,
				limit,
				offset
			});
			jobs = result.data;
			total = result.total;
		} catch (e) {
			error = e instanceof Error ? e.message : 'Failed to fetch jobs';
		} finally {
			loading = false;
		}
	}

	// Initial fetch
	$effect(() => {
		fetchJobs();
	});

	// Re-fetch on filter changes
	$effect(() => {
		// Access reactive dependencies
		filterStatus;
		filterSweep;
		sortBy;
		offset;
		fetchJobs();
	});

	let filteredJobs = $derived(
		searchText
			? jobs.filter(
					(j) =>
						j.id.includes(searchText) ||
						j.params.data_path?.includes(searchText) ||
						j.sweep_id?.includes(searchText)
				)
			: jobs
	);

	function statusBadge(status: string): string {
		switch (status) {
			case 'running':
				return 'bg-blue-500/10 text-blue-500';
			case 'completed':
				return 'bg-green-500/10 text-green-500';
			case 'failed':
				return 'bg-red-500/10 text-red-500';
			case 'cancelled':
				return 'bg-yellow-500/10 text-yellow-500';
			case 'queued':
				return 'bg-amber-500/10 text-amber-500';
			default:
				return 'bg-muted text-muted-foreground';
		}
	}

	function formatDuration(job: TrainingJob): string {
		if (!job.started_at) return '--';
		const end = job.completed_at ?? Math.floor(Date.now() / 1000);
		const seconds = end - job.started_at;
		if (seconds < 60) return `${seconds}s`;
		if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
		return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`;
	}

	function formatDate(ts: number): string {
		return new Date(ts * 1000).toLocaleDateString(undefined, {
			month: 'short',
			day: 'numeric',
			hour: '2-digit',
			minute: '2-digit'
		});
	}

	function toggleSort(col: string) {
		sortBy = sortBy === col ? 'created_at' : col;
		offset = 0;
	}

	function toggleExpand(id: string) {
		expandedId = expandedId === id ? null : id;
	}

	function toggleComparison(id: string) {
		trainingStore.toggleComparison(id);
	}

	let hasMore = $derived(offset + limit < total);
</script>

<div class="space-y-3">
	<!-- Filter bar -->
	<div class="flex flex-wrap items-center gap-2">
		<!-- P3-8: the third native dropdown on the training surface. -->
		<Select.Root type="single" bind:value={filterStatus}>
			<Select.Trigger aria-label="Filter by status" class="h-auto w-[140px] py-1 text-xs">
				{STATUS_FILTERS.find((f) => f.value === filterStatus)?.label ?? 'All Statuses'}
			</Select.Trigger>
			<Select.Content>
				{#each STATUS_FILTERS as f (f.value)}
					<Select.Item value={f.value}>{f.label}</Select.Item>
				{/each}
			</Select.Content>
		</Select.Root>

		<input
			type="text"
			placeholder="Search..."
			bind:value={searchText}
			class="rounded border bg-background px-2 py-1 text-xs placeholder:text-muted-foreground/50"
		/>

		{#if selectedIds.length >= 2}
			<span class="ml-auto text-xs text-muted-foreground"
				>{selectedIds.length} selected for comparison</span
			>
		{/if}
	</div>

	{#if error}
		<div
			class="rounded border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive"
		>
			{error}
		</div>
	{/if}

	<!-- Table -->
	<div class="overflow-x-auto rounded-lg border">
		<table class="w-full text-sm">
			<thead>
				<tr class="border-b bg-muted/30 text-left text-xs text-muted-foreground">
					<th class="w-8 px-3 py-2"></th>
					<th class="px-3 py-2">Status</th>
					<th
						class="cursor-pointer px-3 py-2 hover:text-foreground"
						onclick={() => toggleSort('created_at')}
					>
						Created {sortBy === 'created_at' ? '↓' : ''}
					</th>
					<th
						class="cursor-pointer px-3 py-2 hover:text-foreground"
						onclick={() => toggleSort('duration')}
					>
						Duration {sortBy === 'duration' ? '↓' : ''}
					</th>
					<th
						class="cursor-pointer px-3 py-2 hover:text-foreground"
						onclick={() => toggleSort('loss')}
					>
						Loss {sortBy === 'loss' ? '↑' : ''}
					</th>
					<th class="px-3 py-2">Eval Loss</th>
					<th class="px-3 py-2">LR</th>
					<th class="px-3 py-2">Rank</th>
					<th class="px-3 py-2">Epochs</th>
					<th class="px-3 py-2">Tok/s</th>
				</tr>
			</thead>
			<tbody class="divide-y">
				{#each filteredJobs as job (job.id)}
					<tr class="hover:bg-muted/20 {expandedId === job.id ? 'bg-muted/10' : ''}">
						<td class="px-3 py-2">
							<input
								type="checkbox"
								checked={selectedIds.includes(job.id)}
								onchange={() => toggleComparison(job.id)}
								class="accent-primary"
							/>
						</td>
						<td class="px-3 py-2">
							<span
								class="inline-flex rounded px-1.5 py-0.5 text-[10px] font-medium capitalize {statusBadge(
									job.status
								)}"
							>
								{job.status}
							</span>
						</td>
						<td class="px-3 py-2 text-xs tabular-nums">{formatDate(job.created_at)}</td>
						<td class="px-3 py-2 text-xs tabular-nums">{formatDuration(job)}</td>
						<td class="px-3 py-2 text-xs font-medium tabular-nums">
							{job.metrics?.loss?.toFixed(4) ?? '--'}
						</td>
						<td class="px-3 py-2 text-xs tabular-nums">
							{job.metrics?.eval_loss?.toFixed(4) ?? '--'}
						</td>
						<td class="px-3 py-2 text-xs tabular-nums">
							{job.params.learning_rate?.toExponential(1) ?? '--'}
						</td>
						<td class="px-3 py-2 text-xs tabular-nums">
							{job.params.use_lora ? `r${job.params.lora_rank}` : 'Full'}
						</td>
						<td class="px-3 py-2 text-xs tabular-nums">{job.params.epochs}</td>
						<td class="px-3 py-2 text-xs tabular-nums">
							{job.metrics?.tokens_per_second?.toFixed(0) ?? '--'}
						</td>
					</tr>

					<!-- Expand row for detail -->
					{#if expandedId === job.id}
						<tr class="bg-muted/5">
							<td colspan="10" class="px-6 py-3">
								<div class="grid grid-cols-2 gap-4 text-xs">
									<div>
										<p class="mb-1 font-medium text-muted-foreground">Config</p>
										<pre
											class="overflow-x-auto rounded bg-muted/30 p-2 text-[10px]">{JSON.stringify(
												job.params,
												null,
												2
											)}</pre>
									</div>
									<div>
										{#if job.error}
											<p class="mb-1 font-medium text-destructive">Error</p>
											<p class="text-destructive">{job.error}</p>
										{/if}
										{#if job.saved_path}
											<p class="mb-1 font-medium text-muted-foreground">Adapter</p>
											<p class="break-all">{job.saved_path}</p>
										{/if}
										{#if job.sweep_id}
											<p class="mb-1 font-medium text-muted-foreground">Sweep</p>
											<p>{job.sweep_id}</p>
										{/if}
									</div>
								</div>
							</td>
						</tr>
					{/if}
				{/each}

				{#if filteredJobs.length === 0 && !loading}
					<tr>
						<td colspan="10" class="py-8 text-center text-sm text-muted-foreground">
							No jobs found
						</td>
					</tr>
				{/if}
			</tbody>
		</table>
	</div>

	<!-- Pagination -->
	<div class="flex items-center justify-between text-xs text-muted-foreground">
		<span>
			{#if total > 0}
				Showing {offset + 1}-{Math.min(offset + limit, total)} of {total}
			{/if}
		</span>
		<div class="flex gap-2">
			{#if offset > 0}
				<button
					type="button"
					class="rounded border px-2 py-1 hover:bg-accent"
					onclick={() => (offset = Math.max(0, offset - limit))}
				>
					Previous
				</button>
			{/if}
			{#if hasMore}
				<button
					type="button"
					class="rounded border px-2 py-1 hover:bg-accent"
					onclick={() => (offset += limit)}
				>
					Load More
				</button>
			{/if}
		</div>
	</div>
</div>
