<script lang="ts">
	import { X } from '@lucide/svelte';
	import type { TrainingSweep, TrainingJob } from '$lib/types/training';

	interface Props {
		sweep: TrainingSweep;
		jobs: TrainingJob[];
	}

	let { sweep, jobs }: Props = $props();

	// Determine which params were swept
	let sweptParamNames = $derived(Object.keys(sweep.sweep_params));
	let sweptParamCount = $derived(sweptParamNames.length);

	// Build a lookup of job params for each job
	function getSweptValue(job: TrainingJob, paramName: string): number | undefined {
		const p = job.params;
		switch (paramName) {
			case 'learning_rate':
				return p.learning_rate;
			case 'lora_rank':
				return p.lora_rank;
			case 'lora_alpha':
				return p.lora_alpha;
			case 'n_epochs':
				return p.epochs;
			case 'weight_decay':
				return p.weight_decay;
			case 'warmup_steps':
				return p.warmup_steps;
			default:
				return undefined;
		}
	}

	function getFinalLoss(job: TrainingJob): number | null {
		return job.metrics?.loss ?? null;
	}

	function getEvalLoss(job: TrainingJob): number | null {
		return job.metrics?.eval_loss ?? null;
	}

	// Sort completed jobs by loss (ascending)
	let sortedJobs = $derived.by(() => {
		return [...jobs].sort((a, b) => {
			const la = getFinalLoss(a) ?? Infinity;
			const lb = getFinalLoss(b) ?? Infinity;
			return la - lb;
		});
	});

	let bestJobId = $derived(sortedJobs.length > 0 ? sortedJobs[0].id : null);

	// Progress tracking
	let completedCount = $derived(
		jobs.filter(
			(j) => j.status === 'completed' || j.status === 'failed' || j.status === 'cancelled'
		).length
	);

	// Status badge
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
			case 'pending':
				return 'bg-muted text-muted-foreground';
			default:
				return 'bg-muted text-muted-foreground';
		}
	}

	// Heatmap for exactly 2 swept params
	let heatmapData = $derived.by(() => {
		if (sweptParamCount !== 2) return null;

		const xParam = sweptParamNames[0];
		const yParam = sweptParamNames[1];
		const xValues = [...sweep.sweep_params[xParam]].sort((a, b) => a - b);
		const yValues = [...sweep.sweep_params[yParam]].sort((a, b) => a - b);

		// Build grid cells
		const cells: Array<{
			x: number;
			y: number;
			xVal: number;
			yVal: number;
			loss: number | null;
			jobId: string | null;
			status: string;
		}> = [];

		let minLoss = Infinity;
		let maxLoss = -Infinity;

		for (let yi = 0; yi < yValues.length; yi++) {
			for (let xi = 0; xi < xValues.length; xi++) {
				// Find the job matching this combination
				const matchJob = jobs.find((j) => {
					const jx = getSweptValue(j, xParam);
					const jy = getSweptValue(j, yParam);
					return (
						jx !== undefined &&
						jy !== undefined &&
						Math.abs(jx - xValues[xi]) < 1e-10 &&
						Math.abs(jy - yValues[yi]) < 1e-10
					);
				});

				const loss = matchJob ? getFinalLoss(matchJob) : null;
				if (loss !== null && loss < minLoss) minLoss = loss;
				if (loss !== null && loss > maxLoss) maxLoss = loss;

				cells.push({
					x: xi,
					y: yi,
					xVal: xValues[xi],
					yVal: yValues[yi],
					loss,
					jobId: matchJob?.id ?? null,
					status: matchJob?.status ?? 'pending'
				});
			}
		}

		return { xParam, yParam, xValues, yValues, cells, minLoss, maxLoss };
	});

	// Color interpolation for heatmap
	function lossToColor(loss: number | null, min: number, max: number): string {
		if (loss === null) return 'hsl(0, 0%, 30%)';
		if (min === max) return 'hsl(120, 60%, 40%)';
		const t = (loss - min) / (max - min);
		// Green (low loss) to Red (high loss)
		const h = 120 * (1 - t);
		return `hsl(${h}, 60%, 40%)`;
	}

	function formatParamValue(name: string, value: number): string {
		if (name === 'learning_rate') return value.toExponential(1);
		if (name === 'lora_alpha' || name === 'weight_decay') return value.toPrecision(3);
		return String(value);
	}

	function formatParamLabel(key: string): string {
		return key
			.replace(/_/g, ' ')
			.replace(/\b\w/g, (c) => c.toUpperCase())
			.replace('Lr ', 'LR ')
			.replace('Lora ', 'LoRA ');
	}

	// Heatmap dimensions
	const CELL_SIZE = 64;
	const LABEL_PAD_X = 80;
	const LABEL_PAD_Y = 40;

	let selectedJobId = $state<string | null>(null);
	let selectedJob = $derived(
		selectedJobId ? jobs.find((j) => j.id === selectedJobId) ?? null : null
	);
</script>

<div class="space-y-4 rounded-lg border bg-card p-4">
	<!-- Header -->
	<div class="flex items-center justify-between">
		<div>
			<h3 class="text-sm font-semibold">Sweep Results</h3>
			<p class="text-xs text-muted-foreground">
				<code class="text-[10px]">{sweep.id}</code>
			</p>
		</div>
		<div class="flex items-center gap-2">
			<span
				class="inline-flex rounded px-1.5 py-0.5 text-[10px] font-medium capitalize {statusBadge(
					sweep.status
				)}"
			>
				{sweep.status}
			</span>
			<span class="text-xs tabular-nums text-muted-foreground">
				{completedCount}/{jobs.length} jobs
			</span>
		</div>
	</div>

	<!-- Progress bar -->
	{#if sweep.status === 'running' || sweep.status === 'pending'}
		<div class="h-1.5 w-full rounded-full bg-muted">
			<div
				class="h-full rounded-full bg-primary transition-all"
				style:width="{jobs.length > 0 ? (completedCount / jobs.length) * 100 : 0}%"
			></div>
		</div>
	{/if}

	<!-- Heatmap (2 swept params) -->
	{#if heatmapData}
		{@const hm = heatmapData}
		<div>
			<h4 class="mb-2 text-xs font-semibold text-muted-foreground">
				{formatParamLabel(hm.xParam)} vs {formatParamLabel(hm.yParam)}
			</h4>
			<div class="overflow-x-auto">
				<svg
					width={LABEL_PAD_X + hm.xValues.length * CELL_SIZE + 20}
					height={LABEL_PAD_Y + hm.yValues.length * CELL_SIZE + 20}
					class="mx-auto"
					role="img"
					aria-label="Sweep heatmap"
				>
					<!-- X axis labels -->
					{#each hm.xValues as xv, xi}
						<text
							x={LABEL_PAD_X + xi * CELL_SIZE + CELL_SIZE / 2}
							y={LABEL_PAD_Y - 8}
							text-anchor="middle"
							class="fill-muted-foreground text-[10px]"
						>
							{formatParamValue(hm.xParam, xv)}
						</text>
					{/each}
					<!-- X axis name -->
					<text
						x={LABEL_PAD_X + (hm.xValues.length * CELL_SIZE) / 2}
						y={12}
						text-anchor="middle"
						class="fill-muted-foreground text-[10px] font-medium"
					>
						{formatParamLabel(hm.xParam)}
					</text>

					<!-- Y axis labels -->
					{#each hm.yValues as yv, yi}
						<text
							x={LABEL_PAD_X - 8}
							y={LABEL_PAD_Y + yi * CELL_SIZE + CELL_SIZE / 2 + 3}
							text-anchor="end"
							class="fill-muted-foreground text-[10px]"
						>
							{formatParamValue(hm.yParam, yv)}
						</text>
					{/each}

					<!-- Cells -->
					{#each hm.cells as cell}
						<!-- svelte-ignore a11y_click_events_have_key_events -->
						<!-- svelte-ignore a11y_no_static_element_interactions -->
						<g
							onclick={() => {
								if (cell.jobId) selectedJobId = cell.jobId;
							}}
							class="cursor-pointer"
						>
							<rect
								x={LABEL_PAD_X + cell.x * CELL_SIZE + 1}
								y={LABEL_PAD_Y + cell.y * CELL_SIZE + 1}
								width={CELL_SIZE - 2}
								height={CELL_SIZE - 2}
								rx="4"
								fill={lossToColor(cell.loss, hm.minLoss, hm.maxLoss)}
								opacity="0.85"
								stroke={cell.jobId === bestJobId
									? 'gold'
									: cell.jobId === selectedJobId
										? 'white'
										: 'transparent'}
								stroke-width={cell.jobId === bestJobId || cell.jobId === selectedJobId
									? '2'
									: '0'}
							/>
							<!-- Loss value text -->
							<text
								x={LABEL_PAD_X + cell.x * CELL_SIZE + CELL_SIZE / 2}
								y={LABEL_PAD_Y + cell.y * CELL_SIZE + CELL_SIZE / 2 + 4}
								text-anchor="middle"
								class="fill-white text-[10px] font-medium"
							>
								{#if cell.loss !== null}
									{cell.loss.toFixed(4)}
								{:else if cell.status === 'running'}
									...
								{:else if cell.status === 'failed'}
									ERR
								{:else}
									--
								{/if}
							</text>
						</g>
					{/each}
				</svg>
			</div>

			<!-- Color scale legend -->
			<div class="mt-2 flex items-center justify-center gap-2 text-[10px] text-muted-foreground">
				<span>Lower loss</span>
				<div
					class="h-2 w-24 rounded"
					style="background: linear-gradient(to right, hsl(120, 60%, 40%), hsl(60, 60%, 40%), hsl(0, 60%, 40%))"
				></div>
				<span>Higher loss</span>
				{#if bestJobId}
					<span class="ml-3 inline-flex items-center gap-1">
						<span class="inline-block h-2 w-2 rounded-sm border-2 border-yellow-400"></span>
						Best
					</span>
				{/if}
			</div>
		</div>
	{/if}

	<!-- Table view (1 param or 3+ params) -->
	{#if !heatmapData}
		<div class="overflow-x-auto rounded-lg border">
			<table class="w-full text-xs">
				<thead>
					<tr class="border-b bg-muted/30 text-left text-muted-foreground">
						{#each sweptParamNames as pn}
							<th class="px-3 py-2 font-medium">{formatParamLabel(pn)}</th>
						{/each}
						<th class="px-3 py-2 font-medium">Status</th>
						<th class="px-3 py-2 font-medium">Loss</th>
						<th class="px-3 py-2 font-medium">Eval Loss</th>
					</tr>
				</thead>
				<tbody class="divide-y">
					{#each sortedJobs as job (job.id)}
						{@const isTheBest = job.id === bestJobId}
						<tr
							class="hover:bg-muted/20 {isTheBest
								? 'bg-green-500/5'
								: ''} {selectedJobId === job.id ? 'bg-primary/10' : ''}"
							onclick={() => (selectedJobId = job.id)}
						>
							{#each sweptParamNames as pn}
								<td class="px-3 py-2 tabular-nums">
									{#if getSweptValue(job, pn) !== undefined}
										{formatParamValue(pn, getSweptValue(job, pn) as number)}
									{:else}
										--
									{/if}
								</td>
							{/each}
							<td class="px-3 py-2">
								<span
									class="inline-flex rounded px-1.5 py-0.5 text-[10px] font-medium capitalize {statusBadge(
										job.status
									)}"
								>
									{job.status}
								</span>
								{#if isTheBest}
									<span
										class="ml-1 inline-flex rounded px-1 py-0.5 text-[10px] font-medium bg-yellow-500/10 text-yellow-600"
									>
										best
									</span>
								{/if}
							</td>
							<td class="px-3 py-2 tabular-nums {isTheBest ? 'font-semibold text-green-500' : ''}">
								{getFinalLoss(job)?.toFixed(4) ?? '--'}
							</td>
							<td class="px-3 py-2 tabular-nums">
								{getEvalLoss(job)?.toFixed(4) ?? '--'}
							</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	{/if}

	<!-- Selected job detail -->
	{#if selectedJob}
		<div class="rounded border bg-muted/10 p-3 space-y-2">
			<div class="flex items-center justify-between">
				<h4 class="text-xs font-semibold">
					Job <code class="text-[10px]">{selectedJob.id.slice(0, 12)}</code>
				</h4>
				<button
					type="button"
					class="text-muted-foreground hover:text-foreground"
					onclick={() => (selectedJobId = null)}
				>
					<X class="h-3.5 w-3.5" />
				</button>
			</div>
			<div class="grid grid-cols-2 gap-x-6 gap-y-1 text-xs">
				<div><span class="text-muted-foreground">Status:</span> {selectedJob.status}</div>
				<div>
					<span class="text-muted-foreground">Loss:</span>
					{getFinalLoss(selectedJob)?.toFixed(6) ?? '--'}
				</div>
				<div>
					<span class="text-muted-foreground">Eval Loss:</span>
					{getEvalLoss(selectedJob)?.toFixed(6) ?? '--'}
				</div>
				{#each sweptParamNames as pn}
					<div>
						<span class="text-muted-foreground">{formatParamLabel(pn)}:</span>
						{#if getSweptValue(selectedJob, pn) !== undefined}
							{formatParamValue(pn, getSweptValue(selectedJob, pn) as number)}
						{:else}
							--
						{/if}
					</div>
				{/each}
				{#if selectedJob.error}
					<div class="col-span-2 text-destructive">
						<span class="text-muted-foreground">Error:</span>
						{selectedJob.error}
					</div>
				{/if}
			</div>
		</div>
	{/if}
</div>
