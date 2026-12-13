<script lang="ts">
	import { X } from '@lucide/svelte';
	import type { TrainingJob, TrainingDataPoint, TrainingJobParams } from '$lib/types/training';

	interface JobChartData {
		jobId: string;
		points: TrainingDataPoint[];
		color: string;
	}

	interface Props {
		jobs: TrainingJob[];
		jobData?: JobChartData[];
		onClear: () => void;
	}

	let { jobs, jobData, onClear }: Props = $props();

	const COLORS = [
		'hsl(220, 70%, 55%)',
		'hsl(340, 70%, 55%)',
		'hsl(160, 70%, 40%)',
		'hsl(40, 80%, 50%)',
		'hsl(280, 60%, 55%)',
		'hsl(20, 80%, 55%)'
	];

	// --- Metrics Summary ---

	function shortId(id: string): string {
		return id.slice(0, 8);
	}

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

	function getDuration(job: TrainingJob): number | null {
		const start = job.started_at ?? job.created_at;
		if (!start) return null;
		const end = job.completed_at ?? Math.floor(Date.now() / 1000);
		return end - start;
	}

	function formatDuration(seconds: number | null): string {
		if (seconds === null) return '--';
		if (seconds < 60) return `${seconds}s`;
		if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
		return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`;
	}

	function getFinalLoss(job: TrainingJob): number | null {
		return job.metrics?.loss ?? null;
	}

	function getEvalLoss(job: TrainingJob): number | null {
		return job.metrics?.eval_loss ?? null;
	}

	function getTokPerSec(job: TrainingJob): number | null {
		return job.metrics?.tokens_per_second ?? null;
	}

	// Determine best values (lowest loss, highest tok/s)
	let bestFinalLoss = $derived.by(() => {
		const losses = jobs.map(getFinalLoss).filter((v): v is number => v !== null);
		return losses.length > 0 ? Math.min(...losses) : null;
	});

	let bestEvalLoss = $derived.by(() => {
		const losses = jobs.map(getEvalLoss).filter((v): v is number => v !== null);
		return losses.length > 0 ? Math.min(...losses) : null;
	});

	let bestTokPerSec = $derived.by(() => {
		const vals = jobs.map(getTokPerSec).filter((v): v is number => v !== null);
		return vals.length > 0 ? Math.max(...vals) : null;
	});

	let shortestDuration = $derived.by(() => {
		const durations = jobs
			.filter((j) => j.status === 'completed')
			.map(getDuration)
			.filter((v): v is number => v !== null);
		return durations.length > 0 ? Math.min(...durations) : null;
	});

	// --- Hyperparameter Diff ---

	// All TrainingJobParams keys we want to compare
	const PARAM_KEYS: (keyof TrainingJobParams)[] = [
		'learning_rate',
		'epochs',
		'batch_size',
		'context_length',
		'use_lora',
		'lora_rank',
		'lora_alpha',
		'optimizer',
		'weight_decay',
		'warmup_steps',
		'validation_split',
		'max_grad_norm',
		'auto_lr',
		'gradient_checkpointing',
		'early_stopping_patience',
		'chunk_tokens',
		'ubatch_size',
		'flash_attn',
		'packing',
		'stride',
		'lr_min',
		'lr_decay_epochs'
	];

	interface DiffRow {
		key: string;
		values: string[];
		differs: boolean;
	}

	let diffRows = $derived.by(() => {
		const rows: DiffRow[] = [];
		for (const key of PARAM_KEYS) {
			const values = jobs.map((j) => {
				const v = j.params[key];
				if (v === undefined || v === null) return undefined;
				return v;
			});

			// Skip if all undefined/null
			if (values.every((v) => v === undefined)) continue;

			const formatted = values.map((v) => {
				if (v === undefined || v === null) return '--';
				if (typeof v === 'boolean') return v ? 'Yes' : 'No';
				if (key === 'learning_rate' || key === 'lr_min') {
					return typeof v === 'number' ? v.toExponential(1) : String(v);
				}
				return String(v);
			});

			// Check if values differ
			const defined = formatted.filter((v) => v !== '--');
			const differs = defined.length > 0 && new Set(defined).size > 1;

			rows.push({ key, values: formatted, differs });
		}
		return rows;
	});

	function formatParamLabel(key: string): string {
		return key
			.replace(/_/g, ' ')
			.replace(/\b\w/g, (c) => c.toUpperCase())
			.replace('Lr ', 'LR ')
			.replace('Lora ', 'LoRA ');
	}

	// --- Loss Overlay Chart ---

	let smoothingWindow = $state(10);

	const CHART_WIDTH = 700;
	const CHART_HEIGHT = 300;
	const PAD = { top: 20, right: 20, bottom: 30, left: 55 };
	const plotW = CHART_WIDTH - PAD.left - PAD.right;
	const plotH = CHART_HEIGHT - PAD.top - PAD.bottom;

	let hasChartData = $derived(
		jobData !== undefined && jobData.length > 0 && jobData.some((d) => d.points.length > 1)
	);

	// Apply EMA smoothing to points
	function smoothPoints(points: TrainingDataPoint[], window: number): TrainingDataPoint[] {
		if (points.length < 2 || window <= 1) return points;
		const alpha = 2 / (window + 1);
		let ema = points[0].loss;
		let evalEma = points[0].eval_loss ?? 0;
		return points.map((d) => {
			ema = alpha * d.loss + (1 - alpha) * ema;
			let smoothedEval: number | undefined;
			if (d.eval_loss !== undefined) {
				evalEma = alpha * d.eval_loss + (1 - alpha) * evalEma;
				smoothedEval = evalEma;
			}
			return { ...d, loss: ema, eval_loss: smoothedEval };
		});
	}

	let chartBounds = $derived.by(() => {
		if (!jobData || jobData.length === 0) return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
		let xMin = Infinity;
		let xMax = -Infinity;
		let yMin = Infinity;
		let yMax = -Infinity;
		for (const jd of jobData) {
			const pts = smoothPoints(jd.points, smoothingWindow);
			for (const p of pts) {
				if (p.step < xMin) xMin = p.step;
				if (p.step > xMax) xMax = p.step;
				const maxVal = Math.max(p.loss, p.eval_loss ?? 0);
				const minVal = Math.min(p.loss, p.eval_loss ?? p.loss);
				if (maxVal > yMax) yMax = maxVal;
				if (minVal < yMin) yMin = minVal;
			}
		}
		if (xMin === Infinity) return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
		yMin = Math.max(0, yMin * 0.9);
		yMax = yMax * 1.1;
		return { xMin, xMax, yMin, yMax };
	});

	function scaleX(v: number): number {
		if (chartBounds.xMax === chartBounds.xMin) return PAD.left;
		return PAD.left + ((v - chartBounds.xMin) / (chartBounds.xMax - chartBounds.xMin)) * plotW;
	}

	function scaleY(v: number): number {
		if (chartBounds.yMax === chartBounds.yMin) return PAD.top + plotH;
		return (
			PAD.top +
			plotH -
			((v - chartBounds.yMin) / (chartBounds.yMax - chartBounds.yMin)) * plotH
		);
	}

	let chartPaths = $derived.by(() => {
		if (!jobData) return [];
		return jobData.map((jd) => {
			const pts = smoothPoints(jd.points, smoothingWindow);
			const trainPath =
				pts.length > 1
					? pts
							.map(
								(d, i) =>
									`${i === 0 ? 'M' : 'L'} ${scaleX(d.step)} ${scaleY(d.loss)}`
							)
							.join(' ')
					: '';
			const evalPts = pts.filter((d) => d.eval_loss !== undefined);
			const evalPath =
				evalPts.length > 1
					? evalPts
							.map(
								(d, i) =>
									`${i === 0 ? 'M' : 'L'} ${scaleX(d.step)} ${scaleY(d.eval_loss!)}`
							)
							.join(' ')
					: '';
			return {
				jobId: jd.jobId,
				color: jd.color,
				trainPath,
				evalPath
			};
		});
	});

	let yTicks = $derived.by(() => {
		const range = chartBounds.yMax - chartBounds.yMin;
		const tickCount = 5;
		const step = range / tickCount;
		return Array.from({ length: tickCount + 1 }, (_, i) => chartBounds.yMin + step * i);
	});
</script>

<div class="space-y-4 rounded-lg border bg-card p-4">
	<!-- Header -->
	<div class="flex items-center justify-between">
		<h3 class="text-sm font-semibold">
			Comparing {jobs.length} Jobs
		</h3>
		<button
			type="button"
			class="inline-flex items-center gap-1 rounded px-2 py-1 text-xs text-muted-foreground hover:bg-accent hover:text-foreground"
			onclick={onClear}
		>
			<X class="h-3.5 w-3.5" />
			Clear
		</button>
	</div>

	<!-- A) Metrics Summary Row -->
	<div class="overflow-x-auto">
		<table class="w-full text-xs">
			<thead>
				<tr class="border-b text-left text-muted-foreground">
					<th class="px-2 py-1.5 font-medium">Job</th>
					<th class="px-2 py-1.5 font-medium">Status</th>
					<th class="px-2 py-1.5 font-medium">Final Loss</th>
					<th class="px-2 py-1.5 font-medium">Eval Loss</th>
					<th class="px-2 py-1.5 font-medium">Duration</th>
					<th class="px-2 py-1.5 font-medium">Tok/s</th>
				</tr>
			</thead>
			<tbody class="divide-y">
				{#each jobs as job, idx (job.id)}
					{@const finalLoss = getFinalLoss(job)}
					{@const evalLoss = getEvalLoss(job)}
					{@const tokS = getTokPerSec(job)}
					{@const duration = getDuration(job)}
					<tr class="hover:bg-muted/20">
						<td class="px-2 py-1.5">
							<span class="inline-flex items-center gap-1.5">
								<span
									class="inline-block h-2.5 w-2.5 rounded-full"
									style:background-color={COLORS[idx % COLORS.length]}
								></span>
								<code class="text-[11px]">{shortId(job.id)}</code>
							</span>
						</td>
						<td class="px-2 py-1.5">
							<span
								class="inline-flex rounded px-1.5 py-0.5 text-[10px] font-medium capitalize {statusBadge(
									job.status
								)}"
							>
								{job.status}
							</span>
						</td>
						<td
							class="px-2 py-1.5 tabular-nums {finalLoss !== null &&
							bestFinalLoss !== null &&
							finalLoss === bestFinalLoss
								? 'font-semibold text-green-500'
								: ''}"
						>
							{finalLoss !== null ? finalLoss.toFixed(4) : '--'}
						</td>
						<td
							class="px-2 py-1.5 tabular-nums {evalLoss !== null &&
							bestEvalLoss !== null &&
							evalLoss === bestEvalLoss
								? 'font-semibold text-green-500'
								: ''}"
						>
							{evalLoss !== null ? evalLoss.toFixed(4) : '--'}
						</td>
						<td
							class="px-2 py-1.5 tabular-nums {duration !== null &&
							shortestDuration !== null &&
							job.status === 'completed' &&
							duration === shortestDuration
								? 'font-semibold text-green-500'
								: ''}"
						>
							{formatDuration(duration)}
						</td>
						<td
							class="px-2 py-1.5 tabular-nums {tokS !== null &&
							bestTokPerSec !== null &&
							tokS === bestTokPerSec
								? 'font-semibold text-green-500'
								: ''}"
						>
							{tokS !== null ? tokS.toFixed(0) : '--'}
						</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>

	<!-- B) Hyperparameter Diff Table -->
	<div>
		<h4 class="mb-2 text-xs font-semibold text-muted-foreground">Hyperparameters</h4>
		<div class="overflow-x-auto">
			<table class="w-full text-xs">
				<thead>
					<tr class="border-b text-left text-muted-foreground">
						<th class="px-2 py-1.5 font-medium">Parameter</th>
						{#each jobs as job, idx (job.id)}
							<th class="px-2 py-1.5 font-medium">
								<span class="inline-flex items-center gap-1">
									<span
										class="inline-block h-2 w-2 rounded-full"
										style:background-color={COLORS[idx % COLORS.length]}
									></span>
									<code class="text-[10px]">{shortId(job.id)}</code>
								</span>
							</th>
						{/each}
					</tr>
				</thead>
				<tbody class="divide-y">
					{#each diffRows as row (row.key)}
						<tr
							class={row.differs
								? 'bg-amber-500/5 hover:bg-amber-500/10'
								: 'text-muted-foreground hover:bg-muted/20'}
						>
							<td class="px-2 py-1 font-medium">{formatParamLabel(row.key)}</td>
							{#each row.values as val}
								<td class="px-2 py-1 tabular-nums">{val}</td>
							{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	</div>

	<!-- C) Loss Overlay Chart -->
	<div>
		<h4 class="mb-2 text-xs font-semibold text-muted-foreground">Loss Curves</h4>

		{#if hasChartData}
			<!-- Smoothing slider -->
			<div class="mb-2 flex items-center gap-3">
				<label class="text-xs text-muted-foreground" for="comparison-smoothing">
					Smoothing
				</label>
				<input
					id="comparison-smoothing"
					type="range"
					min="1"
					max="50"
					bind:value={smoothingWindow}
					class="h-1 w-32 accent-primary"
				/>
				<span class="text-xs tabular-nums text-muted-foreground">{smoothingWindow}</span>
			</div>

			<svg
				viewBox="0 0 {CHART_WIDTH} {CHART_HEIGHT}"
				class="w-full"
				preserveAspectRatio="xMidYMid meet"
				role="img"
				aria-label="Comparison loss chart"
			>
				<!-- Y axis ticks -->
				{#each yTicks as tick}
					<line
						x1={PAD.left}
						y1={scaleY(tick)}
						x2={CHART_WIDTH - PAD.right}
						y2={scaleY(tick)}
						stroke="currentColor"
						stroke-opacity="0.1"
					/>
					<text
						x={PAD.left - 6}
						y={scaleY(tick) + 3}
						text-anchor="end"
						class="fill-muted-foreground text-[10px]"
					>
						{tick.toFixed(3)}
					</text>
				{/each}

				<!-- X axis label -->
				<text
					x={PAD.left + plotW / 2}
					y={CHART_HEIGHT - 4}
					text-anchor="middle"
					class="fill-muted-foreground text-[10px]"
				>
					Step
				</text>

				<!-- Loss lines for each job -->
				{#each chartPaths as path}
					{#if path.trainPath}
						<path
							d={path.trainPath}
							fill="none"
							stroke={path.color}
							stroke-width="1.5"
						/>
					{/if}
					{#if path.evalPath}
						<path
							d={path.evalPath}
							fill="none"
							stroke={path.color}
							stroke-width="1.5"
							stroke-dasharray="6,3"
							opacity="0.7"
						/>
					{/if}
				{/each}

				<!-- Legend -->
				{#each chartPaths as path, idx}
					{@const legendX = PAD.left + 4 + idx * 100}
					<line
						x1={legendX}
						y1={10}
						x2={legendX + 16}
						y2={10}
						stroke={path.color}
						stroke-width="2"
					/>
					<text x={legendX + 20} y={13} class="fill-muted-foreground text-[9px]">
						{shortId(path.jobId)}
					</text>
				{/each}
			</svg>

			<div class="mt-1 flex items-center gap-4 text-[10px] text-muted-foreground">
				<span class="inline-flex items-center gap-1">
					<span class="inline-block h-px w-4 border-t-2 border-current"></span>
					Train
				</span>
				<span class="inline-flex items-center gap-1">
					<span class="inline-block h-px w-4 border-t-2 border-dashed border-current"
					></span>
					Eval
				</span>
			</div>
		{:else}
			<div
				class="flex h-36 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground"
			>
				Loss curves not available for completed jobs
			</div>
		{/if}
	</div>
</div>
