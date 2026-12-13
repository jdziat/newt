<script lang="ts">
	import type { TrainingDataPoint } from '$lib/types/training';
	import { PRIMARY, AXIS_TEXT, EVAL_COLOR } from '$lib/utils/chart-colors';

	interface Props {
		dataPoints: TrainingDataPoint[];
	}

	let { dataPoints }: Props = $props();

	let smoothing = $state(false);
	let smoothingWindow = $state(10);
	let logScale = $state(false);

	// Chart dimensions
	const WIDTH = 600;
	const HEIGHT = 300;
	const PADDING = { top: 20, right: 20, bottom: 30, left: 50 };
	const plotW = WIDTH - PADDING.left - PADDING.right;
	const plotH = HEIGHT - PADDING.top - PADDING.bottom;

	let smoothedPoints = $derived.by(() => {
		if (!smoothing || dataPoints.length < 2) return dataPoints;
		const alpha = 2 / (smoothingWindow + 1);
		let ema = dataPoints[0].loss;
		return dataPoints.map((d) => {
			ema = alpha * d.loss + (1 - alpha) * ema;
			return { ...d, loss: ema };
		});
	});

	let displayPoints = $derived(smoothing ? smoothedPoints : dataPoints);

	// Scales
	let xMin = $derived(displayPoints.length > 0 ? displayPoints[0].step : 0);
	let xMax = $derived(displayPoints.length > 0 ? displayPoints[displayPoints.length - 1].step : 1);
	let yMin = $derived(
		displayPoints.length > 0
			? Math.max(0, Math.min(...displayPoints.map((d) => d.loss)) * 0.9)
			: 0
	);
	let yMax = $derived(
		displayPoints.length > 0
			? Math.max(...displayPoints.map((d) => Math.max(d.loss, d.eval_loss ?? 0))) * 1.1
			: 1
	);

	function scaleX(v: number): number {
		if (xMax === xMin) return PADDING.left;
		return PADDING.left + ((v - xMin) / (xMax - xMin)) * plotW;
	}

	function scaleY(v: number): number {
		let val = logScale && v > 0 ? Math.log10(v) : v;
		let min = logScale && yMin > 0 ? Math.log10(yMin) : yMin;
		let max = logScale && yMax > 0 ? Math.log10(yMax) : yMax;
		if (max === min) return PADDING.top + plotH;
		return PADDING.top + plotH - ((val - min) / (max - min)) * plotH;
	}

	let trainPath = $derived(
		displayPoints.length > 1
			? displayPoints.map((d, i) => `${i === 0 ? 'M' : 'L'} ${scaleX(d.step)} ${scaleY(d.loss)}`).join(' ')
			: ''
	);

	let evalPoints = $derived(displayPoints.filter((d) => d.eval_loss !== undefined));
	let evalPath = $derived(
		evalPoints.length > 1
			? evalPoints.map((d, i) => `${i === 0 ? 'M' : 'L'} ${scaleX(d.step)} ${scaleY(d.eval_loss!)}`).join(' ')
			: ''
	);

	// Epoch boundaries
	let epochBoundaries = $derived.by(() => {
		const boundaries: number[] = [];
		for (let i = 1; i < dataPoints.length; i++) {
			if (dataPoints[i].epoch !== dataPoints[i - 1].epoch) {
				boundaries.push(dataPoints[i].step);
			}
		}
		return boundaries;
	});

	// Y-axis ticks
	let yTicks = $derived.by(() => {
		const range = yMax - yMin;
		const tickCount = 5;
		const step = range / tickCount;
		return Array.from({ length: tickCount + 1 }, (_, i) => yMin + step * i);
	});

	// Hover state
	let hoverIdx = $state<number | null>(null);
	let hoverPoint = $derived(hoverIdx !== null ? dataPoints[hoverIdx] : null);

	function handleMouseMove(e: MouseEvent) {
		if (dataPoints.length === 0) return;
		const svg = (e.currentTarget as SVGElement).getBoundingClientRect();
		const relX = (e.clientX - svg.left) * (WIDTH / svg.width);
		const dataX = xMin + ((relX - PADDING.left) / plotW) * (xMax - xMin);
		// Find nearest point
		let best = 0;
		let bestDist = Infinity;
		for (let i = 0; i < dataPoints.length; i++) {
			const dist = Math.abs(dataPoints[i].step - dataX);
			if (dist < bestDist) {
				bestDist = dist;
				best = i;
			}
		}
		hoverIdx = best;
	}

	function handleMouseLeave() {
		hoverIdx = null;
	}

	function copyCSV() {
		const header = 'step,loss,eval_loss,epoch';
		const rows = dataPoints.map((d) => `${d.step},${d.loss},${d.eval_loss ?? ''},${d.epoch}`);
		navigator.clipboard.writeText([header, ...rows].join('\n'));
	}

	function savePNG() {
		const svg = document.querySelector('[aria-label="Training loss chart"]') as SVGElement;
		if (!svg) return;
		const canvas = document.createElement('canvas');
		canvas.width = WIDTH * 2;
		canvas.height = HEIGHT * 2;
		const ctx = canvas.getContext('2d');
		if (!ctx) return;
		ctx.scale(2, 2);
		const data = new XMLSerializer().serializeToString(svg);
		const img = new Image();
		img.onload = () => {
			ctx.drawImage(img, 0, 0, WIDTH, HEIGHT);
			const a = document.createElement('a');
			a.download = 'training-loss.png';
			a.href = canvas.toDataURL('image/png');
			a.click();
		};
		img.src = 'data:image/svg+xml;base64,' + btoa(data);
	}
</script>

{#if dataPoints.length > 0}
	<div class="mb-2 flex items-center gap-2">
		<button
			type="button"
			class="rounded px-2 py-0.5 text-xs {smoothing
				? 'bg-primary/20 text-primary'
				: 'text-muted-foreground hover:text-foreground'}"
			onclick={() => (smoothing = !smoothing)}
		>
			{smoothing ? 'Smooth' : 'Raw'}
		</button>
		<button
			type="button"
			class="rounded px-2 py-0.5 text-xs {logScale
				? 'bg-primary/20 text-primary'
				: 'text-muted-foreground hover:text-foreground'}"
			onclick={() => (logScale = !logScale)}
		>
			Log
		</button>
		<div class="ml-auto flex items-center gap-1">
			<button
				type="button"
				class="rounded px-2 py-0.5 text-xs text-muted-foreground hover:text-foreground"
				onclick={copyCSV}
			>
				CSV
			</button>
			<button
				type="button"
				class="rounded px-2 py-0.5 text-xs text-muted-foreground hover:text-foreground"
				onclick={savePNG}
			>
				PNG
			</button>
		</div>
	</div>

	<svg
		viewBox="0 0 {WIDTH} {HEIGHT}"
		class="w-full"
		preserveAspectRatio="xMidYMid meet"
		role="img"
		aria-label="Training loss chart"
		onmousemove={handleMouseMove}
		onmouseleave={handleMouseLeave}
	>
		<!-- Y axis ticks -->
		{#each yTicks as tick}
			<line
				x1={PADDING.left}
				y1={scaleY(tick)}
				x2={WIDTH - PADDING.right}
				y2={scaleY(tick)}
				stroke="currentColor"
				stroke-opacity="0.1"
			/>
			<text
				x={PADDING.left - 6}
				y={scaleY(tick) + 3}
				text-anchor="end"
				class="fill-muted-foreground text-[10px]"
			>
				{tick.toFixed(3)}
			</text>
		{/each}

		<!-- X axis label -->
		<text
			x={PADDING.left + plotW / 2}
			y={HEIGHT - 4}
			text-anchor="middle"
			class="fill-muted-foreground text-[10px]"
		>
			Step
		</text>

		<!-- Epoch boundaries -->
		{#each epochBoundaries as step}
			<line
				x1={scaleX(step)}
				y1={PADDING.top}
				x2={scaleX(step)}
				y2={PADDING.top + plotH}
				stroke="currentColor"
				stroke-opacity="0.15"
				stroke-dasharray="4,4"
			/>
		{/each}

		<!-- Train loss line -->
		{#if trainPath}
			<path d={trainPath} fill="none" stroke={PRIMARY} stroke-width="1.5" />
		{/if}

		<!-- Eval loss line -->
		{#if evalPath}
			<path
				d={evalPath}
				fill="none"
				stroke={EVAL_COLOR}
				stroke-width="1.5"
				stroke-dasharray="6,3"
			/>
		{/if}

		<!-- Hover crosshair and tooltip -->
		{#if hoverPoint}
			<line
				x1={scaleX(hoverPoint.step)}
				y1={PADDING.top}
				x2={scaleX(hoverPoint.step)}
				y2={PADDING.top + plotH}
				stroke="currentColor"
				stroke-opacity="0.3"
			/>
			<circle
				cx={scaleX(hoverPoint.step)}
				cy={scaleY(hoverPoint.loss)}
				r="3"
				fill={PRIMARY}
			/>
			<text
				x={scaleX(hoverPoint.step) + 8}
				y={PADDING.top + 14}
				class="fill-foreground text-[10px]"
			>
				Step {hoverPoint.step} | Loss: {hoverPoint.loss.toFixed(4)}
				{hoverPoint.eval_loss !== undefined ? ` | Eval: ${hoverPoint.eval_loss.toFixed(4)}` : ''}
			</text>
		{/if}

		<!-- Legend -->
		<line x1={PADDING.left + 4} y1={10} x2={PADDING.left + 20} y2={10} stroke={PRIMARY} stroke-width="1.5" />
		<text x={PADDING.left + 24} y={13} class="fill-muted-foreground text-[9px]">Train</text>
		{#if evalPoints.length > 0}
			<line x1={PADDING.left + 60} y1={10} x2={PADDING.left + 76} y2={10} stroke={EVAL_COLOR} stroke-width="1.5" stroke-dasharray="4,2" />
			<text x={PADDING.left + 80} y={13} class="fill-muted-foreground text-[9px]">Eval</text>
		{/if}
	</svg>
{:else}
	<div class="flex h-48 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
		No training data yet
	</div>
{/if}
