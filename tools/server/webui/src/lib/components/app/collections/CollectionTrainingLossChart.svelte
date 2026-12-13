<script lang="ts">
	import type { CollectionSeriesPoint } from '$lib/stores/collections-training.svelte';
	import { PRIMARY, COMPARE, EVAL_COLOR } from '$lib/utils/chart-colors';

	interface Props {
		/** Per-window loss — the thin dense line (x = true global window index). */
		perWindow: CollectionSeriesPoint[];
		/** Epoch-mean loss — markers/dashed at epoch boundaries. */
		epochMean: CollectionSeriesPoint[];
		/** Held-out eval loss — solid second colour at epoch boundaries. */
		evalLoss: CollectionSeriesPoint[];
		/** Whether per-label loss values are present (drives the y-axis label). */
		perLabel: boolean;
	}

	let { perWindow, epochMean, evalLoss, perLabel }: Props = $props();

	let smoothing = $state(false);
	let smoothingWindow = $state(10);
	let logScale = $state(false);

	// Chart dimensions
	const WIDTH = 600;
	const HEIGHT = 300;
	const PADDING = { top: 20, right: 20, bottom: 34, left: 56 };
	const plotW = WIDTH - PADDING.left - PADDING.right;
	const plotH = HEIGHT - PADDING.top - PADDING.bottom;

	// Colours — epoch-mean is the headline series (PRIMARY); per-window is secondary (COMPARE).
	const C_WINDOW = COMPARE;
	const C_EPOCH = PRIMARY;
	const C_EVAL = EVAL_COLOR;

	let hasData = $derived(perWindow.length > 0 || epochMean.length > 0 || evalLoss.length > 0);

	// Smoothing applies ONLY to the drawn per-window polyline. EMA over the raw
	// per-window losses; the y-range is still computed from raw data below.
	let smoothedPerWindow = $derived.by(() => {
		if (!smoothing || perWindow.length < 2) return perWindow;
		const alpha = 2 / (smoothingWindow + 1);
		let ema = perWindow[0].loss;
		return perWindow.map((d) => {
			ema = alpha * d.loss + (1 - alpha) * ema;
			return { ...d, loss: ema };
		});
	});
	// The array the per-window line actually renders (and hover reads).
	let drawnPerWindow = $derived(smoothing ? smoothedPerWindow : perWindow);

	// ── Scales (x from all series; y-range from RAW data, never the smoothed line) ──
	let allX = $derived([
		...perWindow.map((d) => d.x),
		...epochMean.map((d) => d.x),
		...evalLoss.map((d) => d.x)
	]);
	let allRawLoss = $derived([
		...perWindow.map((d) => d.loss),
		...epochMean.map((d) => d.loss),
		...evalLoss.map((d) => d.loss)
	]);

	let xMin = $derived(allX.length > 0 ? Math.min(...allX) : 0);
	let xMax = $derived(allX.length > 0 ? Math.max(...allX) : 1);
	let dataMin = $derived(allRawLoss.length > 0 ? Math.min(...allRawLoss) : 0);
	let dataMax = $derived(allRawLoss.length > 0 ? Math.max(...allRawLoss) : 1);

	let yMin = $derived(dataMin * 0.9);
	let yMax = $derived(dataMax > dataMin ? dataMax * 1.1 : dataMax + 1);

	// Log scale is only meaningful for strictly-positive data; fall back to linear
	// when the minimum is ≤ 0 (log10 of a non-positive number is undefined).
	let canLog = $derived(dataMin > 0);
	let effectiveLog = $derived(logScale && canLog);

	function scaleX(v: number): number {
		if (xMax === xMin) return PADDING.left + plotW / 2;
		return PADDING.left + ((v - xMin) / (xMax - xMin)) * plotW;
	}

	function scaleY(v: number): number {
		const lo = effectiveLog ? Math.log10(Math.max(yMin, 1e-9)) : yMin;
		const hi = effectiveLog ? Math.log10(Math.max(yMax, 1e-9)) : yMax;
		const val = effectiveLog ? Math.log10(Math.max(v, 1e-9)) : v;
		if (hi === lo) return PADDING.top + plotH / 2; // flat data → mid-line
		return PADDING.top + plotH - ((val - lo) / (hi - lo)) * plotH;
	}

	function linePath(points: CollectionSeriesPoint[]): string {
		if (points.length < 2) return '';
		return points
			.map((d, i) => `${i === 0 ? 'M' : 'L'} ${scaleX(d.x)} ${scaleY(d.loss)}`)
			.join(' ');
	}

	let perWindowPath = $derived(linePath(drawnPerWindow));
	let epochMeanPath = $derived(linePath(epochMean));
	let evalPath = $derived(linePath(evalLoss));

	// Y-axis ticks — keyed by index (values can collide when yMin === yMax).
	let yTicks = $derived.by(() => {
		const tickCount = 5;
		const range = yMax - yMin;
		if (range <= 0) return [yMin];
		const step = range / tickCount;
		return Array.from({ length: tickCount + 1 }, (_, i) => yMin + step * i);
	});

	let yLabel = $derived(
		perLabel ? 'pinball loss / label' : 'sum pinball loss (scale depends on horizon × #targets)'
	);

	// Hover reads the SAME array the per-window line renders (drawnPerWindow).
	let hoverIdx = $state<number | null>(null);
	let hoverPoint = $derived(
		hoverIdx !== null && hoverIdx < drawnPerWindow.length ? drawnPerWindow[hoverIdx] : null
	);

	function handleMouseMove(e: MouseEvent) {
		if (drawnPerWindow.length === 0) return;
		const svg = (e.currentTarget as SVGElement).getBoundingClientRect();
		const relX = ((e.clientX - svg.left) / svg.width) * WIDTH;
		const dataX = xMin + ((relX - PADDING.left) / plotW) * (xMax - xMin);
		let best = 0;
		let bestDist = Infinity;
		for (let i = 0; i < drawnPerWindow.length; i++) {
			const dist = Math.abs(drawnPerWindow[i].x - dataX);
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
		const header = 'series,x,loss,epoch';
		const rows = [
			...perWindow.map((d) => `window,${d.x},${d.loss},${d.epoch}`),
			...epochMean.map((d) => `epoch_mean,${d.x},${d.loss},${d.epoch}`),
			...evalLoss.map((d) => `eval,${d.x},${d.loss},${d.epoch}`)
		];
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

{#if hasData}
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
			disabled={!canLog}
			title={canLog ? '' : 'Log scale unavailable (loss ≤ 0)'}
			class="rounded px-2 py-0.5 text-xs {logScale && canLog
				? 'bg-primary/20 text-primary'
				: 'text-muted-foreground hover:text-foreground'} disabled:cursor-not-allowed disabled:opacity-40"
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
		<!-- Y axis ticks (keyed by index) -->
		{#each yTicks as tick, i (i)}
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

		<!-- Y axis label -->
		<text
			transform="rotate(-90, 12, {PADDING.top + plotH / 2})"
			x={12}
			y={PADDING.top + plotH / 2}
			text-anchor="middle"
			class="fill-muted-foreground text-[10px]"
		>
			{yLabel}
		</text>

		<!-- X axis label: true global window index -->
		<text
			x={PADDING.left + plotW / 2}
			y={HEIGHT - 4}
			text-anchor="middle"
			class="fill-muted-foreground text-[10px]"
		>
			window (epoch × total_windows + window)
		</text>

		<!-- Epoch-mean series: dashed line + markers -->
		{#if epochMeanPath}
			<path
				d={epochMeanPath}
				fill="none"
				stroke={C_EPOCH}
				stroke-width="1.5"
				stroke-dasharray="5,4"
			/>
		{/if}
		{#each epochMean as p (p.x)}
			<circle cx={scaleX(p.x)} cy={scaleY(p.loss)} r="3" fill={C_EPOCH} />
		{/each}

		<!-- Eval series: solid second colour + markers (only when present) -->
		{#if evalPath}
			<path d={evalPath} fill="none" stroke={C_EVAL} stroke-width="1.75" />
		{/if}
		{#each evalLoss as p (p.x)}
			<circle cx={scaleX(p.x)} cy={scaleY(p.loss)} r="2.5" fill={C_EVAL} />
		{/each}

		<!-- Per-window series: thin line -->
		{#if perWindowPath}
			<path d={perWindowPath} fill="none" stroke={C_WINDOW} stroke-width="1" opacity="0.85" />
		{/if}
		<!-- Single per-window point (no line possible) → marker so it's still visible -->
		{#if drawnPerWindow.length === 1}
			<circle
				cx={scaleX(drawnPerWindow[0].x)}
				cy={scaleY(drawnPerWindow[0].loss)}
				r="2"
				fill={C_WINDOW}
			/>
		{/if}

		<!-- Hover crosshair and tooltip (per-window series) -->
		{#if hoverPoint}
			<line
				x1={scaleX(hoverPoint.x)}
				y1={PADDING.top}
				x2={scaleX(hoverPoint.x)}
				y2={PADDING.top + plotH}
				stroke="currentColor"
				stroke-opacity="0.3"
			/>
			<circle cx={scaleX(hoverPoint.x)} cy={scaleY(hoverPoint.loss)} r="3" fill={C_WINDOW} />
			<text x={scaleX(hoverPoint.x) + 8} y={PADDING.top + 14} class="fill-foreground text-[10px]">
				window {hoverPoint.x} | loss {hoverPoint.loss.toFixed(4)} | epoch {hoverPoint.epoch + 1}
			</text>
		{/if}

		<!-- Legend -->
		<g transform="translate({PADDING.left + 4}, 8)">
			<line x1={0} y1={4} x2={16} y2={4} stroke={C_WINDOW} stroke-width="1" />
			<text x={20} y={7} class="fill-muted-foreground text-[9px]">per-window</text>
			<line
				x1={92}
				y1={4}
				x2={108}
				y2={4}
				stroke={C_EPOCH}
				stroke-width="1.5"
				stroke-dasharray="5,4"
			/>
			<text x={112} y={7} class="fill-muted-foreground text-[9px]">epoch mean</text>
			{#if evalLoss.length > 0}
				<line x1={188} y1={4} x2={204} y2={4} stroke={C_EVAL} stroke-width="1.75" />
				<text x={208} y={7} class="fill-muted-foreground text-[9px]">eval</text>
			{/if}
		</g>
	</svg>
{:else}
	<div
		class="flex h-48 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground"
	>
		No training data yet
	</div>
{/if}
