<script lang="ts" module>
	import { quantileKey } from '$lib/utils/forecast-quantile';
	import { BAND_OPACITY_OUTER, BAND_OPACITY_INNER } from '$lib/utils/chart-colors';

	/**
	 * A single quantile band: upper and lower arrays paired symmetrically.
	 * `opacity` is scaled 0..1, innermost bands being more opaque.
	 */
	export interface QuantileBand {
		upper: (number | null)[];
		lower: (number | null)[];
		upperLevel: number;
		lowerLevel: number;
		opacity: number;
	}

	/**
	 * buildQuantileBands - PURE function, exported for unit testing.
	 *
	 * Pairs quantile levels symmetrically around the median:
	 *   sorted levels = [0.1, 0.25, 0.5, 0.75, 0.9]
	 *   bands = [(0.1,0.9), (0.25,0.75)]  — median (0.5) becomes the line, not a band
	 *
	 * @param quantiles  Record from forecast response, keyed by %.4g string
	 * @param levels     Sorted ascending quantile_levels from the response
	 * @returns bands ordered outer→inner (outermost first)
	 */
	export function buildQuantileBands(
		quantiles: Record<string, (number | null)[]>,
		levels: number[]
	): QuantileBand[] {
		const sorted = [...levels].sort((a, b) => a - b);
		const bands: QuantileBand[] = [];

		let lo = 0;
		let hi = sorted.length - 1;
		const totalPairs = Math.floor(sorted.length / 2);
		let pairIdx = 0;

		while (lo < hi) {
			const lowerLevel = sorted[lo];
			const upperLevel = sorted[hi];

			// Use quantileKey() which matches C's %.4g format and handles float32
			// imprecision in the quantile_levels array.
			const lowerKey = quantileKey(lowerLevel);
			const upperKey = quantileKey(upperLevel);

			// Opacity: BAND_OPACITY_OUTER (0.15) to BAND_OPACITY_INNER (0.28) — scale linearly; single band uses inner
			const opacity =
				totalPairs > 1
					? BAND_OPACITY_OUTER +
						(pairIdx / (totalPairs - 1)) * (BAND_OPACITY_INNER - BAND_OPACITY_OUTER)
					: BAND_OPACITY_INNER;

			bands.push({
				upper: quantiles[upperKey] ?? [],
				lower: quantiles[lowerKey] ?? [],
				upperLevel,
				lowerLevel,
				opacity
			});

			lo++;
			hi--;
			pairIdx++;
		}

		return bands;
	}
</script>

<script lang="ts">
	import type { ForecastResult, ForecastResponse } from '$lib/types/forecast';
	import {
		PRIMARY,
		HISTORY,
		AXIS_TEXT,
		POPOVER_BG,
		POPOVER_BORDER,
		MEDIAN_STROKE_WIDTH,
		COMPARE,
		CHART_PALETTE,
		seriesColor
	} from '$lib/utils/chart-colors';
	// BAND_OPACITY_OUTER and BAND_OPACITY_INNER are imported in the module block above
	// and are available in this instance script via Svelte's shared module scope.

	// ── Chip type ─────────────────────────────────────────────────────────────────
	// Task 4 will add a 'compare' chip through the same data-driven mechanism.
	type ChipId = 'history' | 'median' | 'band-outer' | 'band-inner' | 'truth' | 'compare';

	interface ChipDef {
		id: ChipId;
		label: string;
		color: string;
		swatchOpacity: number;
	}

	interface Props {
		/** Historical target values (null/undefined = gap) */
		historyValues: (number | null | undefined)[];
		/** The forecast result for the currently-selected target */
		forecastResult: ForecastResult | null;
		/** quantile_levels array from the ForecastResponse */
		quantileLevels: number[];
		/** Horizon (number of forecast steps) */
		horizon: number;
		/** Optional ground-truth actuals for the forecast period (enables the 'truth' chip) */
		groundTruth?: (number | null)[];
		/** Mini mode: height ~120, median+outer band only, no legend/tooltip/zoom */
		mini?: boolean;
		/** Series index for coloring via seriesColor(seriesIndex) */
		seriesIndex?: number;
		/** Bindable visible index range [start, end] */
		xWindow?: [number, number];
		/**
		 * Optional base-model ForecastResponse for compare-with-base overlay.
		 * When set, a dashed COMPARE-colored median line is rendered over the forecast
		 * region and a 'compare' legend chip is added.
		 */
		baseResult?: ForecastResponse | null;
	}

	let {
		historyValues,
		forecastResult,
		quantileLevels,
		horizon,
		groundTruth,
		mini = false,
		seriesIndex,
		xWindow = $bindable<[number, number]>([0, 0]),
		baseResult = null
	}: Props = $props();

	// ── Chart layout ────────────────────────────────────────────────────────────
	const WIDTH = 600;
	// Mini mode uses smaller height and narrower padding
	const HEIGHT = $derived(mini ? 120 : 300);
	const PADDING = $derived(
		mini ? { top: 6, right: 8, bottom: 24, left: 40 } : { top: 20, right: 20, bottom: 30, left: 55 }
	);
	const plotW = $derived(WIDTH - PADDING.left - PADDING.right);
	const plotH = $derived(HEIGHT - PADDING.top - PADDING.bottom);

	// ── Primary color (supports seriesIndex override) ────────────────────────────
	const primaryColor = $derived(seriesIndex !== undefined ? seriesColor(seriesIndex) : PRIMARY);

	// ── Chip visibility state ─────────────────────────────────────────────────────
	// Exported via rendered DOM: <button data-chip="…" aria-pressed="true|false">
	let visible = $state<Record<ChipId, boolean>>({
		history: true,
		median: true,
		'band-outer': true,
		'band-inner': true,
		truth: true,
		compare: true
	});

	// Data-driven chip list.  'compare' chip added when baseResult is present.
	let chipDefs = $derived.by((): ChipDef[] => {
		const list: ChipDef[] = [
			{ id: 'history', label: 'History', color: HISTORY, swatchOpacity: 0.6 },
			{ id: 'median', label: 'Median', color: primaryColor, swatchOpacity: 1 },
			{
				id: 'band-outer',
				label: 'Outer band',
				color: primaryColor,
				swatchOpacity: BAND_OPACITY_OUTER + 0.25
			},
			{
				id: 'band-inner',
				label: 'Inner band',
				color: primaryColor,
				swatchOpacity: BAND_OPACITY_INNER + 0.25
			}
		];
		if (groundTruth?.some((v) => v != null)) {
			// chart-3, NOT COMPARE: the compare chip (base-model overlay) owns chart-2.
			list.push({ id: 'truth', label: 'Actual', color: CHART_PALETTE[2], swatchOpacity: 1 });
		}
		if (baseResult != null) {
			list.push({ id: 'compare', label: 'Base model', color: COMPARE, swatchOpacity: 1 });
		}
		return list;
	});

	// ── Total x domain: history + forecast ──────────────────────────────────────
	let L = $derived(historyValues.length);
	let totalX = $derived(L + horizon);

	// ── xWindow auto-reset when data changes ────────────────────────────────────
	$effect(() => {
		const n = totalX;
		// If the current window is stale / out-of-range for the new data, reset
		const [a, b] = xWindow;
		const end = Math.max(0, n - 1);
		// A short series cannot span four steps; avoid repeatedly assigning an
		// identical array while the fallback window remains shorter than four.
		if ((n <= 1 || b >= n || a < 0 || b - a < 4 || b <= a) && (a !== 0 || b !== end)) {
			xWindow = [0, end];
		}
	});

	// Effective window — clamped and validated, never causes a reactive loop because
	// it's a $derived (read-only) that reads from xWindow.
	let effectiveWindow = $derived.by((): [number, number] => {
		const n = totalX;
		if (n <= 1) return [0, 0];
		const [a, b] = xWindow;
		const ca = Math.max(0, Math.min(a, n - 1));
		const cb = Math.max(0, Math.min(b, n - 1));
		if (cb <= ca || cb - ca < 4) return [0, n - 1];
		return [ca, cb];
	});

	// ── Quantile bands (declared before allValues so it can gate visibility) ────
	let bands = $derived.by(() => {
		if (!forecastResult || quantileLevels.length === 0) return [];
		return buildQuantileBands(forecastResult.quantiles, quantileLevels);
	});

	// ── y domain — VISIBLE layers only ──────────────────────────────────────────
	let allValues = $derived.by(() => {
		const vals: number[] = [];
		// Y-domain reflects VISIBLE layers within the VISIBLE x-window, so zooming
		// re-fits the y-axis to the data actually on screen.
		const [winA, winB] = effectiveWindow;
		const pushWindowed = (arr: (number | null | undefined)[], xOffset: number) => {
			const i0 = Math.max(0, winA - xOffset);
			const i1 = Math.min(arr.length - 1, winB - xOffset);
			for (let i = i0; i <= i1; i++) {
				const v = arr[i];
				if (v != null && isFinite(v as number)) vals.push(v as number);
			}
		};

		// history occupies global x-indices [0, L-1]
		if (visible.history) {
			pushWindowed(historyValues, 0);
		}

		if (forecastResult) {
			// forecast arrays occupy global x-indices [L, L+horizon-1]
			// median / mean
			if (visible.median) {
				const nearestLevel = [...quantileLevels].sort(
					(a, b) => Math.abs(a - 0.5) - Math.abs(b - 0.5)
				)[0];
				const key = nearestLevel !== undefined ? quantileKey(nearestLevel) : '';
				const arr = forecastResult.quantiles[key] ?? forecastResult.mean;
				pushWindowed(arr, L);
				// Also include mean so it stays in range when visible
				pushWindowed(forecastResult.mean, L);
			}

			// bands: outer = bands[0], inner = bands[1]; extras always visible
			for (let i = 0; i < bands.length; i++) {
				const chipId: ChipId = i === 0 ? 'band-outer' : 'band-inner';
				const bandVisible = i <= 1 ? visible[chipId] : true;
				if (bandVisible) {
					pushWindowed(bands[i].upper, L);
					pushWindowed(bands[i].lower, L);
				}
			}

			// ground truth
			if (visible.truth && groundTruth) {
				pushWindowed(groundTruth, L);
			}

			// base comparison median
			if (visible.compare && baseResult) {
				const baseSeries =
					baseResult.forecasts.find((f) => f.id === forecastResult.id) ?? baseResult.forecasts[0];
				if (baseSeries) {
					const nearestLevel = [...baseResult.quantile_levels].sort(
						(a, b) => Math.abs(a - 0.5) - Math.abs(b - 0.5)
					)[0];
					const key = nearestLevel !== undefined ? quantileKey(nearestLevel) : '';
					const arr = baseSeries.quantiles[key] ?? baseSeries.mean;
					if (arr) pushWindowed(arr, L);
				}
			}
		}

		return vals;
	});

	let yMin = $derived(
		allValues.length > 0 ? Math.min(...allValues) - Math.abs(Math.min(...allValues)) * 0.05 : 0
	);
	let yMax = $derived(
		allValues.length > 0 ? Math.max(...allValues) + Math.abs(Math.max(...allValues)) * 0.05 : 1
	);

	// ── Scale functions ──────────────────────────────────────────────────────────
	function scaleX(idx: number): number {
		const [a, b] = effectiveWindow;
		const span = b - a;
		if (span <= 0) return PADDING.left;
		return PADDING.left + ((idx - a) / span) * plotW;
	}

	function scaleY(v: number): number {
		const range = yMax - yMin;
		if (range === 0) return PADDING.top + plotH / 2;
		return PADDING.top + plotH - ((v - yMin) / range) * plotH;
	}

	// ── History path (NaN gaps, windowed) ────────────────────────────────────────
	let historyPath = $derived.by(() => {
		let d = '';
		let move = true;
		const [winA, winB] = effectiveWindow;
		const iMax = Math.min(L - 1, winB);
		for (let i = winA; i <= iMax; i++) {
			if (i < 0 || i >= historyValues.length) continue;
			const v = historyValues[i];
			if (v == null || !isFinite(v as number)) {
				move = true;
				continue;
			}
			const x = scaleX(i);
			const y = scaleY(v as number);
			d += move ? `M ${x} ${y}` : ` L ${x} ${y}`;
			move = false;
		}
		return d;
	});

	// ── Forecast boundary x (between last context pt and first forecast pt) ───────
	let nowX = $derived(L > 0 ? scaleX(L - 0.5) : PADDING.left);

	/** Build a closed SVG path for one band over the forecast region (windowed) */
	function bandPath(band: QuantileBand): string {
		if (!band.upper.length || !band.lower.length) return '';

		const [winA, winB] = effectiveWindow;
		// Forecast index range within the window
		const fiStart = Math.max(0, winA - L);
		const fiEnd = Math.min(horizon - 1, winB - L);

		if (fiStart > fiEnd) return '';

		// Forward along upper
		let d = '';
		let move = true;
		for (let i = fiStart; i <= fiEnd; i++) {
			const v = band.upper[i];
			if (v == null || !isFinite(v)) {
				move = true;
				continue;
			}
			const x = scaleX(L + i);
			const y = scaleY(v);
			d += move ? `M ${x} ${y}` : ` L ${x} ${y}`;
			move = false;
		}
		// Reverse along lower
		for (let i = fiEnd; i >= fiStart; i--) {
			const v = band.lower[i];
			if (v == null || !isFinite(v)) {
				continue;
			}
			const x = scaleX(L + i);
			const y = scaleY(v);
			d += ` L ${x} ${y}`;
		}
		d += ' Z';
		return d;
	}

	// Whether the median line is drawn from an actual quantile (vs falling back to mean)
	let medianUsesQuantile = $derived.by(() => {
		if (!forecastResult || quantileLevels.length === 0) return false;
		const nearestLevel = [...quantileLevels].sort(
			(a, b) => Math.abs(a - 0.5) - Math.abs(b - 0.5)
		)[0];
		const key = nearestLevel !== undefined ? quantileKey(nearestLevel) : '';
		return key !== '' && forecastResult.quantiles[key] != null;
	});

	// ── Ground-truth (actuals) line over the forecast region (windowed) ────────
	let truthPath = $derived.by(() => {
		if (!groundTruth || !groundTruth.some((v) => v != null)) return '';
		const [winA, winB] = effectiveWindow;
		const fiStart = Math.max(0, winA - L);
		const fiEnd = Math.min(horizon - 1, winB - L);

		let d = '';
		let move = true;
		// Bridge from the last history point so the actuals read as a continuation.
		const lastHist = [...historyValues].reverse().find((v) => v != null && isFinite(v as number));
		if (
			lastHist != null &&
			isFinite(lastHist as number) &&
			groundTruth[0] != null &&
			isFinite(groundTruth[0] as number)
		) {
			d += `M ${scaleX(L - 1)} ${scaleY(lastHist as number)} L ${scaleX(L)} ${scaleY(groundTruth[0] as number)}`;
			move = false;
		}
		for (let i = fiStart; i <= fiEnd; i++) {
			const v = groundTruth[i];
			if (v == null || !isFinite(v)) {
				move = true;
				continue;
			}
			const x = scaleX(L + i);
			const y = scaleY(v);
			d += move ? `M ${x} ${y}` : ` L ${x} ${y}`;
			move = false;
		}
		return d;
	});

	// ── Median (0.5) line (windowed) ─────────────────────────────────────────────
	let medianPath = $derived.by(() => {
		if (!forecastResult) return '';
		const nearestLevel = [...quantileLevels].sort(
			(a, b) => Math.abs(a - 0.5) - Math.abs(b - 0.5)
		)[0];
		const key = nearestLevel !== undefined ? quantileKey(nearestLevel) : '';
		const arr = forecastResult.quantiles[key] ?? forecastResult.mean;
		if (!arr) return '';

		const [winA, winB] = effectiveWindow;
		const fiStart = Math.max(0, winA - L);
		const fiEnd = Math.min(horizon - 1, winB - L);

		let d = '';
		let move = true;
		// Bridge from last history point to first median point
		const lastHist = [...historyValues].reverse().find((v) => v != null && isFinite(v as number));
		if (
			lastHist != null &&
			isFinite(lastHist as number) &&
			arr[0] != null &&
			isFinite(arr[0] as number)
		) {
			d += `M ${scaleX(L - 1)} ${scaleY(lastHist as number)} L ${scaleX(L)} ${scaleY(arr[0] as number)}`;
			move = false;
		}

		for (let i = fiStart; i <= fiEnd; i++) {
			const v = arr[i];
			if (v == null || !isFinite(v)) {
				move = true;
				continue;
			}
			const x = scaleX(L + i);
			const y = scaleY(v);
			d += move ? ` M ${x} ${y}` : ` L ${x} ${y}`;
			move = false;
		}
		return d;
	});

	// ── Mean line (dashed, windowed) ──────────────────────────────────────────────
	let meanPath = $derived.by(() => {
		if (!forecastResult) return '';
		const arr = forecastResult.mean;
		const [winA, winB] = effectiveWindow;
		const fiStart = Math.max(0, winA - L);
		const fiEnd = Math.min(horizon - 1, winB - L);

		let d = '';
		let move = true;
		for (let i = fiStart; i <= fiEnd; i++) {
			const v = arr[i];
			if (v == null || !isFinite(v)) {
				move = true;
				continue;
			}
			const x = scaleX(L + i);
			const y = scaleY(v);
			d += move ? `M ${x} ${y}` : ` L ${x} ${y}`;
			move = false;
		}
		return d;
	});

	// ── Base-model comparison median path (dashed COMPARE line, windowed) ─────────
	let baseMedianPath = $derived.by(() => {
		if (!baseResult || !forecastResult) return '';
		// Find the base series matching the primary forecastResult id, fallback to first
		const baseSeries =
			baseResult.forecasts.find((f) => f.id === forecastResult.id) ?? baseResult.forecasts[0];
		if (!baseSeries) return '';

		const nearestLevel = [...baseResult.quantile_levels].sort(
			(a, b) => Math.abs(a - 0.5) - Math.abs(b - 0.5)
		)[0];
		const key = nearestLevel !== undefined ? quantileKey(nearestLevel) : '';
		const arr = baseSeries.quantiles[key] ?? baseSeries.mean;
		if (!arr) return '';

		const [winA, winB] = effectiveWindow;
		const fiStart = Math.max(0, winA - L);
		const fiEnd = Math.min(horizon - 1, winB - L);

		let d = '';
		let move = true;
		// Bridge from last history point to first base-median point (mirrors medianPath)
		const lastHist = [...historyValues].reverse().find((v) => v != null && isFinite(v as number));
		if (
			lastHist != null &&
			isFinite(lastHist as number) &&
			arr[0] != null &&
			isFinite(arr[0] as number)
		) {
			d += `M ${scaleX(L - 1)} ${scaleY(lastHist as number)} L ${scaleX(L)} ${scaleY(arr[0] as number)}`;
			move = false;
		}

		for (let i = fiStart; i <= fiEnd; i++) {
			const v = arr[i];
			if (v == null || !isFinite(v)) {
				move = true;
				continue;
			}
			const x = scaleX(L + i);
			const y = scaleY(v);
			d += move ? ` M ${x} ${y}` : ` L ${x} ${y}`;
			move = false;
		}
		return d;
	});

	// ── Y-axis ticks (≤6, compact-formatted, class="tick-label") ─────────────────
	const yTickFmt = new Intl.NumberFormat('en', {
		notation: 'compact',
		maximumSignificantDigits: 3
	});

	let yTicks = $derived.by(() => {
		const range = yMax - yMin;
		const tickCount = 5; // 5 intervals → 6 tick values (≤6)
		const step = range / tickCount;
		return Array.from({ length: tickCount + 1 }, (_, i) => yMin + step * i);
	});

	// ── X-axis ticks: only show ticks within the visible effectiveWindow ──────────
	let xTicks = $derived.by(() => {
		const [winA, winB] = effectiveWindow;
		const span = winB - winA;
		const step = Math.max(1, Math.ceil((span + 1) / 8));
		const ticks: number[] = [];
		// Align to multiples of step starting from 0 for consistency
		const firstTick = Math.ceil(winA / step) * step;
		for (let i = firstTick; i <= winB; i += step) {
			ticks.push(i);
		}
		// Always include winA if no tick aligns closely
		if (ticks.length === 0 || ticks[0] > winA + step) {
			ticks.unshift(winA);
		}
		return ticks;
	});

	// ── Hover crosshair ──────────────────────────────────────────────────────────
	let hoverX = $state<number | null>(null);
	let hoverStep = $state<number | null>(null);

	function handleMouseMove(e: MouseEvent) {
		if (mini) return;
		const svg = (e.currentTarget as SVGElement).getBoundingClientRect();
		const relX = e.clientX - svg.left;
		// Convert from screen pixels to viewBox units
		const scale = WIDTH / svg.width;
		const vbX = relX * scale;
		const [winA, winB] = effectiveWindow;
		const span = winB - winA;
		const dataIdx = winA + ((vbX - PADDING.left) / plotW) * span;
		const snapped = Math.round(Math.max(winA, Math.min(winB, dataIdx)));
		hoverX = scaleX(snapped);
		hoverStep = snapped;
	}

	function handleMouseLeave() {
		if (mini) return;
		hoverX = null;
		hoverStep = null;
	}

	// ── Wheel zoom ────────────────────────────────────────────────────────────────
	function handleWheel(e: WheelEvent) {
		if (mini) return;
		e.preventDefault();
		const svg = (e.currentTarget as SVGElement).getBoundingClientRect();
		const [winA, winB] = effectiveWindow;
		const span = winB - winA;

		// Convert clientX to viewBox fraction
		const scale = WIDTH / svg.width;
		const vbX = (e.clientX - svg.left) * scale;
		const fracX = Math.max(0, Math.min(1, (vbX - PADDING.left) / plotW));

		// Zoom factor: deltaY < 0 = zoom in (smaller window), deltaY > 0 = zoom out
		const factor = e.deltaY < 0 ? 0.8 : 1.25;
		const newSpan = Math.max(4, Math.round(span * factor));

		// Zoom around cursor position
		let newA = Math.round(winA + (span - newSpan) * fracX);
		let newB = newA + newSpan;

		// Clamp to [0, totalX-1]
		const n = totalX;
		if (newA < 0) {
			newA = 0;
			newB = Math.min(n - 1, newSpan);
		}
		if (newB >= n) {
			newB = n - 1;
			newA = Math.max(0, n - 1 - newSpan);
		}

		xWindow = [newA, newB];
	}

	// ── Pointer drag pan ──────────────────────────────────────────────────────────
	let dragStartX = $state<number | null>(null);
	let dragStartWindow = $state<[number, number] | null>(null);

	function handlePointerDown(e: PointerEvent) {
		if (mini) return;
		dragStartX = e.clientX;
		dragStartWindow = [...effectiveWindow] as [number, number];
		(e.currentTarget as SVGElement).setPointerCapture(e.pointerId);
	}

	function handlePointerMove(e: PointerEvent) {
		if (mini || dragStartX === null || dragStartWindow === null) return;
		const svg = (e.currentTarget as SVGElement).getBoundingClientRect();
		const scale = WIDTH / svg.width;
		const dxVB = (e.clientX - dragStartX) * scale;
		const [winA, winB] = dragStartWindow;
		const span = winB - winA;
		const dIdx = Math.round(-(dxVB / plotW) * span);

		const n = totalX;
		let newA = winA + dIdx;
		let newB = winB + dIdx;
		if (newA < 0) {
			newA = 0;
			newB = span;
		}
		if (newB >= n) {
			newB = n - 1;
			newA = n - 1 - span;
		}

		xWindow = [newA, newB];
	}

	function handlePointerUp(e: PointerEvent) {
		if (mini) return;
		(e.currentTarget as SVGElement).releasePointerCapture(e.pointerId);
		dragStartX = null;
		dragStartWindow = null;
	}

	// ── Double-click reset ────────────────────────────────────────────────────────
	function handleDblClick() {
		if (mini) return;
		xWindow = [0, totalX - 1];
	}

	// ── Hover tooltip values ─────────────────────────────────────────────────────
	let hoverHistVal = $derived(
		hoverStep !== null && hoverStep < historyValues.length ? historyValues[hoverStep] : null
	);
	let hoverForecastIdx = $derived(hoverStep !== null && hoverStep >= L ? hoverStep - L : null);
	let hoverMedian = $derived.by(() => {
		if (hoverForecastIdx == null || !forecastResult) return null;
		const nearestLevel = [...quantileLevels].sort(
			(a, b) => Math.abs(a - 0.5) - Math.abs(b - 0.5)
		)[0];
		const key = nearestLevel !== undefined ? quantileKey(nearestLevel) : '';
		return forecastResult.quantiles[key]?.[hoverForecastIdx] ?? null;
	});
	let hoverMean = $derived(
		hoverForecastIdx != null && forecastResult ? forecastResult.mean[hoverForecastIdx] : null
	);

	// Outer-band (p10/p90) values at the hovered forecast step
	let hoverOuterLo = $derived.by(() => {
		if (hoverForecastIdx == null || bands.length === 0) return null;
		const v = bands[0].lower[hoverForecastIdx];
		return v != null && isFinite(v) ? v : null;
	});
	let hoverOuterHi = $derived.by(() => {
		if (hoverForecastIdx == null || bands.length === 0) return null;
		const v = bands[0].upper[hoverForecastIdx];
		return v != null && isFinite(v) ? v : null;
	});
	let hoverOuterLoLevel = $derived(bands.length > 0 ? bands[0].lowerLevel : 0.1);
	let hoverOuterHiLevel = $derived(bands.length > 0 ? bands[0].upperLevel : 0.9);
</script>

{#if historyValues.length === 0 && !forecastResult}
	<div
		class="flex h-48 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground"
	>
		No data to display
	</div>
{:else if mini}
	<!-- Mini mode: compact view, no legend/tooltip/zoom -->
	<svg
		viewBox="0 0 {WIDTH} {HEIGHT}"
		class="w-full"
		preserveAspectRatio="xMidYMid meet"
		role="img"
		aria-label="Mini forecast chart"
		data-testid="forecast-chart"
	>
		<!-- Forecast-region muted tint -->
		{#if forecastResult && L > 0}
			<rect
				x={nowX}
				y={PADDING.top}
				width={WIDTH - PADDING.right - nowX}
				height={plotH}
				fill="var(--muted)"
				fill-opacity="0.35"
			/>
		{/if}

		<!-- Outer band only (bands[0]) -->
		{#if bands.length > 0 && bands[0].upper.length > 0}
			<path
				d={bandPath(bands[0])}
				fill={primaryColor}
				fill-opacity={bands[0].opacity}
				stroke="none"
			/>
		{/if}

		<!-- History line -->
		{#if historyPath && visible.history}
			<path d={historyPath} fill="none" stroke={HISTORY} stroke-opacity="0.6" stroke-width="1.5" />
		{/if}

		<!-- Median line -->
		{#if medianPath}
			<path
				d={medianPath}
				fill="none"
				stroke={primaryColor}
				stroke-width={MEDIAN_STROKE_WIDTH}
				stroke-linejoin="round"
				stroke-linecap="round"
			/>
		{/if}

		<!-- X-axis ticks -->
		{#each xTicks as xt}
			<text
				x={scaleX(xt)}
				y={PADDING.top + plotH + 16}
				text-anchor="middle"
				class="fill-muted-foreground text-[8px]"
				data-testid="x-tick"
			>
				{xt}
			</text>
		{/each}
	</svg>
{:else}
	<div class="flex flex-col gap-1">
		<!-- Legend chips (data-driven; Task 4 adds 'compare' via same mechanism) -->
		<div class="flex flex-wrap gap-1.5 px-1">
			{#each chipDefs as chip}
				<button
					data-chip={chip.id}
					aria-pressed={visible[chip.id] ? 'true' : 'false'}
					class="inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] transition-opacity {visible[
						chip.id
					]
						? 'opacity-100'
						: 'line-through opacity-40'}"
					style="color: {AXIS_TEXT}; border-color: color-mix(in srgb, {chip.color} 35%, transparent);"
					onclick={() => {
						visible[chip.id] = !visible[chip.id];
					}}
				>
					<span
						class="inline-block h-2 w-2 flex-shrink-0 rounded-sm"
						style="background-color: {chip.color}; opacity: {chip.swatchOpacity};"
					></span>
					{chip.label}
				</button>
			{/each}
		</div>

		<!-- Fan chart SVG -->
		<svg
			viewBox="0 0 {WIDTH} {HEIGHT}"
			class="w-full"
			preserveAspectRatio="xMidYMid meet"
			role="img"
			aria-label="Forecast fan chart"
			data-testid="forecast-chart"
			onmousemove={handleMouseMove}
			onmouseleave={handleMouseLeave}
			onwheel={handleWheel}
			ondblclick={handleDblClick}
			onpointerdown={handlePointerDown}
			onpointermove={handlePointerMove}
			onpointerup={handlePointerUp}
			onpointercancel={handlePointerUp}
			style="cursor: grab;"
		>
			<!-- Forecast-region muted tint (behind all data layers) -->
			{#if forecastResult && L > 0}
				<rect
					x={nowX}
					y={PADDING.top}
					width={WIDTH - PADDING.right - nowX}
					height={plotH}
					fill="var(--muted)"
					fill-opacity="0.35"
				/>
			{/if}

			<!-- Y-axis grid lines + tick labels -->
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
					y={scaleY(tick) + 4}
					text-anchor="end"
					class="tick-label fill-muted-foreground text-[10px]"
				>
					{yTickFmt.format(tick)}
				</text>
			{/each}

			<!-- X-axis ticks: only show ticks within the visible window -->
			{#each xTicks as xt}
				<text
					x={scaleX(xt)}
					y={PADDING.top + plotH + 18}
					text-anchor="middle"
					class="fill-muted-foreground text-[9px]"
					data-testid="x-tick"
				>
					{xt}
				</text>
			{/each}

			<!-- X axis label -->
			<text
				x={PADDING.left + plotW / 2}
				y={HEIGHT - 4}
				text-anchor="middle"
				class="fill-muted-foreground text-[10px]"
			>
				Time index
			</text>

			<!-- Quantile bands (outer→inner); data-band="lo-hi" for toggling -->
			{#each bands as band, i}
				{@const bandChipId = i === 0 ? 'band-outer' : 'band-inner'}
				{@const bandVisible = i <= 1 ? visible[bandChipId] : true}
				{#if bandVisible && band.upper.length > 0 && band.lower.length > 0}
					<path
						d={bandPath(band)}
						data-band="{band.lowerLevel}-{band.upperLevel}"
						fill={primaryColor}
						fill-opacity={band.opacity}
						stroke="none"
					/>
				{/if}
			{/each}

			<!-- History line -->
			{#if historyPath && visible.history}
				<path
					d={historyPath}
					fill="none"
					stroke={HISTORY}
					stroke-opacity="0.6"
					stroke-width="1.5"
				/>
			{/if}

			<!-- Forecast boundary: dashed vertical line + "Now" label -->
			{#if forecastResult && L > 0}
				<line
					data-testid="forecast-boundary"
					x1={nowX}
					y1={PADDING.top}
					x2={nowX}
					y2={PADDING.top + plotH}
					stroke={primaryColor}
					stroke-opacity="0.5"
					stroke-dasharray="4,4"
					stroke-width="1"
				/>
				<text x={nowX + 4} y={PADDING.top + 10} class="fill-primary/70 text-[8px]">Now</text>
			{/if}

			<!-- Ground-truth actuals (chart-3, solid) -->
			{#if truthPath && visible.truth}
				<path
					data-testid="ground-truth-line"
					d={truthPath}
					fill="none"
					stroke={CHART_PALETTE[2]}
					stroke-width="1.5"
					stroke-linejoin="round"
					stroke-linecap="round"
				/>
			{/if}

			<!-- Base-model comparison median (dashed COMPARE color) -->
			{#if baseMedianPath && visible.compare}
				<path
					data-testid="base-median-path"
					d={baseMedianPath}
					fill="none"
					stroke={COMPARE}
					stroke-width={MEDIAN_STROKE_WIDTH}
					stroke-dasharray="8,4"
					stroke-linejoin="round"
					stroke-linecap="round"
				/>
			{/if}

			<!-- Median line -->
			{#if medianPath && visible.median}
				<path
					d={medianPath}
					fill="none"
					stroke={primaryColor}
					stroke-width={MEDIAN_STROKE_WIDTH}
					stroke-linejoin="round"
					stroke-linecap="round"
				/>
			{/if}

			<!-- Mean line (dashed): only when a real p50 quantile exists so the mean
			     line carries distinct information and doesn't overlap the median line. -->
			{#if meanPath && medianUsesQuantile && visible.median}
				<path
					d={meanPath}
					fill="none"
					stroke={AXIS_TEXT}
					stroke-width="1.5"
					stroke-dasharray="5,3"
				/>
			{/if}

			<!-- Hover crosshair -->
			{#if hoverX !== null}
				<line
					x1={hoverX}
					y1={PADDING.top}
					x2={hoverX}
					y2={PADDING.top + plotH}
					stroke="currentColor"
					stroke-opacity="0.25"
					stroke-width="1"
				/>
				<!-- Tooltip popover -->
				<g>
					{#if hoverHistVal != null && isFinite(hoverHistVal as number)}
						<rect
							x={Math.min(hoverX + 6, WIDTH - 120)}
							y={PADDING.top + 4}
							width={108}
							height={28}
							rx={3}
							fill={POPOVER_BG}
							stroke={POPOVER_BORDER}
							stroke-width="0.5"
						/>
						<text
							x={Math.min(hoverX + 10, WIDTH - 116)}
							y={PADDING.top + 15}
							class="fill-foreground text-[9px]"
							>t={hoverStep} hist: {(hoverHistVal as number).toFixed(3)}</text
						>
					{:else if hoverMedian != null && isFinite(hoverMedian as number)}
						{@const hasOuter = hoverOuterLo != null && hoverOuterHi != null}
						{@const hasDistinctMean =
							hoverMean != null && isFinite(hoverMean as number) && medianUsesQuantile}
						{@const tooltipH = 22 + (hasOuter ? 13 : 0) + (hasDistinctMean ? 13 : 0)}
						<rect
							x={Math.min(hoverX + 6, WIDTH - 170)}
							y={PADDING.top + 4}
							width={162}
							height={tooltipH}
							rx={3}
							fill={POPOVER_BG}
							stroke={POPOVER_BORDER}
							stroke-width="0.5"
						/>
						<text
							x={Math.min(hoverX + 10, WIDTH - 166)}
							y={PADDING.top + 15}
							class="fill-foreground text-[9px]"
							>step {(hoverStep ?? 0) - L + 1} p50: {(hoverMedian as number).toFixed(3)}</text
						>
						{#if hasOuter}
							<text
								x={Math.min(hoverX + 10, WIDTH - 166)}
								y={PADDING.top + 27}
								class="fill-muted-foreground text-[9px]"
								>p{Math.round(hoverOuterLoLevel * 100)}–p{Math.round(hoverOuterHiLevel * 100)}: {(
									hoverOuterLo as number
								).toFixed(2)} – {(hoverOuterHi as number).toFixed(2)}</text
							>
						{/if}
						{#if hasDistinctMean}
							<text
								x={Math.min(hoverX + 10, WIDTH - 166)}
								y={PADDING.top + 27 + (hasOuter ? 13 : 0)}
								class="fill-muted-foreground text-[9px]"
								>mean: {(hoverMean as number).toFixed(3)}</text
							>
						{/if}
					{/if}
				</g>
			{/if}
		</svg>
	</div>
{/if}
