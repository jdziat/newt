import { describe, it, expect } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { tick } from 'svelte';
import ForecastFanChart from '$lib/components/app/forecast/ForecastFanChart.svelte';
import type { ForecastResult } from '$lib/types/forecast';

/**
 * 2-band fixture: levels [0.1, 0.25, 0.5, 0.75, 0.9], horizon 4, history 8 pts.
 * Extreme outliers ONLY in the outer band (p10/p90) so hiding that band visibly
 * shrinks the y-range, which test (c) asserts.
 */
const levels = [0.1, 0.25, 0.5, 0.75, 0.9];
const horizon = 4;
const historyValues = [1, 2, 3, 4, 5, 6, 7, 8];

const forecastResult: ForecastResult = {
	id: 'target',
	quantiles: {
		'0.1':  [-100, 1, 1, 1],  // outer-band lower  (extreme)
		'0.25': [2,    2, 2, 2],
		'0.5':  [5,    5, 5, 5],
		'0.75': [8,    8, 8, 8],
		'0.9':  [100,  9, 9, 9],  // outer-band upper  (extreme)
	},
	mean: [5, 5, 5, 5],
};

const defaultProps = { historyValues, forecastResult, quantileLevels: levels, horizon };

/** Helper: get all x-tick label texts */
function getXTickTexts(): string[] {
	return Array.from(document.querySelectorAll('[data-testid="x-tick"]')).map(
		(t) => t.textContent ?? ''
	);
}

describe('ForecastFanChart', () => {
	it('(a) legend renders 4 chips, all aria-pressed="true"', () => {
		render(ForecastFanChart, defaultProps);
		const chips = document.querySelectorAll('[data-chip]');
		expect(chips.length).toBe(4);
		chips.forEach((chip) => {
			expect(chip.getAttribute('aria-pressed')).toBe('true');
		});
	});

	it('(b) clicking band-outer chip removes the outer band path', async () => {
		render(ForecastFanChart, defaultProps);
		// Outer band path must exist initially
		expect(document.querySelector('[data-band="0.1-0.9"]')).not.toBeNull();
		// Toggle off
		const chip = document.querySelector('[data-chip="band-outer"]') as HTMLElement;
		expect(chip).not.toBeNull();
		chip.click();
		await tick();
		// Outer band path must be gone
		expect(document.querySelector('[data-band="0.1-0.9"]')).toBeNull();
	});

	it('(c) hiding outer band (which contains outliers) shrinks the y-axis max', async () => {
		render(ForecastFanChart, defaultProps);

		const maxTick = () => {
			const ticks = document.querySelectorAll('.tick-label');
			return Math.max(...Array.from(ticks).map((el) => parseFloat(el.textContent ?? '0')));
		};

		const maxBefore = maxTick();

		// Hide the outer band
		const chip = document.querySelector('[data-chip="band-outer"]') as HTMLElement;
		chip.click();
		await tick();

		const maxAfter = maxTick();
		expect(maxAfter).toBeLessThan(maxBefore);
	});

	it('(d) forecast-boundary line exists', () => {
		render(ForecastFanChart, defaultProps);
		expect(document.querySelector('[data-testid="forecast-boundary"]')).not.toBeNull();
	});

	it('(e) y-axis renders at least 4 tick labels', () => {
		render(ForecastFanChart, defaultProps);
		const ticks = document.querySelectorAll('.tick-label');
		expect(ticks.length).toBeGreaterThanOrEqual(4);
	});

	// ── Zoom / Pan tests ─────────────────────────────────────────────────────────

	it('(zoom-a) wheel event narrows x-range', async () => {
		render(ForecastFanChart, defaultProps);
		await tick();

		const svg = document.querySelector('[data-testid="forecast-chart"]') as SVGSVGElement;
		expect(svg).not.toBeNull();

		const ticksBefore = getXTickTexts();

		const rect = svg.getBoundingClientRect();
		// Fire wheel with zoom-in at right portion of chart (80% from left)
		svg.dispatchEvent(
			new WheelEvent('wheel', {
				deltaY: -100,
				clientX: rect.left + rect.width * 0.8,
				clientY: rect.top + rect.height * 0.5,
				bubbles: true,
				cancelable: true
			})
		);
		await tick();

		const ticksAfter = getXTickTexts();
		// After zoom-in toward the right, the first tick should NOT be "0" anymore
		expect(ticksAfter[0]).not.toBe('0');
		// Sanity: ticks changed
		expect(ticksAfter.join(',')).not.toBe(ticksBefore.join(','));
	});

	it('(zoom-b) double-click resets to full range', async () => {
		render(ForecastFanChart, defaultProps);
		await tick();

		const svg = document.querySelector('[data-testid="forecast-chart"]') as SVGSVGElement;
		const rect = svg.getBoundingClientRect();

		// First zoom in
		svg.dispatchEvent(
			new WheelEvent('wheel', {
				deltaY: -100,
				clientX: rect.left + rect.width * 0.8,
				clientY: rect.top + rect.height * 0.5,
				bubbles: true,
				cancelable: true
			})
		);
		await tick();

		// Then double-click to reset
		svg.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
		await tick();

		const ticks = getXTickTexts();
		// After reset, "0" should be among the x-tick labels
		expect(ticks.some((t) => t === '0')).toBe(true);
	});

	it('(zoom-c) drag pans the visible window', async () => {
		render(ForecastFanChart, defaultProps);
		await tick();

		const svg = document.querySelector('[data-testid="forecast-chart"]') as SVGSVGElement;
		const rect = svg.getBoundingClientRect();

		// Zoom in first so there's room to pan
		svg.dispatchEvent(
			new WheelEvent('wheel', {
				deltaY: -100,
				clientX: rect.left + rect.width * 0.5,
				clientY: rect.top + rect.height * 0.5,
				bubbles: true,
				cancelable: true
			})
		);
		await tick();

		const ticksBeforePan = getXTickTexts();

		// Drag: pointerdown at center-left, pointermove 50px right, pointerup
		const startX = rect.left + rect.width * 0.3;
		svg.dispatchEvent(
			new PointerEvent('pointerdown', {
				clientX: startX,
				clientY: rect.top + rect.height * 0.5,
				bubbles: true,
				pointerId: 1
			})
		);
		svg.dispatchEvent(
			new PointerEvent('pointermove', {
				clientX: startX + 50,
				clientY: rect.top + rect.height * 0.5,
				bubbles: true,
				pointerId: 1
			})
		);
		svg.dispatchEvent(
			new PointerEvent('pointerup', {
				clientX: startX + 50,
				clientY: rect.top + rect.height * 0.5,
				bubbles: true,
				pointerId: 1
			})
		);
		await tick();

		const ticksAfterPan = getXTickTexts();
		// Panning should shift the ticks
		expect(ticksAfterPan.join(',')).not.toBe(ticksBeforePan.join(','));
	});

	it('(zoom-d) zoom survives legend chip toggle', async () => {
		render(ForecastFanChart, defaultProps);
		await tick();

		const svg = document.querySelector('[data-testid="forecast-chart"]') as SVGSVGElement;
		const rect = svg.getBoundingClientRect();

		// Zoom in to right portion
		svg.dispatchEvent(
			new WheelEvent('wheel', {
				deltaY: -100,
				clientX: rect.left + rect.width * 0.8,
				clientY: rect.top + rect.height * 0.5,
				bubbles: true,
				cancelable: true
			})
		);
		await tick();

		const firstTickAfterZoom = getXTickTexts()[0];
		expect(firstTickAfterZoom).not.toBe('0');

		// Toggle a legend chip
		const chip = document.querySelector('[data-chip="history"]') as HTMLElement;
		chip.click();
		await tick();

		// Window should be preserved — first tick should still NOT be "0"
		const firstTickAfterToggle = getXTickTexts()[0];
		expect(firstTickAfterToggle).not.toBe('0');
	});

	it('(zoom-e) auto-reset on shorter data', async () => {
		const { rerender } = render(ForecastFanChart, defaultProps);
		await tick();

		const svg = document.querySelector('[data-testid="forecast-chart"]') as SVGSVGElement;
		const rect = svg.getBoundingClientRect();

		// Zoom in
		svg.dispatchEvent(
			new WheelEvent('wheel', {
				deltaY: -100,
				clientX: rect.left + rect.width * 0.8,
				clientY: rect.top + rect.height * 0.5,
				bubbles: true,
				cancelable: true
			})
		);
		await tick();

		// Re-render with much shorter data (totalX = 5)
		await rerender({
			historyValues: [1, 2, 3],
			forecastResult: {
				id: 'target',
				quantiles: { '0.5': [5, 5] },
				mean: [5, 5],
			},
			quantileLevels: [0.5],
			horizon: 2,
		});
		await tick();

		const ticks = getXTickTexts();
		// After data shrinks, window auto-resets → "0" should be in ticks
		expect(ticks.some((t) => t === '0')).toBe(true);
	});
});
