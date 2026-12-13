import { describe, it, expect } from 'vitest';
import { resourceMonitorStore } from '$lib/stores/resource-monitor.svelte';

/**
 * THE BADGE SAID "NaN% ctx".
 *
 * /slots is a server struct that has gained and lost members across releases,
 * and a single slot without n_decoded made the whole sum NaN, which the config
 * sidebar rendered verbatim next to values that were telling the truth.
 */
describe('resourceMonitorStore.contextUsage', () => {
	it('is null when there are no slots', () => {
		resourceMonitorStore.slots = [];
		expect(resourceMonitorStore.contextUsage).toBeNull();
	});

	it('reports a finite percentage for well-formed slots', () => {
		resourceMonitorStore.slots = [
			{ id: 0, n_ctx: 1000, n_decoded: 250 },
			{ id: 1, n_ctx: 1000, n_decoded: 250 }
		] as never;
		const ctx = resourceMonitorStore.contextUsage;
		expect(ctx).not.toBeNull();
		expect(ctx!.percent).toBeCloseTo(25);
	});

	it('never yields NaN when a slot omits n_decoded', () => {
		resourceMonitorStore.slots = [
			{ id: 0, n_ctx: 4096, n_decoded: 512 },
			{ id: 1, n_ctx: 4096 }
		] as never;
		const ctx = resourceMonitorStore.contextUsage;
		expect(ctx).not.toBeNull();
		expect(Number.isFinite(ctx!.percent)).toBe(true);
		expect(Number.isFinite(ctx!.used)).toBe(true);
		expect(ctx!.percent).toBeCloseTo((512 / 8192) * 100);
	});

	it('is null rather than 0% when no slot reports a context size', () => {
		resourceMonitorStore.slots = [{ id: 0, n_decoded: 10 }] as never;
		expect(resourceMonitorStore.contextUsage).toBeNull();
	});
});
