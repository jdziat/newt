import { beforeEach, afterEach, describe, expect, it, vi } from 'vitest';
import type { HistoryGeneration } from '$lib/types';

const id = 'img-' + 'a'.repeat(32);
const otherId = 'img-' + 'b'.repeat(32);
const getGeneration = vi.fn();
const getStatus = vi.fn();
const getHistory = vi.fn();
vi.mock('$lib/db/generations', () => ({
	GenerationsDB: {
		getAll: vi.fn(async () => []),
		add: vi.fn(async () => {}),
		remove: vi.fn(),
		clearAll: vi.fn(),
		clearByType: vi.fn()
	}
}));
vi.mock('$lib/services/image-generation', () => ({
	ImageGenerationService: {
		getGeneration: (...args: unknown[]) => getGeneration(...args),
		getStatus: (...args: unknown[]) => getStatus(...args)
	}
}));
vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: {
		getStatus: vi.fn(async () => ({ is_generating: false })),
		getHistory: (...args: unknown[]) => getHistory(...args)
	}
}));

const row = (status: 'pending' | 'completed' | 'failed'): HistoryGeneration => ({
	id,
	type: 'image',
	model: 'm',
	created_at: 1,
	prompt: 'same render',
	status,
	params: { n: 2, image_conditioned: true },
	retention: { status: status === 'pending' ? 'pending' : 'retained' },
	artifacts:
		status === 'pending'
			? []
			: [0, 1].map((index) => ({
					index,
					url: `./v1/images/generations/${id}/artifacts/${index}`,
					mime: 'image/png' as const,
					bytes: 100
				}))
});
let store: typeof import('$lib/stores/generation-activity.svelte').activityStore;
beforeEach(async () => {
	vi.useFakeTimers();
	vi.resetModules();
	getStatus.mockReset().mockResolvedValue({
		is_generating: false,
		generation_id: '',
		current_step: 0,
		total_steps: 10,
		progress: 0
	});
	getGeneration.mockReset().mockResolvedValue(row('pending'));
	getHistory
		.mockReset()
		.mockImplementation(async (kind: string) => (kind === 'images' ? [row('pending')] : []));
	store = (await import('$lib/stores/generation-activity.svelte')).activityStore;
	store.recentGenerations = [];
	store.clearActive();
	await store.loadServerHistory();
});
afterEach(async () => {
	getGeneration.mockResolvedValue(row('completed'));
	await vi.advanceTimersByTimeAsync(1000);
	vi.clearAllTimers();
	vi.useRealTimers();
});

describe('automatic recovery of exact pending image IDs', () => {
	it('recovers a pending row even when status already says idle, without refresh', async () => {
		expect(store.images[0].status).toBe('pending');
		await vi.advanceTimersByTimeAsync(1000);
		expect(store.images[0].status).toBe('pending');
		getGeneration.mockResolvedValue(row('completed'));
		await vi.advanceTimersByTimeAsync(1000);
		expect(store.images).toHaveLength(1);
		expect(store.images[0]).toMatchObject({ id, status: 'completed', image_conditioned: true });
		expect(store.images[0].artifacts).toHaveLength(2);
		const count = getGeneration.mock.calls.length;
		await vi.advanceTimersByTimeAsync(5000);
		expect(getGeneration).toHaveBeenCalledTimes(count);
	});

	it('adopts the server ID and never attributes the next render’s steps to it', async () => {
		getStatus.mockResolvedValue({
			is_generating: true,
			generation_id: id,
			current_step: 2,
			total_steps: 10,
			progress: 0.2
		});
		await store.reconcileWithServer();
		expect(store.activeGeneration?.generationId).toBe(id);
		getStatus.mockResolvedValue({
			is_generating: true,
			generation_id: otherId,
			current_step: 8,
			total_steps: 10,
			progress: 0.8
		});
		await vi.advanceTimersByTimeAsync(1000);
		expect(store.activeGeneration?.step).toBe(2);
		getGeneration.mockResolvedValue(row('failed'));
		await vi.advanceTimersByTimeAsync(1000);
		expect(store.activeGeneration).toBeNull();
		expect(store.images[0].status).toBe('failed');
		expect(store.images[0].artifacts).toHaveLength(2);
	});

	it('retries a transient authenticated manifest fetch failure', async () => {
		getGeneration.mockRejectedValueOnce(new Error('HTTP 503')).mockResolvedValue(row('completed'));
		await vi.advanceTimersByTimeAsync(1000);
		expect(store.images[0].status).toBe('pending');
		await vi.advanceTimersByTimeAsync(1000);
		expect(store.images[0].status).toBe('completed');
	});

	it('does not regress terminal metadata when an earlier history request returns pending', async () => {
		getGeneration.mockResolvedValue(row('completed'));
		await vi.advanceTimersByTimeAsync(1000);
		await store.loadServerHistory();
		expect(store.images[0].status).toBe('completed');
		expect(store.images[0].artifacts).toHaveLength(2);
	});
});
