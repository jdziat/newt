import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { collectionsTrainingStore } from '$lib/stores/collections-training.svelte';
import { CollectionsService, CollectionsHttpError } from '$lib/services/collections';

// ── Mock CollectionsService, capturing the SSE callbacks ────────────────────────

const h = vi.hoisted(() => ({
	captured: { onEvent: null, onError: null, onDone: null } as {
		onEvent: ((e: unknown) => void) | null;
		onError: ((e: Error) => void) | null;
		onDone: (() => void) | null;
	}
}));

vi.mock('$lib/services/collections', () => ({
	CollectionsService: {
		streamJobEvents: vi.fn(
			(
				_id: string,
				_jid: string,
				onEvent: (e: unknown) => void,
				onError?: (e: Error) => void,
				onDone?: () => void
			) => {
				h.captured.onEvent = onEvent;
				h.captured.onError = onError ?? null;
				h.captured.onDone = onDone ?? null;
				return new AbortController();
			}
		),
		getJob: vi.fn(),
		cancelJob: vi.fn().mockResolvedValue(undefined)
	},
	CollectionsHttpError: class CollectionsHttpError extends Error {
		status: number;
		constructor(message: string, status: number) {
			super(message);
			this.name = 'CollectionsHttpError';
			this.status = status;
		}
	}
}));

const POLL_MS = 2000;

beforeEach(() => {
	vi.clearAllMocks();
	h.captured = { onEvent: null, onError: null, onDone: null };
});

afterEach(() => {
	collectionsTrainingStore.disconnect();
	vi.useRealTimers();
});

// ── onDone reconciliation ───────────────────────────────────────────────────────

describe('onDone reconciliation', () => {
	it('running + onDone → one getJob and adopts its status/progress', async () => {
		vi.mocked(CollectionsService.getJob).mockResolvedValue({
			job_id: 'job-1',
			collection_id: 'col-1',
			job_kind: 'chronos',
			status: 'completed',
			model_id: 'm-1',
			s3_uri: 's3://b/m-1'
		});

		collectionsTrainingStore.connectToJob('col-1', 'job-1');
		collectionsTrainingStore.handleEvent({ type: 'job_start', total_epochs: 2 });
		expect(collectionsTrainingStore.status).toBe('running');

		h.captured.onDone!();
		await vi.waitFor(() => expect(collectionsTrainingStore.status).toBe('completed'));
		expect(CollectionsService.getJob).toHaveBeenCalledTimes(1);
		expect(collectionsTrainingStore.model_id).toBe('m-1');
	});

	it('already-terminal + onDone → does NOT call getJob', async () => {
		collectionsTrainingStore.connectToJob('col-1', 'job-1');
		collectionsTrainingStore.handleEvent({
			type: 'completed',
			model_id: 'm-1',
			s3_uri: 's3://b/m-1'
		});

		h.captured.onDone!();
		await new Promise((r) => setTimeout(r, 20));
		expect(CollectionsService.getJob).not.toHaveBeenCalled();
	});

	it('onDone reconcile does not clobber a live terminal event that already won', async () => {
		let resolveJob!: (v: unknown) => void;
		vi.mocked(CollectionsService.getJob).mockReturnValue(
			new Promise<unknown>((res) => {
				resolveJob = res;
			}) as ReturnType<typeof CollectionsService.getJob>
		);

		collectionsTrainingStore.connectToJob('col-1', 'job-1');
		collectionsTrainingStore.handleEvent({ type: 'job_start', total_epochs: 2 });
		h.captured.onDone!(); // reconcile in-flight (getJob pending)

		// A live terminal event lands before getJob resolves
		collectionsTrainingStore.handleEvent({ type: 'failed', error: 'boom' });
		// Now getJob resolves 'completed' — must be ignored (idempotent terminal)
		resolveJob({
			job_id: 'job-1',
			collection_id: 'col-1',
			job_kind: 'chronos',
			status: 'completed'
		});
		await new Promise((r) => setTimeout(r, 20));

		expect(collectionsTrainingStore.status).toBe('failed');
		expect(collectionsTrainingStore.error).toBe('boom');
	});
});

// ── SSE non-ok 404 path ─────────────────────────────────────────────────────────

describe('SSE error handling', () => {
	it('404 SSE error → failed terminal, no polling started', async () => {
		collectionsTrainingStore.connectToJob('col-1', 'job-1');
		h.captured.onError!(new CollectionsHttpError('gone', 404));

		expect(collectionsTrainingStore.status).toBe('failed');
		expect(collectionsTrainingStore.error).toContain('no longer exists');
		// No polling: getJob is never invoked even after time passes
		await new Promise((r) => setTimeout(r, 20));
		expect(CollectionsService.getJob).not.toHaveBeenCalled();
	});

	it('non-404 SSE error → falls back to polling', async () => {
		vi.useFakeTimers();
		vi.mocked(CollectionsService.getJob).mockResolvedValue({
			job_id: 'job-1',
			collection_id: 'col-1',
			job_kind: 'chronos',
			status: 'running'
		});

		collectionsTrainingStore.connectToJob('col-1', 'job-1');
		h.captured.onError!(new Error('network blip'));

		await vi.advanceTimersByTimeAsync(POLL_MS);
		expect(CollectionsService.getJob).toHaveBeenCalled();
	});
});

// ── Poll fallback → terminal → interval cleared ─────────────────────────────────

describe('poll fallback lifecycle', () => {
	it('SSE error → poll → terminal → interval cleared (no further getJob)', async () => {
		vi.useFakeTimers();
		vi.mocked(CollectionsService.getJob).mockResolvedValue({
			job_id: 'job-1',
			collection_id: 'col-1',
			job_kind: 'chronos',
			status: 'completed',
			model_id: 'm-1'
		});

		collectionsTrainingStore.connectToJob('col-1', 'job-1');
		h.captured.onError!(new Error('network blip'));

		await vi.advanceTimersByTimeAsync(POLL_MS);
		expect(collectionsTrainingStore.status).toBe('completed');
		const callsAfterTerminal = vi.mocked(CollectionsService.getJob).mock.calls.length;

		// Advance well past several more intervals — no further polls should fire.
		await vi.advanceTimersByTimeAsync(POLL_MS * 3);
		expect(vi.mocked(CollectionsService.getJob).mock.calls.length).toBe(callsAfterTerminal);
	});

	it('404 during poll → failed terminal + polling stopped', async () => {
		vi.useFakeTimers();
		vi.mocked(CollectionsService.getJob).mockRejectedValue(new CollectionsHttpError('gone', 404));

		collectionsTrainingStore.connectToJob('col-1', 'job-1');
		h.captured.onError!(new Error('network blip'));

		await vi.advanceTimersByTimeAsync(POLL_MS);
		expect(collectionsTrainingStore.status).toBe('failed');
		expect(collectionsTrainingStore.error).toContain('no longer exists');

		const calls = vi.mocked(CollectionsService.getJob).mock.calls.length;
		await vi.advanceTimersByTimeAsync(POLL_MS * 3);
		expect(vi.mocked(CollectionsService.getJob).mock.calls.length).toBe(calls);
	});

	it('5 consecutive non-404 poll errors → failed terminal with network message', async () => {
		vi.useFakeTimers();
		vi.mocked(CollectionsService.getJob).mockRejectedValue(new Error('ECONNRESET'));

		collectionsTrainingStore.connectToJob('col-1', 'job-1');
		h.captured.onError!(new Error('network blip'));

		// 4 errors: still trying (not terminal)
		await vi.advanceTimersByTimeAsync(POLL_MS * 4);
		expect(collectionsTrainingStore.status).not.toBe('failed');

		// 5th error: terminal
		await vi.advanceTimersByTimeAsync(POLL_MS);
		expect(collectionsTrainingStore.status).toBe('failed');
		expect(collectionsTrainingStore.error).toContain('network');
	});
});

// ── Currency guards ─────────────────────────────────────────────────────────────

describe('currency guards', () => {
	it('a poll tick for a stale jobId does not mutate the store', async () => {
		vi.useFakeTimers();
		vi.mocked(CollectionsService.getJob).mockResolvedValue({
			job_id: 'job-1',
			collection_id: 'col-1',
			job_kind: 'chronos',
			status: 'completed',
			model_id: 'STALE'
		});

		collectionsTrainingStore.connectToJob('col-1', 'job-1');
		h.captured.onError!(new Error('network blip')); // starts polling for job-1

		// Simulate the active job changing out from under the poll loop
		(collectionsTrainingStore as unknown as { jobId: string }).jobId = 'job-2';

		await vi.advanceTimersByTimeAsync(POLL_MS * 2);
		// The stale poll must not have adopted job-1's completed status/model
		expect(collectionsTrainingStore.model_id).not.toBe('STALE');
	});
});
