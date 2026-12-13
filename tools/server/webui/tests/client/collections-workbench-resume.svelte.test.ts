/** Browser storage helpers and mounted regressions for retained training results. */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import {
	persistJobId,
	getPersistedJobId,
	clearPersistedJobId
} from '$lib/utils/collections-job-storage';
import { collectionsStore } from '$lib/stores/collections.svelte';
import { CollectionsService } from '$lib/services/collections';
import CollectionsWorkbench from '$lib/components/app/collections/CollectionsWorkbench/CollectionsWorkbench.svelte';

// Capture the SSE callbacks so the test can drive a terminal event.
const h = vi.hoisted(() => ({
	captured: { onEvent: null, onDone: null } as {
		onEvent: ((e: unknown) => void) | null;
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
				_onError: unknown,
				onDone: () => void
			) => {
				h.captured.onEvent = onEvent;
				h.captured.onDone = onDone;
				return new AbortController();
			}
		),
		getJob: vi.fn().mockResolvedValue({ status: 'running' }),
		train: vi.fn(),
		listDatasets: vi
			.fn()
			.mockResolvedValue([
				{ id: 'default', n_series: 1, n_points: 1024, stats: { length_min: 1024 } }
			]),
		listCollections: vi.fn().mockResolvedValue([]),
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

const COLLECTION_ID = 'col-abc-123';
const JOB_ID = 'job-xyz-456';
const KEY = `chronos.collection.${COLLECTION_ID}.activeJob`;

describe('collections-job-storage — localStorage helpers', () => {
	beforeEach(() => {
		// Clear the specific key before each test to avoid cross-test pollution
		localStorage.removeItem(KEY);
	});

	// ── persist ────────────────────────────────────────────────────────────────

	describe('persistJobId', () => {
		it('writes the job id under the per-collection key', () => {
			persistJobId(COLLECTION_ID, JOB_ID);
			expect(localStorage.getItem(KEY)).toBe(JOB_ID);
		});

		it('overwrites an existing persisted job id', () => {
			persistJobId(COLLECTION_ID, 'old-job');
			persistJobId(COLLECTION_ID, 'new-job');
			expect(localStorage.getItem(KEY)).toBe('new-job');
		});
	});

	// ── rehydrate ──────────────────────────────────────────────────────────────

	describe('getPersistedJobId', () => {
		it('returns the stored job id after persist', () => {
			persistJobId(COLLECTION_ID, JOB_ID);
			expect(getPersistedJobId(COLLECTION_ID)).toBe(JOB_ID);
		});

		it('returns null when no job has been persisted', () => {
			expect(getPersistedJobId(COLLECTION_ID)).toBeNull();
		});

		it('different collections are independent', () => {
			persistJobId('col-1', 'job-a');
			persistJobId('col-2', 'job-b');
			expect(getPersistedJobId('col-1')).toBe('job-a');
			expect(getPersistedJobId('col-2')).toBe('job-b');
			localStorage.removeItem('chronos.collection.col-1.activeJob');
			localStorage.removeItem('chronos.collection.col-2.activeJob');
		});
	});

	// ── explicit cleanup ───────────────────────────────────────────────────────

	describe('clearPersistedJobId', () => {
		it('removes the persisted key when explicitly requested', () => {
			persistJobId(COLLECTION_ID, JOB_ID);
			clearPersistedJobId(COLLECTION_ID);
			expect(getPersistedJobId(COLLECTION_ID)).toBeNull();
		});

		it('is safe to call when no job has been persisted (no-op)', () => {
			expect(() => clearPersistedJobId(COLLECTION_ID)).not.toThrow();
		});

		it('only removes the key for the specified collection, not others', () => {
			persistJobId('col-a', 'job-1');
			persistJobId('col-b', 'job-2');
			clearPersistedJobId('col-a');
			expect(getPersistedJobId('col-a')).toBeNull();
			expect(getPersistedJobId('col-b')).toBe('job-2');
			localStorage.removeItem('chronos.collection.col-b.activeJob');
		});
	});

	describe('CollectionsWorkbench — terminal results survive reload', () => {
		beforeEach(() => {
			vi.clearAllMocks();
			h.captured = { onEvent: null, onDone: null };
			localStorage.removeItem('chronos.collection.col-1.activeJob');
			collectionsStore.collections = [{ id: 'col-1', name: 'C1' }];
			collectionsStore.activeId = 'col-1';
		});

		it.each(['completed', 'failed', 'cancelled'] as const)(
			'retains and rehydrates the latest %s job',
			async (status) => {
				persistJobId('col-1', 'job-1');
				const first = render(CollectionsWorkbench);
				await first.getByTestId('view-btn-monitor').click();
				await vi.waitFor(() => expect(h.captured.onEvent).toBeTruthy());
				h.captured.onEvent!({ type: status, model_id: 'trained-model', error: 'training failed' });
				const panel = status === 'completed' ? 'completion-panel' : 'terminal-panel';
				await expect.element(first.getByTestId(panel)).toBeVisible();
				expect(getPersistedJobId('col-1')).toBe('job-1');
				await first.unmount();

				// A fresh mount reconnects using storage, then reconciles the terminal
				// server record when its event stream ends without replaying events.
				h.captured = { onEvent: null, onDone: null };
				vi.mocked(CollectionsService.getJob).mockResolvedValueOnce({
					job_id: 'job-1',
					collection_id: 'col-1',
					job_kind: 'chronos',
					status,
					model_id: status === 'completed' ? 'trained-model' : null,
					error: status === 'failed' ? 'training failed' : null
				});
				const reloaded = render(CollectionsWorkbench);
				await reloaded.getByTestId('view-btn-monitor').click();
				await vi.waitFor(() => expect(h.captured.onDone).toBeTruthy());
				h.captured.onDone!();
				await expect.element(reloaded.getByTestId(panel)).toBeVisible();
				expect(CollectionsService.getJob).toHaveBeenCalledWith('col-1', 'job-1');
				expect(getPersistedJobId('col-1')).toBe('job-1');
				if (status === 'completed') {
					await expect
						.element(reloaded.getByTestId('completion-panel'))
						.toHaveTextContent('trained-model');
					await expect
						.element(reloaded.getByTestId('forecast-link'))
						.toHaveAttribute('href', '#/forecast');
				}
			}
		);
	});

	it('persists a delayed launch for its original collection without hijacking the new selection', async () => {
		collectionsStore.collections = [
			{ id: 'launch-a', name: 'A' },
			{ id: 'launch-b', name: 'B' }
		];
		collectionsStore.activeId = 'launch-a';
		clearPersistedJobId('launch-a');
		persistJobId('launch-b', 'existing-b-job');
		let resolveLaunch!: (value: { job_id: string }) => void;
		vi.mocked(CollectionsService.train).mockImplementationOnce(
			() =>
				new Promise((resolve) => {
					resolveLaunch = resolve;
				})
		);
		const screen = render(CollectionsWorkbench);
		await screen.getByTestId('view-btn-train').click();
		await screen.getByTestId('train-launch-btn').click();
		await vi.waitFor(() => expect(resolveLaunch).toBeTypeOf('function'));
		collectionsStore.activeId = 'launch-b';
		await expect.element(screen.getByTestId('collection-dataset-panel')).toBeVisible();
		resolveLaunch({ job_id: 'new-a-job' });
		await vi.waitFor(() => expect(getPersistedJobId('launch-a')).toBe('new-a-job'));
		expect(getPersistedJobId('launch-b')).toBe('existing-b-job');
		await expect.element(screen.getByTestId('collection-dataset-panel')).toBeVisible();
		collectionsStore.activeId = 'launch-a';
		await screen.getByTestId('view-btn-monitor').click();
		await vi.waitFor(() =>
			expect(CollectionsService.streamJobEvents).toHaveBeenCalledWith(
				'launch-a',
				'new-a-job',
				expect.any(Function),
				expect.any(Function),
				expect.any(Function)
			)
		);
		clearPersistedJobId('launch-a');
		clearPersistedJobId('launch-b');
	});

	// ── SSR guard (documented, not simulated) ─────────────────────────────────

	describe('SSR guard', () => {
		it('helpers do not throw when called in a real browser environment', () => {
			// In SSR (typeof localStorage === 'undefined') the helpers return early
			// with null / no-op. We cannot simulate SSR in a browser vitest project,
			// but we document the contract here and verify no throws in the happy path.
			expect(() => persistJobId(COLLECTION_ID, JOB_ID)).not.toThrow();
			expect(() => getPersistedJobId(COLLECTION_ID)).not.toThrow();
			expect(() => clearPersistedJobId(COLLECTION_ID)).not.toThrow();
		});
	});
});
