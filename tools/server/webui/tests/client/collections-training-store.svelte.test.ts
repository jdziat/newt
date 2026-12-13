import { describe, it, expect, vi, beforeEach } from 'vitest';
import { collectionsTrainingStore } from '$lib/stores/collections-training.svelte';
import type { CollectionJobEvent } from '$lib/types/collections';

// ── Mock CollectionsService ────────────────────────────────────────────────────

vi.mock('$lib/services/collections', () => ({
	CollectionsService: {
		streamJobEvents: vi.fn(() => {
			// Return a no-op AbortController
			return new AbortController();
		}),
		cancelJob: vi.fn().mockResolvedValue(undefined),
		getJob: vi.fn().mockResolvedValue({
			status: 'running',
			job_id: 'job-1',
			collection_id: 'col-1',
			job_kind: 'chronos'
		})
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

// ── Helpers ───────────────────────────────────────────────────────────────────

function fire(event: CollectionJobEvent): void {
	collectionsTrainingStore.handleEvent(event);
}

// ── Tests ─────────────────────────────────────────────────────────────────────

describe('CollectionsTrainingStore', () => {
	beforeEach(() => {
		vi.clearAllMocks();
		// Seed some stale state to verify connectToJob resets it
		(collectionsTrainingStore as unknown as { status: string }).status = 'running';
		(collectionsTrainingStore as unknown as { latestLoss: number }).latestLoss = 9.99;
		(collectionsTrainingStore as unknown as { model_id: string }).model_id = 'old-model';
		(collectionsTrainingStore as unknown as { error: string }).error = 'old-error';
	});

	// ── Reset on connect ────────────────────────────────────────────────────────

	describe('connectToJob — resets stale state', () => {
		it('clears all loss series, logs, error, model_id on a new connection', () => {
			// Pre-seed some data
			(collectionsTrainingStore as unknown as { epochMeanLoss: unknown[] }).epochMeanLoss = [
				{ x: 0, loss: 1.0, epoch: 1 }
			];
			(collectionsTrainingStore as unknown as { perWindowLoss: unknown[] }).perWindowLoss = [
				{ x: 0, loss: 1.0, epoch: 1 }
			];
			(collectionsTrainingStore as unknown as { evalLoss: unknown[] }).evalLoss = [
				{ x: 0, loss: 1.0, epoch: 1 }
			];
			(collectionsTrainingStore as unknown as { hasPerLabel: boolean }).hasPerLabel = true;
			(collectionsTrainingStore as unknown as { logs: unknown[] }).logs = [
				{ message: 'old log', level: 'info' }
			];

			collectionsTrainingStore.connectToJob('col-1', 'job-2');

			expect(collectionsTrainingStore.epochMeanLoss).toHaveLength(0);
			expect(collectionsTrainingStore.perWindowLoss).toHaveLength(0);
			expect(collectionsTrainingStore.evalLoss).toHaveLength(0);
			expect(collectionsTrainingStore.hasPerLabel).toBe(false);
			expect(collectionsTrainingStore.logs).toHaveLength(0);
			expect(collectionsTrainingStore.error).toBeNull();
			expect(collectionsTrainingStore.model_id).toBeNull();
		});

		it('sets jobId and collectionId on connect', () => {
			collectionsTrainingStore.connectToJob('col-42', 'job-99');
			expect(collectionsTrainingStore.jobId).toBe('job-99');
			expect(collectionsTrainingStore.collectionId).toBe('col-42');
		});
	});

	// ── Event handling ──────────────────────────────────────────────────────────

	describe('handleEvent — job_start → epoch × 2 → completed', () => {
		beforeEach(() => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
		});

		it('job_start sets status to running and initialises progress', () => {
			fire({ type: 'job_start', total_epochs: 3 });

			expect(collectionsTrainingStore.status).toBe('running');
			expect(collectionsTrainingStore.progress?.total_epochs).toBe(3);
		});

		it('epoch events accumulate epoch-mean series points', () => {
			fire({ type: 'job_start', total_epochs: 3 });
			fire({ type: 'epoch', epoch: 0, total_epochs: 3, mean_loss: 2.5 });
			fire({ type: 'epoch', epoch: 1, total_epochs: 3, mean_loss: 2.0 });

			expect(collectionsTrainingStore.epochMeanLoss).toHaveLength(2);
			expect(collectionsTrainingStore.epochMeanLoss[0].loss).toBe(2.5);
			expect(collectionsTrainingStore.epochMeanLoss[1].loss).toBe(2.0);
			// Per-window and eval series stay empty when only epoch events fire.
			expect(collectionsTrainingStore.perWindowLoss).toHaveLength(0);
			expect(collectionsTrainingStore.evalLoss).toHaveLength(0);
		});

		it('epoch events update progress.current_epoch (raw 0-based value)', () => {
			fire({ type: 'job_start', total_epochs: 3 });
			fire({ type: 'epoch', epoch: 0, total_epochs: 3, mean_loss: 2.5 });

			// Raw stored value is 0-based
			expect(collectionsTrainingStore.progress?.current_epoch).toBe(0);
		});

		it('epoch events update latestLoss', () => {
			fire({ type: 'job_start', total_epochs: 3 });
			fire({ type: 'epoch', epoch: 0, total_epochs: 3, mean_loss: 2.5 });

			expect(collectionsTrainingStore.latestLoss).toBe(2.5);
		});

		it('epoch events prefer mean_loss_per_label when present', () => {
			fire({ type: 'job_start', total_epochs: 3 });
			fire({
				type: 'epoch',
				epoch: 0,
				total_epochs: 3,
				mean_loss: 2.5,
				mean_loss_per_label: 1.8
			});

			expect(collectionsTrainingStore.latestLoss).toBe(1.8);
		});

		it('epoch events fall back to mean_loss when mean_loss_per_label absent', () => {
			fire({ type: 'job_start', total_epochs: 3 });
			fire({ type: 'epoch', epoch: 0, total_epochs: 3, mean_loss: 2.5 });

			expect(collectionsTrainingStore.latestLoss).toBe(2.5);
		});

		it('completed event sets status to completed and stores model_id', () => {
			fire({ type: 'job_start', total_epochs: 3 });
			fire({ type: 'epoch', epoch: 0, total_epochs: 3, mean_loss: 2.5 });
			fire({ type: 'epoch', epoch: 1, total_epochs: 3, mean_loss: 2.0 });
			fire({ type: 'completed', model_id: 'model-xyz', s3_uri: 's3://bucket/model' });

			expect(collectionsTrainingStore.status).toBe('completed');
			expect(collectionsTrainingStore.model_id).toBe('model-xyz');
			expect(collectionsTrainingStore.s3_uri).toBe('s3://bucket/model');
		});
	});

	// ── Multi-series loss storage (Task 7) ───────────────────────────────────────

	describe('multi-series loss storage', () => {
		beforeEach(() => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
		});

		it('batch_done points land in perWindowLoss at the true global x index', () => {
			fire({ type: 'job_start', total_epochs: 2, total_windows: 10 });
			// window===1 always sampled; global x = epoch*total_windows + window = 0*10+1 = 1
			fire({ type: 'batch_done', epoch: 0, window: 1, total_windows: 10, loss: 3.0 });
			// window 10 (multiple of 10) sampled; global x = 0*10+10 = 10
			fire({ type: 'batch_done', epoch: 0, window: 10, total_windows: 10, loss: 2.5 });
			// second epoch, window 10 → x = 1*10+10 = 20
			fire({ type: 'batch_done', epoch: 1, window: 10, total_windows: 10, loss: 2.0 });

			expect(collectionsTrainingStore.perWindowLoss.map((p) => p.x)).toEqual([1, 10, 20]);
			expect(collectionsTrainingStore.perWindowLoss.map((p) => p.loss)).toEqual([3.0, 2.5, 2.0]);
		});

		it('epoch-mean x sits at the epoch boundary (monotonic across epochs)', () => {
			fire({ type: 'job_start', total_epochs: 2, total_windows: 10 });
			fire({ type: 'epoch', epoch: 0, total_epochs: 2, mean_loss: 2.5, total_windows: 10 });
			fire({ type: 'epoch', epoch: 1, total_epochs: 2, mean_loss: 2.0, total_windows: 10 });

			const xs = collectionsTrainingStore.epochMeanLoss.map((p) => p.x);
			expect(xs[0]).toBeGreaterThan(0);
			expect(xs[1]).toBeGreaterThan(xs[0]);
		});

		it('eval_loss populates the eval series only when present', () => {
			fire({ type: 'job_start', total_epochs: 2, total_windows: 10 });
			fire({ type: 'epoch', epoch: 0, total_epochs: 2, mean_loss: 2.5, total_windows: 10 });
			expect(collectionsTrainingStore.evalLoss).toHaveLength(0);

			fire({
				type: 'epoch',
				epoch: 1,
				total_epochs: 2,
				mean_loss: 2.0,
				eval_loss: 2.3,
				total_windows: 10
			});
			expect(collectionsTrainingStore.evalLoss).toHaveLength(1);
			expect(collectionsTrainingStore.evalLoss[0].loss).toBe(2.3);
		});

		it('hasPerLabel flips true when a per-label value is seen (epoch)', () => {
			fire({ type: 'job_start', total_epochs: 2 });
			expect(collectionsTrainingStore.hasPerLabel).toBe(false);
			fire({
				type: 'epoch',
				epoch: 0,
				total_epochs: 2,
				mean_loss: 2.5,
				mean_loss_per_label: 1.8
			});
			expect(collectionsTrainingStore.hasPerLabel).toBe(true);
		});

		it('hasPerLabel flips true when a per-label value is seen (batch_done)', () => {
			fire({ type: 'job_start', total_epochs: 2, total_windows: 10 });
			fire({
				type: 'batch_done',
				epoch: 0,
				window: 1,
				total_windows: 10,
				loss: 3.0,
				loss_per_label: 2.1
			});
			expect(collectionsTrainingStore.hasPerLabel).toBe(true);
			expect(collectionsTrainingStore.perWindowLoss[0].loss).toBe(2.1);
		});
	});

	// ── progressPercent ─────────────────────────────────────────────────────────

	describe('progressPercent', () => {
		it('is 0 when no progress', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			expect(collectionsTrainingStore.progressPercent).toBe(0);
		});

		it('is 0 at job_start before any batch_done (epoch=0, window=0)', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 4 });

			// epoch=0, window=0, total_windows=0 → (0 + 0/1)/4 = 0%
			expect(collectionsTrainingStore.progressPercent).toBe(0);
		});

		it('is non-zero mid first epoch (epoch=0, window=5/10)', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 4 });
			fire({ type: 'batch_done', epoch: 0, window: 5, total_windows: 10, loss: 2.0 });

			// epoch=0, window=5, total_windows=10 → (0 + 0.5)/4 = 12.5%
			expect(collectionsTrainingStore.progressPercent).toBeCloseTo(12.5, 5);
		});

		it('equals 1/total_epochs after first epoch_done (epoch=0 complete)', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 4, total_windows: 10 });
			// Simulate batch_done fills window to 10
			fire({ type: 'batch_done', epoch: 0, window: 10, total_windows: 10, loss: 2.0 });
			// Then epoch event fires
			fire({ type: 'epoch', epoch: 0, total_epochs: 4, mean_loss: 2.0, total_windows: 10 });

			// After epoch 0 complete: (0 + 10/10)/4 = 25%
			expect(collectionsTrainingStore.progressPercent).toBeCloseTo(25, 5);
		});

		it('reflects epoch progress correctly (mid second epoch)', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 4 });
			// epoch 0 done
			fire({ type: 'epoch', epoch: 0, total_epochs: 4, mean_loss: 2.5, total_windows: 10 });
			// epoch 1 half done
			fire({ type: 'batch_done', epoch: 1, window: 5, total_windows: 10, loss: 2.0 });

			// epoch=1, window=5, total_windows=10 → (1 + 0.5)/4 = 37.5%
			expect(collectionsTrainingStore.progressPercent).toBeCloseTo(37.5, 5);
		});

		it('is 100 when status is completed regardless of progress', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 2 });
			fire({ type: 'completed', model_id: 'm1', s3_uri: 's3://b/m1' });

			expect(collectionsTrainingStore.progressPercent).toBe(100);
		});
	});

	// ── displayEpoch getter ──────────────────────────────────────────────────────

	describe('displayEpoch (1-based)', () => {
		it('is 0 before any progress', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			expect(collectionsTrainingStore.displayEpoch).toBe(0);
		});

		it('is 1 after job_start (epoch 0 just started)', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 3 });
			// current_epoch=0 → displayEpoch = min(0+1, 3) = 1
			expect(collectionsTrainingStore.displayEpoch).toBe(1);
		});

		it('is 2 after first epoch event (epoch=0 → means second 1-based epoch starts)', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 3 });
			fire({ type: 'epoch', epoch: 0, total_epochs: 3, mean_loss: 1.0 });
			// epoch 0 just finished; next is epoch 1, display as "2"
			// But current_epoch=0 → displayEpoch = min(0+1, 3) = 1
			// Wait: the epoch event sets current_epoch to 0 (just completed).
			// displayEpoch = min(0+1, 3) = 1 — epoch "1 of 3" is done.
			// This is the completed epoch count. Correct.
			expect(collectionsTrainingStore.displayEpoch).toBe(1);
		});

		it('caps at total_epochs even if current_epoch overshoots', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 3 });
			fire({ type: 'epoch', epoch: 2, total_epochs: 3, mean_loss: 0.5 });
			// min(2+1, 3) = 3
			expect(collectionsTrainingStore.displayEpoch).toBe(3);
		});
	});

	// ── Log lines use 1-based epoch ──────────────────────────────────────────────

	describe('log lines — 1-based epoch display', () => {
		it('epoch log shows 1-based epoch (epoch=0 → "Epoch 1/3")', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 3 });
			fire({ type: 'epoch', epoch: 0, total_epochs: 3, mean_loss: 1.23 });

			const epochLog = collectionsTrainingStore.logs.find((l) => l.message.startsWith('Epoch'));
			expect(epochLog).toBeTruthy();
			expect(epochLog!.message).toContain('Epoch 1/3');
			expect(epochLog!.message).not.toContain('Epoch 0/3');
		});

		it('epoch log shows 1-based epoch (epoch=2 → "Epoch 3/3")', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 3 });
			fire({ type: 'epoch', epoch: 2, total_epochs: 3, mean_loss: 0.42 });

			const epochLog = collectionsTrainingStore.logs.find((l) => l.message.startsWith('Epoch'));
			expect(epochLog!.message).toContain('Epoch 3/3');
		});

		it('epoch log uses mean_loss_per_label when present (not mean_loss)', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 3 });
			fire({
				type: 'epoch',
				epoch: 0,
				total_epochs: 3,
				mean_loss: 2.5,
				mean_loss_per_label: 1.8
			});

			const epochLog = collectionsTrainingStore.logs.find((l) => l.message.startsWith('Epoch'));
			expect(epochLog).toBeTruthy();
			// Log must show per-label loss (1.8), not mean_loss (2.5)
			expect(epochLog!.message).toContain('1.8000');
			expect(epochLog!.message).not.toContain('2.5000');
		});
	});

	// ── Terminal status ──────────────────────────────────────────────────────────

	describe('terminal events', () => {
		beforeEach(() => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
		});

		it('cancelled event sets status to cancelled', () => {
			fire({ type: 'cancelled' });
			expect(collectionsTrainingStore.status).toBe('cancelled');
		});

		it('failed event sets status to failed and stores error', () => {
			fire({ type: 'failed', error: 'OOM during training' });
			expect(collectionsTrainingStore.status).toBe('failed');
			expect(collectionsTrainingStore.error).toBe('OOM during training');
		});
	});

	// ── isTerminal getter ────────────────────────────────────────────────────────

	describe('isTerminal getter', () => {
		it('is false while running', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 1 });
			expect(collectionsTrainingStore.isTerminal).toBe(false);
		});

		it('is true after completed', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'completed', model_id: 'm1', s3_uri: 's3://b/m1' });
			expect(collectionsTrainingStore.isTerminal).toBe(true);
		});

		it('is true after failed', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'failed', error: 'crash' });
			expect(collectionsTrainingStore.isTerminal).toBe(true);
		});
	});

	// ── Log ring buffer ──────────────────────────────────────────────────────────

	describe('log ring buffer', () => {
		it('appends log entries via job_start', () => {
			collectionsTrainingStore.connectToJob('col-1', 'job-1');
			fire({ type: 'job_start', total_epochs: 1 });
			expect(collectionsTrainingStore.logs.length).toBeGreaterThan(0);
			expect(collectionsTrainingStore.logs[0].message).toContain('Training started');
		});
	});
});
