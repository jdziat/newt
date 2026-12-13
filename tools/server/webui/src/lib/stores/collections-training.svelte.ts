import { CollectionsService, CollectionsHttpError } from '$lib/services/collections';
import type {
	CollectionJob,
	CollectionJobEvent,
	CollectionJobStatus
} from '$lib/types/collections';

// ── Types ─────────────────────────────────────────────────────────────────────

/**
 * A single point in one of the three loss series.
 *
 * `x` is a TRUE global position (not a synthetic counter):
 *   - per-window series: `epoch * total_windows + window`
 *   - epoch-mean / eval series: the epoch boundary `(epoch + 1) * total_windows`
 * so all three series share one honest x-axis.
 */
export interface CollectionSeriesPoint {
	x: number;
	loss: number;
	epoch: number;
	timestamp?: number;
}

export interface CollectionLogEntry {
	/** Monotonic id, unique within a connection — used as the {#each} key so two
	 *  log lines emitted in the same millisecond can't collide (timestamp is not
	 *  unique enough and would trigger a Svelte duplicate-key crash). */
	id: number;
	message: string;
	level: 'info' | 'warn' | 'error';
	timestamp?: number;
}

// ── Constants ─────────────────────────────────────────────────────────────────

const MAX_DATA_POINTS = 10000;
const MAX_LOG_ENTRIES = 500;
const POLL_INTERVAL_MS = 2000;
/** Consecutive non-404 poll errors tolerated before declaring a network failure. */
const MAX_POLL_ERRORS = 5;

const JOB_GONE_MESSAGE = 'job no longer exists (server restarted or job evicted)';
const NETWORK_ERROR_MESSAGE = 'lost connection to the training job (network error)';

// ── Store class ───────────────────────────────────────────────────────────────

class CollectionsTrainingStore {
	// Active job identifiers
	collectionId = $state<string | null>(null);
	jobId = $state<string | null>(null);

	// Job state
	status = $state<CollectionJobStatus | null>(null);

	/** Per-window loss (from batch_done) — the thin dense line. */
	perWindowLoss = $state<CollectionSeriesPoint[]>([]);
	/** Epoch-mean loss (from epoch events) — markers at epoch boundaries. */
	epochMeanLoss = $state<CollectionSeriesPoint[]>([]);
	/** Held-out eval loss (from epoch events, when present) — second colour. */
	evalLoss = $state<CollectionSeriesPoint[]>([]);
	/** True once any per-label loss value is seen — drives the y-axis label. */
	hasPerLabel = $state(false);

	logs = $state<CollectionLogEntry[]>([]);
	error = $state<string | null>(null);
	model_id = $state<string | null>(null);
	s3_uri = $state<string | null>(null);

	// Progress tracking
	progress = $state<{
		current_epoch: number;
		total_epochs: number;
		current_window: number;
		total_windows: number;
	} | null>(null);

	// Latest loss (for display)
	latestLoss = $state<number | null>(null);

	private sseController: AbortController | null = null;
	private pollInterval: ReturnType<typeof setInterval> | null = null;
	private _pollErrors = 0;
	private _logSeq = 0;

	// ── Derived ────────────────────────────────────────────────────────────────

	/**
	 * Progress as a percentage [0, 100].
	 *
	 * Formula: clamp01((current_epoch + window/total_windows) / total_epochs) * 100
	 *   where current_epoch is 0-based (matches the server's 0-based epoch counter).
	 * Completed jobs always return 100 regardless of stored progress values.
	 */
	get progressPercent(): number {
		if (this.status === 'completed') return 100;
		if (!this.progress) return 0;
		const { current_epoch, total_epochs, current_window, total_windows } = this.progress;
		if (!total_epochs) return 0;
		const tw = total_windows || 1;
		const fraction = (current_epoch + current_window / tw) / total_epochs;
		return Math.max(0, Math.min(100, fraction * 100));
	}

	/**
	 * 1-based epoch for display: min(current_epoch + 1, total_epochs).
	 * Use this in UI instead of raw current_epoch (which is 0-based internally).
	 */
	get displayEpoch(): number {
		if (!this.progress) return 0;
		return Math.min(this.progress.current_epoch + 1, this.progress.total_epochs);
	}

	get isTerminal(): boolean {
		return this.status === 'completed' || this.status === 'cancelled' || this.status === 'failed';
	}

	// ── Public API ─────────────────────────────────────────────────────────────

	/**
	 * Connect to a job's SSE stream.
	 * ALWAYS resets all state first so stale data from a prior job is cleared.
	 */
	connectToJob(collectionId: string, jobId: string): void {
		// Disconnect any existing stream first
		this.disconnect();

		// Reset ALL state. Start at 'queued' (the honest just-launched state) rather
		// than 'running', so a queued/pending job doesn't briefly flash "Running"
		// before the first SSE event arrives; job_start/epoch flips it to 'running'.
		this.collectionId = collectionId;
		this.jobId = jobId;
		this.status = 'queued';
		this.perWindowLoss = [];
		this.epochMeanLoss = [];
		this.evalLoss = [];
		this.hasPerLabel = false;
		this.logs = [];
		this.error = null;
		this.model_id = null;
		this.s3_uri = null;
		this.progress = null;
		this.latestLoss = null;
		this._logSeq = 0;
		this._pollErrors = 0;

		this.sseController = CollectionsService.streamJobEvents(
			collectionId,
			jobId,
			(event) => this.handleEvent(event),
			(err) => this._onSSEError(err, collectionId, jobId),
			() => this._onDone(collectionId, jobId)
		);
	}

	/** Handle a single SSE event from the stream. */
	handleEvent(event: CollectionJobEvent): void {
		switch (event.type) {
			case 'job_start': {
				this.status = 'running';
				this.progress = {
					current_epoch: 0,
					total_epochs: event.total_epochs,
					current_window: 0,
					total_windows: event.total_windows ?? 0
				};
				this._appendLog(`Training started — ${event.total_epochs} epoch(s)`);
				break;
			}

			case 'epoch': {
				this.status = 'running';
				// Prefer per-label loss when present; fall back to mean_loss for old servers.
				const perLabel = 'mean_loss_per_label' in event && event.mean_loss_per_label !== undefined;
				if (perLabel) this.hasPerLabel = true;
				const loss = perLabel ? (event.mean_loss_per_label as number) : event.mean_loss;
				const tw = event.total_windows ?? this.progress?.total_windows ?? 0;
				if (this.progress) {
					this.progress = {
						...this.progress,
						current_epoch: event.epoch,
						total_epochs: event.total_epochs,
						// Mark this epoch as complete so progress bar reaches (epoch+1)/total
						current_window: tw,
						total_windows: tw
					};
				} else {
					this.progress = {
						current_epoch: event.epoch,
						total_epochs: event.total_epochs,
						current_window: tw,
						total_windows: tw
					};
				}
				this.latestLoss = loss;
				// Epoch boundary x (shared axis with per-window points).
				const x = (event.epoch + 1) * (tw || 1);
				this.epochMeanLoss = this._appendCapped(this.epochMeanLoss, {
					x,
					loss,
					epoch: event.epoch,
					timestamp: Date.now()
				});
				// Eval loss is a distinct series, plotted at the same epoch boundary.
				if ('eval_loss' in event && event.eval_loss !== undefined) {
					this.evalLoss = this._appendCapped(this.evalLoss, {
						x,
						loss: event.eval_loss,
						epoch: event.epoch,
						timestamp: Date.now()
					});
				}
				// Log uses 1-based epoch for human readability, and the already-computed
				// `loss` (which prefers mean_loss_per_label over mean_loss) so the log
				// matches the chart value.
				const displayEp = event.epoch + 1;
				this._appendLog(`Epoch ${displayEp}/${event.total_epochs} — loss: ${loss.toFixed(4)}`);
				break;
			}

			case 'batch_done': {
				this.status = 'running';
				// Prefer per-label loss when present; fall back to loss for old servers.
				const perLabel = 'loss_per_label' in event && event.loss_per_label !== undefined;
				if (perLabel) this.hasPerLabel = true;
				const loss = perLabel ? (event.loss_per_label as number) : event.loss;
				if (this.progress) {
					this.progress = {
						...this.progress,
						current_epoch: event.epoch,
						current_window: event.window,
						total_windows: event.total_windows
					};
				} else {
					this.progress = {
						current_epoch: event.epoch,
						total_epochs: 0,
						current_window: event.window,
						total_windows: event.total_windows
					};
				}
				this.latestLoss = loss;
				// Only sample ~every 10th window (plus the first) to avoid chart thrash.
				if (event.window % 10 === 0 || event.window === 1) {
					const x = event.epoch * event.total_windows + event.window;
					this.perWindowLoss = this._appendCapped(this.perWindowLoss, {
						x,
						loss,
						epoch: event.epoch,
						timestamp: Date.now()
					});
				}
				break;
			}

			case 'completed': {
				this.status = 'completed';
				this.model_id = event.model_id;
				this.s3_uri = event.s3_uri;
				this._appendLog(`Training completed — model_id: ${event.model_id}`);
				this.disconnect();
				break;
			}

			case 'cancelled': {
				this.status = 'cancelled';
				this._appendLog('Training cancelled');
				this.disconnect();
				break;
			}

			case 'failed': {
				this.status = 'failed';
				this.error = event.error;
				this._appendLog(`Training failed: ${event.error}`, 'error');
				this.disconnect();
				break;
			}
		}
	}

	/** Abort the SSE stream and stop any polling fallback. */
	disconnect(): void {
		this.sseController?.abort();
		this.sseController = null;
		this._stopPolling();
	}

	/** POST a cancel request, then let the `cancelled` event flip status. */
	async cancel(): Promise<void> {
		if (!this.collectionId || !this.jobId) return;
		try {
			await CollectionsService.cancelJob(this.collectionId, this.jobId);
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Failed to cancel job';
		}
	}

	// ── Private helpers ────────────────────────────────────────────────────────

	private _appendCapped(
		arr: CollectionSeriesPoint[],
		point: CollectionSeriesPoint
	): CollectionSeriesPoint[] {
		if (arr.length >= MAX_DATA_POINTS) {
			// Downsample: keep every other point from the first half
			const half = Math.floor(arr.length / 2);
			const downsampled = arr.slice(0, half).filter((_, i) => i % 2 === 0);
			return [...downsampled, ...arr.slice(half), point];
		}
		return [...arr, point];
	}

	private _appendLog(message: string, level: CollectionLogEntry['level'] = 'info'): void {
		const entry: CollectionLogEntry = { id: this._logSeq++, message, level, timestamp: Date.now() };
		this.logs = [...this.logs.slice(-(MAX_LOG_ENTRIES - 1)), entry];
	}

	/**
	 * Called when the SSE stream ends benignly ([DONE] or clean EOF). If a terminal
	 * event already arrived, there is nothing to do. Otherwise the stream ended
	 * without a terminal event reaching us (dropped by an old build / proxy) — do a
	 * single reconciling getJob and adopt its status. Guarded on job currency.
	 */
	private _onDone(collectionId: string, jobId: string): void {
		if (this.jobId !== jobId) return;
		if (this.isTerminal) return;
		void this._reconcile(collectionId, jobId);
	}

	/** One-shot reconcile via getJob. Idempotent w.r.t. a live terminal event. */
	private async _reconcile(collectionId: string, jobId: string): Promise<void> {
		try {
			const job = await CollectionsService.getJob(collectionId, jobId);
			// The getJob may have raced a live terminal event or a job switch — re-check
			// currency and terminality AFTER the await so we never clobber the winner.
			if (this.jobId !== jobId) return;
			if (this.isTerminal) return;
			this._adoptJob(job);
			if (this.isTerminal) this.disconnect();
		} catch (err) {
			if (this.jobId !== jobId) return;
			if (err instanceof CollectionsHttpError && err.status === 404) {
				this._failTerminal(JOB_GONE_MESSAGE);
			}
			// Non-404 reconcile errors are benign: the store keeps its last-known state.
		}
	}

	/** Copy server-authoritative fields from a getJob response into the store. */
	private _adoptJob(job: CollectionJob): void {
		this.status = job.status;
		if (job.progress) this.progress = job.progress;
		if (job.metrics?.train_loss !== undefined) this.latestLoss = job.metrics.train_loss;
		if (job.model_id) this.model_id = job.model_id;
		if (job.s3_uri) this.s3_uri = job.s3_uri;
		if (job.error) this.error = job.error;
	}

	/** Drive the store to a failed-terminal state and tear down all connections. */
	private _failTerminal(message: string): void {
		this.status = 'failed';
		this.error = message;
		this._appendLog(`Training failed: ${message}`, 'error');
		this.disconnect();
	}

	/** SSE transport error: 404 → terminal, otherwise fall back to polling. */
	private _onSSEError(err: Error, collectionId: string, jobId: string): void {
		// Currency guard: a newer connectToJob may have superseded this stream.
		if (this.jobId !== jobId) return;

		// Tear down the dead SSE stream before polling so the two sources can never
		// write to the store concurrently (defensive: streamJobEvents doesn't retry).
		this.sseController?.abort();
		this.sseController = null;

		if (err instanceof CollectionsHttpError && err.status === 404) {
			this._failTerminal(JOB_GONE_MESSAGE);
			return;
		}

		this._appendLog(`SSE error: ${err.message} — falling back to polling`, 'warn');
		this._startPolling(collectionId, jobId);
	}

	/** Poll fallback: called when SSE fails. Polls getJob every 2s. */
	private _startPolling(collectionId: string, jobId: string): void {
		this._stopPolling();
		this._pollErrors = 0;
		this.pollInterval = setInterval(async () => {
			// Currency guard (before the await): bail if the active job changed.
			if (this.jobId !== jobId) {
				this._stopPolling();
				return;
			}
			try {
				const job = await CollectionsService.getJob(collectionId, jobId);
				// Currency guard (after the await): the job may have switched mid-request.
				if (this.jobId !== jobId) {
					this._stopPolling();
					return;
				}
				this._pollErrors = 0;
				this._adoptJob(job);
				if (this.isTerminal) this._stopPolling();
			} catch (err) {
				if (this.jobId !== jobId) {
					this._stopPolling();
					return;
				}
				if (err instanceof CollectionsHttpError && err.status === 404) {
					this._failTerminal(JOB_GONE_MESSAGE);
					return;
				}
				this._pollErrors += 1;
				if (this._pollErrors >= MAX_POLL_ERRORS) {
					this._failTerminal(NETWORK_ERROR_MESSAGE);
				}
			}
		}, POLL_INTERVAL_MS);
	}

	private _stopPolling(): void {
		if (this.pollInterval) {
			clearInterval(this.pollInterval);
			this.pollInterval = null;
		}
	}
}

// ── Singleton + accessor exports ──────────────────────────────────────────────

export const collectionsTrainingStore = new CollectionsTrainingStore();

export const getCollectionsTrainingStore = () => collectionsTrainingStore;
