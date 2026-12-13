import { browser } from '$app/environment';
import { TrainingService } from '$lib/services/training';
import type {
	TrainingJob,
	TrainingJobParams,
	TrainingEvent,
	TrainingDataPoint,
	TrainingMetrics,
	TrainingLogEntry
} from '$lib/types/training';

const MAX_DATA_POINTS = 10000;

class TrainingStore {
	jobs = $state<TrainingJob[]>([]);
	activeJobId = $state<string | null>(null);
	dataPoints = $state<TrainingDataPoint[]>([]);
	loading = $state(false);
	error = $state<string | null>(null);
	/** Set when this server has no training backend; renders as empty, not failed. */
	trainingUnavailable = $state(false);
	statusMessage = $state<string | null>(null);
	logMessages = $state<TrainingLogEntry[]>([]);
	gpuStats = $state<{ used: number; total: number; utilization: number } | null>(null);
	comparisonJobIds = $state<string[]>([]);

	private sseController: AbortController | null = null;
	private pollInterval: ReturnType<typeof setInterval> | null = null;
	private stepCounter = 0;

	get activeJob(): TrainingJob | null {
		if (!this.activeJobId) return null;
		return this.jobs.find((j) => j.id === this.activeJobId) ?? null;
	}

	get activeMetrics(): TrainingMetrics | null {
		return this.activeJob?.metrics ?? null;
	}

	get progressPercent(): number {
		const m = this.activeMetrics;
		if (!m || !m.total_batches) return 0;
		const totalSteps = m.total_epochs * m.total_batches;
		const currentStep = m.current_epoch * m.total_batches + m.current_batch;
		return Math.min(100, (currentStep / totalSteps) * 100);
	}

	get queuedJobs(): TrainingJob[] {
		return this.jobs
			.filter((j) => j.status === 'queued')
			.sort((a, b) => (a.queue_position ?? 0) - (b.queue_position ?? 0));
	}

	get hasActiveJob(): boolean {
		return this.jobs.some((j) => j.status === 'running');
	}

	async fetchJobs() {
		this.loading = true;
		this.error = null;
		try {
			const result = await TrainingService.listJobs();
			this.jobs = result.data;
			// P2-10. True when the server does not answer training questions at
			// all -- an empty page, not a red box. See TrainingService.listJobs.
			this.trainingUnavailable = result.unavailable === true;
			// Auto-connect to running job
			const running = this.jobs.find((j) => j.status === 'running');
			if (running && this.activeJobId !== running.id) {
				this.connectToJob(running.id);
			}
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Failed to fetch jobs';
		} finally {
			this.loading = false;
		}
	}

	async createJob(params: TrainingJobParams) {
		this.loading = true;
		this.error = null;
		try {
			const job = await TrainingService.createJob(params);
			this.jobs = [job, ...this.jobs];
			// Only connect SSE if the job is running (not queued)
			if (job.status !== 'queued') {
				this.connectToJob(job.id);
			}
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Failed to create job';
		} finally {
			this.loading = false;
		}
	}

	async cancelJob(jobId: string) {
		try {
			await TrainingService.cancelJob(jobId);
			this.jobs = this.jobs.map((j) =>
				j.id === jobId ? { ...j, status: 'cancelled' as const } : j
			);
			if (this.activeJobId === jobId) {
				this.disconnect();
			}
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Failed to cancel job';
		}
	}

	async removeQueuedJob(jobId: string) {
		try {
			await TrainingService.deleteJob(jobId);
			this.jobs = this.jobs.filter((j) => j.id !== jobId);
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Failed to remove job';
		}
	}

	async reorderQueue(jobIds: string[]) {
		try {
			await TrainingService.reorderQueue(jobIds);
			// Update local queue positions
			jobIds.forEach((id, i) => {
				this.jobs = this.jobs.map((j) => (j.id === id ? { ...j, queue_position: i } : j));
			});
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Failed to reorder queue';
		}
	}

	repeatLastJob(): Partial<TrainingJobParams> | null {
		const completed = this.jobs
			.filter((j) => j.status === 'completed' || j.status === 'failed')
			.sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0));
		return completed.length > 0 ? { ...completed[0].params } : null;
	}

	toggleComparison(jobId: string) {
		if (this.comparisonJobIds.includes(jobId)) {
			this.comparisonJobIds = this.comparisonJobIds.filter((id) => id !== jobId);
		} else if (this.comparisonJobIds.length < 6) {
			this.comparisonJobIds = [...this.comparisonJobIds, jobId];
		}
	}

	clearComparison() {
		this.comparisonJobIds = [];
	}

	connectToJob(jobId: string) {
		this.disconnect();
		this.activeJobId = jobId;
		this.dataPoints = [];
		this.stepCounter = 0;
		this.statusMessage = null;
		this.logMessages = [];
		this.gpuStats = null;

		this.sseController = TrainingService.streamEvents(
			jobId,
			(event) => this.handleEvent(event),
			() => this.startPolling(jobId)
		);
	}

	private handleEvent(event: TrainingEvent) {
		if (event.type === 'batch_done' && event.metrics) {
			// Merge top-level epoch/batch fields into metrics for progress tracking
			const enriched: TrainingMetrics = {
				...event.metrics,
				current_epoch: event.epoch ?? event.metrics.current_epoch,
				total_epochs: event.total_epochs ?? event.metrics.total_epochs,
				current_batch: event.batch ?? event.metrics.current_batch,
				total_batches: event.total_batches ?? event.metrics.total_batches
			};
			this.updateJobMetrics(event.job_id, enriched);
			this.addDataPoint(enriched, event.timestamp);
		} else if (event.type === 'eval_done' && event.metrics) {
			this.updateJobMetrics(event.job_id, event.metrics);
			// Update the last data point with eval loss
			if (this.dataPoints.length > 0 && event.metrics.eval_loss !== undefined) {
				const last = this.dataPoints[this.dataPoints.length - 1];
				this.dataPoints = [
					...this.dataPoints.slice(0, -1),
					{ ...last, eval_loss: event.metrics.eval_loss }
				];
			}
		} else if (event.type === 'lr_finder') {
			this.statusMessage = event.error ?? 'Finding optimal learning rate...';
		} else if (event.type === 'early_stopping') {
			this.statusMessage = event.error ?? 'Early stopping triggered';
		} else if (event.type === 'log') {
			const ev = event as TrainingEvent & { message?: string; level?: string };
			const entry: TrainingLogEntry = {
				message: ev.message ?? '',
				level: (ev.level as TrainingLogEntry['level']) ?? 'info',
				timestamp: event.timestamp
			};
			this.logMessages = [...this.logMessages.slice(-499), entry];
		} else if (event.type === 'gpu_stats') {
			const ev = event as TrainingEvent & {
				gpu_memory_used?: number;
				gpu_memory_total?: number;
				gpu_utilization?: number;
			};
			this.gpuStats = {
				used: ev.gpu_memory_used ?? 0,
				total: ev.gpu_memory_total ?? 0,
				utilization: ev.gpu_utilization ?? 0
			};
		} else if (event.type === 'job_done' || event.type === 'job_failed') {
			this.jobs = this.jobs.map((j) =>
				j.id === event.job_id
					? {
							...j,
							status: event.type === 'job_done' ? ('completed' as const) : ('failed' as const),
							error: event.error,
							completed_at: event.timestamp
						}
					: j
			);
			this.disconnect();
			// Auto-connect to next queued job when it starts
			this.fetchJobs();
		}
	}

	private updateJobMetrics(jobId: string, metrics: TrainingMetrics) {
		this.jobs = this.jobs.map((j) =>
			j.id === jobId ? { ...j, metrics: { ...metrics }, status: 'running' as const } : j
		);
	}

	private addDataPoint(metrics: TrainingMetrics, timestamp: number) {
		const point: TrainingDataPoint = {
			step: this.stepCounter++,
			loss: metrics.loss,
			eval_loss: metrics.eval_loss,
			epoch: metrics.current_epoch,
			timestamp
		};

		if (this.dataPoints.length >= MAX_DATA_POINTS) {
			// Downsample: keep every other point from the first half
			const half = Math.floor(this.dataPoints.length / 2);
			const downsampled = this.dataPoints.slice(0, half).filter((_, i) => i % 2 === 0);
			this.dataPoints = [...downsampled, ...this.dataPoints.slice(half), point];
		} else {
			this.dataPoints = [...this.dataPoints, point];
		}
	}

	private startPolling(jobId: string) {
		this.stopPolling();
		this.pollInterval = setInterval(async () => {
			try {
				const job = await TrainingService.getJob(jobId);
				this.jobs = this.jobs.map((j) => (j.id === jobId ? job : j));
				if (job.status !== 'running') {
					this.stopPolling();
				}
			} catch {
				// Ignore polling errors
			}
		}, 2000);
	}

	private stopPolling() {
		if (this.pollInterval) {
			clearInterval(this.pollInterval);
			this.pollInterval = null;
		}
	}

	disconnect() {
		this.sseController?.abort();
		this.sseController = null;
		this.stopPolling();
	}
}

export const trainingStore = new TrainingStore();
