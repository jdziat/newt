import type {
	TrainingJob,
	TrainingJobParams,
	TrainingEvent,
	TrainingSweep
} from '$lib/types/training';
import { trainingRequest, trainingJob, trainingEvent } from './training-contract';
import { modelsStore } from '$lib/stores/models.svelte';

const BASE_URL = '/v1/fine-tuning';

function getModelParam(): string {
	return modelsStore.singleModelName ?? modelsStore.selectedModel?.model ?? '';
}

function appendModel(url: string): string {
	const model = getModelParam();
	if (model) {
		const sep = url.includes('?') ? '&' : '?';
		return `${url}${sep}model=${encodeURIComponent(model)}`;
	}
	return url;
}

export class TrainingService {
	static async createJob(params: TrainingJobParams): Promise<TrainingJob> {
		// POST body is an object — add model field for router mode proxy
		const body = trainingRequest(params, params.model || getModelParam());
		const res = await fetch(appendModel(`${BASE_URL}/jobs`), {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(body)
		});
		if (!res.ok) {
			let detail = res.statusText;
			try {
				const error = await res.json();
				detail = error?.error?.message ?? error?.message ?? detail;
			} catch {
				/* Preserve HTTP status for non-JSON failures. */
			}
			throw new Error(`Failed to create job: ${detail}`);
		}
		return trainingJob(await res.json(), getModelParam());
	}

	static async listJobs(params?: {
		status?: string;
		sweep_id?: string;
		sort?: string;
		limit?: number;
		offset?: number;
	}): Promise<{ data: TrainingJob[]; total: number; unavailable?: boolean }> {
		const query = new URLSearchParams();
		const model = getModelParam();
		if (model) query.set('model', model);
		if (params?.status) query.set('status', params.status);
		if (params?.sweep_id) query.set('sweep_id', params.sweep_id);
		if (params?.sort) query.set('sort', params.sort);
		if (params?.limit) query.set('limit', String(params.limit));
		if (params?.offset) query.set('offset', String(params.offset));
		const qs = query.toString();
		const res = await fetch(`${BASE_URL}/jobs${qs ? '?' + qs : ''}`);
		// ── P2-10: "Failed to list jobs: Bad Request" AS A GREETING ──────────
		//
		// A first-time visitor to the Training page met a red error box. The
		// cause is structural, not transient: `listJobs` sends `model=` from the
		// chat model store, which on a first load (and on any server that is not
		// serving a chat model at all -- an image/video-only host, which is what
		// the design review was on) is empty, and the route answers 400. There is
		// no job list to fail to fetch; there is no training backend addressed.
		//
		// AN ABSENT LIST IS NOT AN ERROR. 400 and 404 here mean "this server does
		// not answer training questions", which is a supported configuration and
		// reads as an empty page, not as a failure. Anything else IS a real
		// failure and carries the server's own message rather than `statusText`,
		// which is where the useless "Bad Request" came from.
		if (res.status === 400 || res.status === 404 || res.status === 501) {
			return { data: [], total: 0, unavailable: true };
		}
		if (!res.ok) {
			let detail = res.statusText;
			try {
				const body = await res.json();
				detail = body?.error?.message ?? body?.message ?? detail;
			} catch {
				/* a non-JSON body leaves statusText, which is still better than nothing */
			}
			throw new Error(`Failed to list jobs: ${detail}`);
		}
		const data = await res.json();
		const jobs = (data.data ?? data).map((job: Record<string, unknown>) =>
			trainingJob(job, getModelParam())
		);
		return { data: jobs, total: data.total ?? jobs.length };
	}

	static async getJob(jobId: string): Promise<TrainingJob> {
		const res = await fetch(appendModel(`${BASE_URL}/jobs/${jobId}`));
		if (!res.ok) throw new Error(`Failed to get job: ${res.statusText}`);
		return trainingJob(await res.json(), getModelParam());
	}

	static async cancelJob(jobId: string): Promise<void> {
		const res = await fetch(appendModel(`${BASE_URL}/jobs/${jobId}/cancel`), { method: 'POST' });
		if (!res.ok) throw new Error(`Failed to cancel job: ${res.statusText}`);
	}

	static async deleteJob(jobId: string): Promise<void> {
		const res = await fetch(appendModel(`${BASE_URL}/jobs/${jobId}`), { method: 'DELETE' });
		if (!res.ok) throw new Error(`Failed to delete job: ${res.statusText}`);
	}

	static async downloadAdapter(jobId: string): Promise<Blob> {
		const res = await fetch(appendModel(`${BASE_URL}/jobs/${jobId}/download`));
		if (!res.ok) throw new Error(`Failed to download adapter: ${res.statusText}`);
		return res.blob();
	}

	static async applyAdapter(jobId: string): Promise<{ applied: boolean; adapter_path: string }> {
		const res = await fetch(appendModel(`${BASE_URL}/jobs/${jobId}/apply`), { method: 'POST' });
		if (!res.ok) throw new Error(`Failed to apply adapter: ${res.statusText}`);
		return res.json();
	}

	static async reorderQueue(jobIds: string[]): Promise<void> {
		const res = await fetch(appendModel(`${BASE_URL}/jobs/reorder`), {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ job_ids: jobIds })
		});
		if (!res.ok) throw new Error(`Failed to reorder queue: ${res.statusText}`);
	}

	static async listFiles(dir?: string): Promise<{
		path: string;
		entries: Array<{ name: string; type: 'file' | 'dir'; size: number; modified: number }>;
	}> {
		const query = new URLSearchParams();
		const model = getModelParam();
		if (model) query.set('model', model);
		if (dir) query.set('dir', dir);
		const qs = query.toString();
		const res = await fetch(`${BASE_URL}/files${qs ? '?' + qs : ''}`);
		if (!res.ok) throw new Error(`Failed to list files: ${res.statusText}`);
		return res.json();
	}

	static async saveJob(jobId: string, path?: string): Promise<{ saved_to: string }> {
		const res = await fetch(appendModel(`${BASE_URL}/jobs/${jobId}/save`), {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(path ? { path } : {})
		});
		if (!res.ok) throw new Error(`Failed to save job: ${res.statusText}`);
		return res.json();
	}

	static async createSweep(params: {
		base_params: Partial<TrainingJobParams>;
		sweep_params: Record<string, number[]>;
	}): Promise<TrainingSweep> {
		const res = await fetch(appendModel(`${BASE_URL}/sweeps`), {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ ...params, model: getModelParam() })
		});
		if (!res.ok) throw new Error(`Failed to create sweep: ${res.statusText}`);
		return res.json();
	}

	static async getSweep(sweepId: string): Promise<TrainingSweep> {
		const res = await fetch(appendModel(`${BASE_URL}/sweeps/${sweepId}`));
		if (!res.ok) throw new Error(`Failed to get sweep: ${res.statusText}`);
		return res.json();
	}

	static async cancelSweep(sweepId: string): Promise<void> {
		const res = await fetch(appendModel(`${BASE_URL}/sweeps/${sweepId}/cancel`), {
			method: 'POST'
		});
		if (!res.ok) throw new Error(`Failed to cancel sweep: ${res.statusText}`);
	}

	static streamEvents(
		jobId: string,
		onEvent: (event: TrainingEvent) => void,
		onError?: (error: Error) => void
	): AbortController {
		const controller = new AbortController();

		fetch(appendModel(`${BASE_URL}/jobs/${jobId}/events`), {
			signal: controller.signal,
			headers: { Accept: 'text/event-stream' }
		})
			.then(async (response) => {
				if (!response.ok || !response.body) {
					throw new Error(`SSE failed: ${response.statusText}`);
				}

				const reader = response.body.getReader();
				const decoder = new TextDecoder();
				let buffer = '';

				while (true) {
					const { done, value } = await reader.read();
					if (done) break;

					buffer += decoder.decode(value, { stream: true });
					const lines = buffer.split('\n');
					buffer = lines.pop() ?? '';

					for (const line of lines) {
						if (line.startsWith('data: ')) {
							try {
								const event = trainingEvent(JSON.parse(line.slice(6)), jobId);
								onEvent(event);
							} catch {
								// ignore parse errors
							}
						}
					}
				}
			})
			.catch((err) => {
				if (err.name !== 'AbortError') {
					onError?.(err);
				}
			});

		return controller;
	}
}
