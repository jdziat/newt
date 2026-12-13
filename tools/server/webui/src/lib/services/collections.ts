import { getJsonHeaders } from '$lib/utils';
import type {
	Collection,
	Dataset,
	CollectionJob,
	CollectionJobEvent,
	CollectionTrainRequest
} from '$lib/types/collections';

/**
 * Typed collections error — carries the HTTP status code so callers can
 * distinguish 400 (bad input), 404 (not found), 503 (busy), 500 (server error).
 */
export class CollectionsHttpError extends Error {
	constructor(
		message: string,
		public readonly status: number
	) {
		super(message);
		this.name = 'CollectionsHttpError';
	}
}

/**
 * CollectionsService - Stateless service for Chronos-2 collections API communication
 *
 * POST   /v1/collections                       - Create a collection
 * GET    /v1/collections                       - List collections
 * GET    /v1/collections/:id                   - Get a collection
 * DELETE /v1/collections/:id                   - Delete a collection
 * POST   /v1/collections/:id/datasets          - Upload a JSONL dataset
 * GET    /v1/collections/:id/datasets          - List datasets
 * POST   /v1/collections/:id/train             - Start a training job
 * GET    /v1/collections/:id/jobs/:jid         - Get job status
 * POST   /v1/collections/:id/jobs/:jid/cancel  - Cancel a job
 * GET    /v1/collections/:id/jobs/:jid/events  - SSE job event stream
 *
 * All URLs use `new URL('./v1/collections...', window.location.href)` so that
 * hash-based SPA routing works correctly at any base path.
 */
export class CollectionsService {
	// ── Internal helpers ────────────────────────────────────────────────────────

	private static url(path: string): string {
		return new URL(`./v1/collections${path}`, window.location.href).toString();
	}

	private static async throwIfNotOk(response: Response): Promise<void> {
		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new CollectionsHttpError(
				(error as { error?: { message?: string } })?.error?.message ||
					`Collections request failed (${response.status})`,
				response.status
			);
		}
	}

	// ── Collection CRUD ─────────────────────────────────────────────────────────

	/** Create a new collection. */
	static async createCollection(
		name: string,
		base_model?: string
	): Promise<{ collection_id: string }> {
		const body: Record<string, string> = { name };
		if (base_model !== undefined) body.base_model = base_model;

		const response = await fetch(CollectionsService.url(''), {
			method: 'POST',
			headers: getJsonHeaders(),
			body: JSON.stringify(body)
		});

		await CollectionsService.throwIfNotOk(response);
		return response.json() as Promise<{ collection_id: string }>;
	}

	/** List all collections. */
	static async listCollections(): Promise<Collection[]> {
		const response = await fetch(CollectionsService.url(''), {
			headers: getJsonHeaders()
		});

		await CollectionsService.throwIfNotOk(response);
		return response.json() as Promise<Collection[]>;
	}

	/** Get a single collection by ID. */
	static async getCollection(id: string): Promise<Collection> {
		const response = await fetch(CollectionsService.url(`/${id}`), {
			headers: getJsonHeaders()
		});

		await CollectionsService.throwIfNotOk(response);
		return response.json() as Promise<Collection>;
	}

	/** Delete a collection (204 No Content). */
	static async deleteCollection(id: string): Promise<void> {
		const response = await fetch(CollectionsService.url(`/${id}`), {
			method: 'DELETE',
			headers: getJsonHeaders()
		});

		await CollectionsService.throwIfNotOk(response);
	}

	// ── Datasets ────────────────────────────────────────────────────────────────

	/**
	 * Upload a JSONL dataset to a collection.
	 * The body is raw JSONL text (one JSON object per line).
	 */
	static async uploadDataset(id: string, jsonlText: string): Promise<Dataset> {
		const response = await fetch(CollectionsService.url(`/${id}/datasets`), {
			method: 'POST',
			headers: { 'Content-Type': 'application/x-ndjson' },
			body: jsonlText
		});

		await CollectionsService.throwIfNotOk(response);
		return response.json() as Promise<Dataset>;
	}

	/** List datasets in a collection. */
	static async listDatasets(id: string): Promise<Dataset[]> {
		const response = await fetch(CollectionsService.url(`/${id}/datasets`), {
			headers: getJsonHeaders()
		});

		await CollectionsService.throwIfNotOk(response);
		return response.json() as Promise<Dataset[]>;
	}

	// ── Training jobs ───────────────────────────────────────────────────────────

	/** Start a training job for a collection. Returns 202 Accepted. */
	static async train(id: string, body: CollectionTrainRequest): Promise<{ job_id: string }> {
		const response = await fetch(CollectionsService.url(`/${id}/train`), {
			method: 'POST',
			headers: getJsonHeaders(),
			body: JSON.stringify(body)
		});

		await CollectionsService.throwIfNotOk(response);
		return response.json() as Promise<{ job_id: string }>;
	}

	/** Get the status of a training job. */
	static async getJob(id: string, jid: string): Promise<CollectionJob> {
		const response = await fetch(CollectionsService.url(`/${id}/jobs/${jid}`), {
			headers: getJsonHeaders()
		});

		await CollectionsService.throwIfNotOk(response);
		return response.json() as Promise<CollectionJob>;
	}

	/** Cancel a running training job. */
	static async cancelJob(id: string, jid: string): Promise<void> {
		const response = await fetch(CollectionsService.url(`/${id}/jobs/${jid}/cancel`), {
			method: 'POST',
			headers: getJsonHeaders()
		});

		await CollectionsService.throwIfNotOk(response);
	}

	/**
	 * Stream Server-Sent Events from a training job.
	 *
	 * Clones TrainingService.streamEvents (fetch + ReadableStream reader + TextDecoder
	 * with buffer-split on '\n', parsing 'data: ' lines as JSON).
	 * Detects the terminal sentinel `data: [DONE]` and closes the stream.
	 * Passes typed CollectionJobEvent objects to onEvent.
	 *
	 * `onDone` fires exactly once when the stream ends benignly — either the
	 * `[DONE]` sentinel arrives OR the response body reaches a clean EOF (server
	 * closed without a sentinel, e.g. an old build or a truncating proxy). It does
	 * NOT fire on abort or on a transport error (those route to `onError`). Callers
	 * use it to reconcile against `getJob` in case a terminal event was dropped.
	 *
	 * A non-ok response throws a {@link CollectionsHttpError} carrying the status
	 * code so callers can special-case 404 (job evicted / server restarted).
	 *
	 * @returns AbortController — call .abort() to stop streaming.
	 */
	static streamJobEvents(
		id: string,
		jid: string,
		onEvent: (event: CollectionJobEvent) => void,
		onError?: (err: Error) => void,
		onDone?: () => void
	): AbortController {
		const controller = new AbortController();

		fetch(
			CollectionsService.url(`/${encodeURIComponent(id)}/jobs/${encodeURIComponent(jid)}/events`),
			{
				signal: controller.signal,
				headers: { Accept: 'text/event-stream' }
			}
		)
			.then(async (response) => {
				if (!response.ok || !response.body) {
					throw new CollectionsHttpError(
						`SSE failed: ${response.statusText || response.status}`,
						response.status
					);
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
							const payload = line.slice(6);

							// Detect terminal sentinel — close the stream and notify onDone.
							if (payload === '[DONE]') {
								controller.abort();
								onDone?.();
								return;
							}

							try {
								const event = JSON.parse(payload) as CollectionJobEvent;
								onEvent(event);
							} catch {
								// ignore parse errors on malformed SSE lines
							}
						}
					}
				}

				// Clean EOF without a [DONE] sentinel — still a benign end-of-stream.
				onDone?.();
			})
			.catch((err: unknown) => {
				if (err instanceof Error && err.name !== 'AbortError') {
					onError?.(err);
				}
			});

		return controller;
	}
}
