import { asset } from '$app/paths';
const base = asset('').replace(/\/$/, '');
import { getJsonHeaders } from '$lib/utils';
import type {
	HFModelSearchResult,
	HFResolveResponse,
	HFPullAsyncResponse,
	HFCachedModel,
	HFDownloadProgress,
	HFDownloadsResponse,
} from '$lib/types';

const HF_API_BASE = 'https://huggingface.co/api';

/**
 * HuggingFaceService - Stateless service for HuggingFace model browser
 *
 * Search calls go directly to the HuggingFace API (public, CORS-friendly).
 * Resolve/Pull/Cached calls go to the backend (uses server-side HF token).
 */
export class HuggingFaceService {
	/**
	 * Search HuggingFace for GGUF models
	 */
	static async search(query: string, limit: number = 20): Promise<HFModelSearchResult[]> {
		const params = new URLSearchParams({
			search: query,
			filter: 'gguf',
			sort: 'downloads',
			direction: '-1',
			limit: limit.toString()
		});

		const response = await fetch(`${HF_API_BASE}/models?${params}`);

		if (!response.ok) {
			throw new Error(`HuggingFace search failed (status ${response.status})`);
		}

		return response.json() as Promise<HFModelSearchResult[]>;
	}

	/**
	 * Get model info including file list from HuggingFace
	 * Returns only .gguf filenames from the repo
	 */
	static async getModelFiles(repoId: string): Promise<string[]> {
		const response = await fetch(`${HF_API_BASE}/models/${repoId}`);

		if (!response.ok) {
			throw new Error(`Failed to fetch model info for ${repoId} (status ${response.status})`);
		}

		const data = (await response.json()) as HFModelSearchResult;
		const siblings = data.siblings ?? [];

		return siblings
			.map((s) => s.rfilename)
			.filter((name) => name.endsWith('.gguf'))
			.sort();
	}

	/**
	 * Resolve a HF repo:tag to GGUF filename (backend endpoint)
	 */
	static async resolve(model: string): Promise<HFResolveResponse> {
		const response = await fetch(`${base}/v1/models/hf/resolve`, {
			method: 'POST',
			headers: getJsonHeaders(),
			body: JSON.stringify({ model })
		});

		if (!response.ok) {
			const err = await response.json().catch(() => ({}));
			throw new Error(
				(err as { error?: string }).error ||
					`Failed to resolve model (status ${response.status})`
			);
		}

		return response.json() as Promise<HFResolveResponse>;
	}

	/**
	 * Start downloading a model from HuggingFace (backend endpoint, async)
	 * @param model - HuggingFace repo ID (e.g., "unsloth/Qwen3-8B-GGUF")
	 * @param file - Optional explicit GGUF filename (e.g., "Qwen3-8B-Q4_K_M.gguf")
	 */
	static async pull(model: string, file?: string): Promise<HFPullAsyncResponse> {
		const body: Record<string, string> = { model };
		if (file) {
			body.file = file;
		}

		const response = await fetch(`${base}/v1/models/hf/pull`, {
			method: 'POST',
			headers: getJsonHeaders(),
			body: JSON.stringify(body)
		});

		if (!response.ok) {
			const err = await response.json().catch(() => ({}));
			throw new Error(
				(err as { error?: string }).error ||
					`Failed to pull model (status ${response.status})`
			);
		}

		return response.json() as Promise<HFPullAsyncResponse>;
	}

	/**
	 * List locally cached HuggingFace models (backend endpoint)
	 */
	static async listCached(): Promise<HFCachedModel[]> {
		const response = await fetch(`${base}/v1/models/hf/cached`, {
			headers: getJsonHeaders()
		});

		if (!response.ok) {
			throw new Error(`Failed to list cached models (status ${response.status})`);
		}

		const data = (await response.json()) as { object: string; data: HFCachedModel[] };
		return data.data;
	}

	/**
	 * Get all active/recent download progress (backend endpoint)
	 */
	static async getDownloads(): Promise<HFDownloadProgress[]> {
		const response = await fetch(`${base}/v1/models/hf/downloads`, {
			headers: getJsonHeaders()
		});

		if (!response.ok) {
			throw new Error(`Failed to fetch downloads (status ${response.status})`);
		}

		const data = (await response.json()) as HFDownloadsResponse;
		return data.downloads;
	}

	/**
	 * Cancel an in-progress download (backend endpoint)
	 */
	static async cancelDownload(id: string): Promise<void> {
		const response = await fetch(`${base}/v1/models/hf/downloads`, {
			method: 'DELETE',
			headers: getJsonHeaders(),
			body: JSON.stringify({ id })
		});

		if (!response.ok) {
			const err = await response.json().catch(() => ({}));
			throw new Error(
				(err as { error?: string }).error ||
					`Failed to cancel download (status ${response.status})`
			);
		}
	}
}
