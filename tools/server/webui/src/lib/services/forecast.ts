import { getJsonHeaders } from '$lib/utils';
import type { ForecastRequest, ForecastResponse, ChronosModelStatus } from '$lib/types/forecast';

/**
 * Typed forecast error — carries the HTTP status code so callers can
 * distinguish 400 (bad input), 503 (no model / busy), 500 (engine error).
 */
export class ForecastHttpError extends Error {
	constructor(
		message: string,
		public readonly status: number
	) {
		super(message);
		this.name = 'ForecastHttpError';
	}
}

/**
 * ForecastService - Stateless service for Chronos-2 forecast API communication
 *
 * POST /v1/forecast          - Run a forecast
 * GET  /v1/chronos/models/status  - Check model loaded state
 * POST /v1/chronos/models/load    - Load a .gguf model
 * POST /v1/chronos/models/unload  - Unload the current model
 *
 * All URLs use `new URL('./v1/...', window.location.href)` so that the
 * hash-based SPA routing works correctly at any base path.
 */
export class ForecastService {
	/**
	 * Run a Chronos-2 forecast.
	 * @param req - Validated forecast request body
	 * @param signal - Optional AbortSignal for cancellation
	 */
	static async forecast(req: ForecastRequest, signal?: AbortSignal): Promise<ForecastResponse> {
		const response = await fetch(
			new URL('./v1/forecast', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders(),
				body: JSON.stringify(req),
				signal
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new ForecastHttpError(
				error?.error?.message || `Forecast failed (${response.status})`,
				response.status
			);
		}

		return response.json() as Promise<ForecastResponse>;
	}
}

/**
 * ForecastModelsService - Stateless service for Chronos model management endpoints
 */
export class ForecastModelsService {
	/**
	 * Fetch the Chronos model status (loaded / model_path / backend).
	 * Returns 503 when no model is loaded — callers should handle gracefully.
	 */
	static async getStatus(): Promise<ChronosModelStatus> {
		const response = await fetch(
			new URL('./v1/chronos/models/status', window.location.href).toString(),
			{ headers: getJsonHeaders() }
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(
				error?.error?.message ||
					`Failed to get Chronos model status (${response.status})`
			);
		}

		return response.json() as Promise<ChronosModelStatus>;
	}

	/**
	 * Load a Chronos GGUF model by path.
	 * Returns 409 if busy, 400 on bad path, 500 on engine error.
	 */
	static async load(path: string): Promise<{ success: boolean; error?: string }> {
		const response = await fetch(
			new URL('./v1/chronos/models/load', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders(),
				body: JSON.stringify({ model: path })
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(
				error?.error?.message ||
					`Failed to load Chronos model (${response.status})`
			);
		}

		return response.json();
	}

	/**
	 * Unload the currently loaded Chronos model.
	 * Returns 503 if busy.
	 */
	static async unload(): Promise<{ success: boolean; error?: string }> {
		const response = await fetch(
			new URL('./v1/chronos/models/unload', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders()
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(
				error?.error?.message ||
					`Failed to unload Chronos model (${response.status})`
			);
		}

		return response.json();
	}
}
