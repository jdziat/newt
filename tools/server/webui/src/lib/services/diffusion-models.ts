import { getJsonHeaders } from '$lib/utils';
import type {
	DiffusionModelsListResponse,
	DiffusionModelsStatusResponse,
	DiffusionModelLoadRequest,
	DiffusionLoraLoadRequest,
	DiffusionControlnetLoadRequest,
	DiffusionIpAdapterLoadRequest,
	DiffusionModelCategory
} from '$lib/types';

/**
 * DiffusionModelsService - Stateless service for diffusion model management API communication
 *
 * Handles communication with diffusion model endpoints:
 * - `/v1/diffusion/models` - List available diffusion models
 * - `/v1/diffusion/models/load` - Load a diffusion model
 * - `/v1/diffusion/models/unload` - Unload the current diffusion model
 * - `/v1/diffusion/models/status` - Check diffusion model status
 * - `/v1/diffusion/models/scan` - Re-scan model directories
 * - `/v1/diffusion/lora/*` - LoRA adapter management
 * - `/v1/diffusion/controlnet/*` - ControlNet model management
 * - `/v1/diffusion/ipadapter/*` - IP-Adapter management
 *
 * Used by: diffusionModelsStore
 */
export class DiffusionModelsService {
	// ─────────────────────────────────────────────────────────────────────────────
	// Model Listing & Status
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Fetch list of available diffusion models
	 * @param category - Optional category filter (image, video, lora, controlnet, etc.)
	 */
	static async list(category?: DiffusionModelCategory): Promise<DiffusionModelsListResponse> {
		const url = new URL('./v1/diffusion/models', window.location.href);
		if (category) {
			url.searchParams.set('category', category);
		}

		const response = await fetch(url.toString(), {
			headers: getJsonHeaders()
		});

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to fetch diffusion models (status ${response.status})`);
		}

		return response.json() as Promise<DiffusionModelsListResponse>;
	}

	/**
	 * Get current diffusion model status
	 */
	static async status(): Promise<DiffusionModelsStatusResponse> {
		const response = await fetch(
			new URL('./v1/diffusion/models/status', window.location.href).toString(),
			{ headers: getJsonHeaders() }
		);

		if (!response.ok) {
			throw new Error(`Failed to get diffusion model status (status ${response.status})`);
		}

		return response.json() as Promise<DiffusionModelsStatusResponse>;
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Model Load/Unload
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Load a diffusion model
	 * @param modelId - Model identifier (path or ID) to load
	 */
	static async load(modelId: string): Promise<{ success: boolean; error?: string }> {
		const payload: DiffusionModelLoadRequest = { model: modelId };

		const response = await fetch(
			new URL('./v1/diffusion/models/load', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders(),
				body: JSON.stringify(payload)
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to load diffusion model (status ${response.status})`);
		}

		return response.json();
	}

	/**
	 * Unload the current diffusion model
	 */
	static async unload(): Promise<{ success: boolean; error?: string }> {
		const response = await fetch(
			new URL('./v1/diffusion/models/unload', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders()
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to unload diffusion model (status ${response.status})`);
		}

		return response.json();
	}

	/**
	 * Re-scan model directories for new/removed models
	 */
	static async scan(): Promise<{ success: boolean; count?: number }> {
		const response = await fetch(
			new URL('./v1/diffusion/models/scan', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders()
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to scan diffusion models (status ${response.status})`);
		}

		return response.json();
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// LoRA Adapter Management
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Load a LoRA adapter
	 * @param path - Path to the LoRA model file
	 * @param scale - LoRA scale factor (default 1.0)
	 */
	static async loadLora(path: string, scale: number = 1.0): Promise<{ success: boolean; error?: string }> {
		const payload: DiffusionLoraLoadRequest = { path, scale };

		const response = await fetch(
			new URL('./v1/diffusion/lora/load', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders(),
				body: JSON.stringify(payload)
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to load LoRA (status ${response.status})`);
		}

		return response.json();
	}

	/**
	 * Unload the current LoRA adapter
	 */
	static async unloadLora(): Promise<{ success: boolean; error?: string }> {
		const response = await fetch(
			new URL('./v1/diffusion/lora/unload', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders()
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to unload LoRA (status ${response.status})`);
		}

		return response.json();
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// ControlNet Management
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Load a ControlNet model
	 * @param path - Path to the ControlNet model file
	 * @param strength - ControlNet conditioning strength (default 1.0)
	 */
	static async loadControlnet(path: string, strength: number = 1.0): Promise<{ success: boolean; error?: string }> {
		const payload: DiffusionControlnetLoadRequest = { path, strength };

		const response = await fetch(
			new URL('./v1/diffusion/controlnet/load', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders(),
				body: JSON.stringify(payload)
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to load ControlNet (status ${response.status})`);
		}

		return response.json();
	}

	/**
	 * Unload the current ControlNet model
	 */
	static async unloadControlnet(): Promise<{ success: boolean; error?: string }> {
		const response = await fetch(
			new URL('./v1/diffusion/controlnet/unload', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders()
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to unload ControlNet (status ${response.status})`);
		}

		return response.json();
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// IP-Adapter Management
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Load an IP-Adapter
	 * @param path - Path to the IP-Adapter model file
	 * @param scale - IP-Adapter scale factor (default 1.0)
	 */
	static async loadIpAdapter(path: string, scale: number = 1.0): Promise<{ success: boolean; error?: string }> {
		const payload: DiffusionIpAdapterLoadRequest = { path, scale };

		const response = await fetch(
			new URL('./v1/diffusion/ipadapter/load', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders(),
				body: JSON.stringify(payload)
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to load IP-Adapter (status ${response.status})`);
		}

		return response.json();
	}

	/**
	 * Unload the current IP-Adapter
	 */
	static async unloadIpAdapter(): Promise<{ success: boolean; error?: string }> {
		const response = await fetch(
			new URL('./v1/diffusion/ipadapter/unload', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders()
			}
		);

		if (!response.ok) {
			const error = await response.json().catch(() => ({}));
			throw new Error(error?.error?.message || `Failed to unload IP-Adapter (status ${response.status})`);
		}

		return response.json();
	}
}
