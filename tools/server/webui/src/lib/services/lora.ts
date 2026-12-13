import { getJsonHeaders } from '$lib/utils';
import type { LoraAdapter, LoraAdapterUpdate } from '$lib/types';
import { modelsStore } from '$lib/stores/models.svelte';

export class LoraService {
	static async list(modelName?: string): Promise<LoraAdapter[]> {
		const url = new URL('./lora-adapters', window.location.href);
		// In router mode, the proxy requires a model query param
		const name = modelName ?? modelsStore.singleModelName ?? modelsStore.selectedModel?.model;
		if (name) {
			url.searchParams.set('model', name);
		}

		const response = await fetch(url.toString(), { headers: getJsonHeaders() });

		if (!response.ok) {
			throw new Error(`Failed to list adapters: ${response.status}`);
		}

		return response.json();
	}

	static async update(
		adapters: LoraAdapterUpdate[],
		modelName?: string
	): Promise<{ success: boolean }> {
		const url = new URL('./lora-adapters', window.location.href);
		// In router mode, the proxy extracts model from JSON body.
		// Since lora-adapters expects an array body, we add model as query param
		// so the proxy can route correctly.
		const name = modelName ?? modelsStore.singleModelName ?? modelsStore.selectedModel?.model;
		if (name) {
			url.searchParams.set('model', name);
		}

		const response = await fetch(url.toString(), {
			method: 'POST',
			headers: getJsonHeaders(),
			body: JSON.stringify(adapters)
		});

		if (!response.ok) {
			const error = await response.json();
			throw new Error(error?.error?.message || `Failed to update adapters: ${response.status}`);
		}

		return response.json();
	}
}
