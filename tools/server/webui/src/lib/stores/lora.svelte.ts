import { LoraService } from '$lib/services/lora';
import type { LoraAdapter, LoraAdapterUpdate } from '$lib/types';

class LoraStore {
	adapters = $state<LoraAdapter[]>([]);
	loading = $state(false);
	error = $state<string | null>(null);

	async fetch(): Promise<void> {
		this.loading = true;
		this.error = null;

		try {
			this.adapters = await LoraService.list();
		} catch {
			// P3-4. The comment already said "silently handle" and the next line
			// then warned. A build without /lora-adapters is not a fault, and the
			// empty list below is the entire, correct response to it.
			this.adapters = [];
		} finally {
			this.loading = false;
		}
	}

	async updateAdapters(updates: LoraAdapterUpdate[]): Promise<void> {
		this.loading = true;
		this.error = null;

		try {
			await LoraService.update(updates);
			await this.fetch();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to update adapters';
		} finally {
			this.loading = false;
		}
	}

	async loadAdapter(path: string, scale: number = 1.0): Promise<void> {
		this.loading = true;
		this.error = null;

		try {
			await LoraService.update([{ path, scale }]);
			await this.fetch();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to load adapter';
		} finally {
			this.loading = false;
		}
	}

	async setScale(id: number, scale: number): Promise<void> {
		this.error = null;

		try {
			await LoraService.update([{ id, scale }]);
			// Update local state immediately
			const adapter = this.adapters.find((a) => a.id === id);
			if (adapter) {
				adapter.scale = scale;
			}
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to set scale';
		}
	}
}

export const loraStore = new LoraStore();

export const loraAdapters = () => loraStore.adapters;
export const loraLoading = () => loraStore.loading;
export const loraError = () => loraStore.error;
