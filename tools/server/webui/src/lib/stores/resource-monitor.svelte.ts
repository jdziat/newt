import { browser } from '$app/environment';
import { modelsStore } from '$lib/stores/models.svelte';

interface SlotInfo {
	id: number;
	n_ctx: number;
	n_predict: number;
	is_processing: boolean;
	n_decoded: number;
	n_remaining: number;
}

interface HealthInfo {
	status: string;
	slots_idle?: number;
	slots_processing?: number;
}

function appendModel(url: string): string {
	const model =
		modelsStore.singleModelName ?? modelsStore.selectedModel?.model ?? '';
	if (model) {
		const sep = url.includes('?') ? '&' : '?';
		return `${url}${sep}model=${encodeURIComponent(model)}`;
	}
	return url;
}

class ResourceMonitorStore {
	slots = $state<SlotInfo[]>([]);
	health = $state<HealthInfo | null>(null);
	lastTokPerSec = $state<number | null>(null);
	loading = $state(false);
	error = $state<string | null>(null);

	private interval: ReturnType<typeof setInterval> | null = null;

	startPolling(intervalMs = 5000) {
		if (!browser) return;
		this.stopPolling();
		this.fetchAll();
		this.interval = setInterval(() => this.fetchAll(), intervalMs);
	}

	stopPolling() {
		if (this.interval) {
			clearInterval(this.interval);
			this.interval = null;
		}
	}

	updateTokPerSec(value: number) {
		this.lastTokPerSec = value;
	}

	private async fetchAll() {
		this.loading = true;
		this.error = null;
		try {
			void this.fetchSystem();
			const [slotsRes, healthRes] = await Promise.allSettled([
				fetch(appendModel('./slots')),
				fetch('./health')
			]);

			if (slotsRes.status === 'fulfilled' && slotsRes.value.ok) {
				this.slots = await slotsRes.value.json();
			}

			if (healthRes.status === 'fulfilled' && healthRes.value.ok) {
				this.health = await healthRes.value.json();
			}
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Failed to fetch';
		} finally {
			this.loading = false;
		}
	}

	/**
	 * WHAT THE MACHINE IS DOING, from /v1/system/stats.
	 *
	 * Device memory is not in /metrics (Prometheus counters) or /slots
	 * (contexts, not hardware), so the panel could report context and nothing
	 * else. Absent fields stay absent: a host that cannot read /proc reports no
	 * load rather than a zero, because zero is a measurement.
	 */
	system = $state<{
		devices: Array<{
			name: string;
			description: string;
			backend: string;
			gpu: boolean;
			memory_free_bytes: number;
			memory_total_bytes: number;
		}>;
		host: {
			memory_total_bytes?: number;
			memory_available_bytes?: number;
			load_1m?: number;
			cpu_count?: number;
		};
	} | null>(null);

	private async fetchSystem(): Promise<void> {
		try {
			const res = await fetch(appendModel('./v1/system/stats'));
			if (res.ok) this.system = await res.json();
		} catch {
			// A server too old to have the endpoint keeps the panel working.
		}
	}

	get contextUsage(): { used: number; total: number; percent: number } | null {
		if (this.slots.length === 0) return null;
		// A SLOT CAN OMIT EITHER FIELD. /slots is a server-side struct that has
		// gained and lost members over releases, and one slot missing n_decoded
		// turned the whole sum into NaN, which reached the sidebar badge as the
		// literal string "NaN% ctx". Sum only the numbers that are numbers.
		const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : 0);
		const total = this.slots.reduce((sum, s) => sum + num(s.n_ctx), 0);
		const used = this.slots.reduce((sum, s) => sum + num(s.n_decoded), 0);
		if (total <= 0) return null;
		return { used, total, percent: (used / total) * 100 };
	}
}

export const resourceMonitorStore = new ResourceMonitorStore();
