import { browser } from '$app/environment';
import { settingsStore } from '$lib/stores/settings.svelte';
import { localId } from '$lib/utils/local-id';

const STORAGE_KEY = 'LlamaCppWebui.presets';

export interface ChatPreset {
	id: string;
	name: string;
	config: Record<string, unknown>;
	createdAt: number;
	updatedAt: number;
}

class PresetsStore {
	presets = $state<ChatPreset[]>([]);
	activePresetId = $state<string | null>(null);
	/**
	 * The preset a new conversation starts from. Separate from `activePresetId`,
	 * which is whatever is loaded right now: someone can try a preset without
	 * making it the one they always begin with.
	 */
	defaultPresetId = $state<string | null>(null);

	constructor() {
		if (browser) {
			this.load();
		}
	}

	private load() {
		try {
			const raw = localStorage.getItem(STORAGE_KEY);
			if (raw) {
				const data = JSON.parse(raw);
				this.presets = data.presets ?? [];
				this.activePresetId = data.activePresetId ?? null;
				this.defaultPresetId = data.defaultPresetId ?? null;
			}
		} catch {
			this.presets = [];
			this.activePresetId = null;
			this.defaultPresetId = null;
		}
	}

	private save() {
		try {
			localStorage.setItem(
				STORAGE_KEY,
				JSON.stringify({
					presets: this.presets,
					activePresetId: this.activePresetId,
					defaultPresetId: this.defaultPresetId
				})
			);
		} catch {
			// localStorage unavailable
		}
	}

	get activePreset(): ChatPreset | null {
		if (!this.activePresetId) return null;
		return this.presets.find((p) => p.id === this.activePresetId) ?? null;
	}

	saveCurrentAsPreset(name: string) {
		const config = settingsStore.getAllConfig();
		const preset: ChatPreset = {
			id: localId('preset'),
			name: name.trim(),
			config: { ...config },
			createdAt: Date.now(),
			updatedAt: Date.now()
		};
		this.presets = [preset, ...this.presets];
		this.activePresetId = preset.id;
		this.save();
	}

	updatePreset(id: string) {
		const config = settingsStore.getAllConfig();
		this.presets = this.presets.map((p) =>
			p.id === id ? { ...p, config: { ...config }, updatedAt: Date.now() } : p
		);
		this.save();
	}

	loadPreset(id: string) {
		const preset = this.presets.find((p) => p.id === id);
		if (!preset) return;
		settingsStore.updateMultipleConfig(preset.config as Partial<SettingsConfigType>);
		this.activePresetId = id;
		this.save();
	}

	removePreset(id: string) {
		if (this.defaultPresetId === id) this.defaultPresetId = null;
		this.presets = this.presets.filter((p) => p.id !== id);
		if (this.activePresetId === id) {
			this.activePresetId = null;
		}
		this.save();
	}

	/** Rename a preset in place. An empty name is ignored rather than stored. */
	renamePreset(id: string, name: string) {
		const trimmed = name.trim();
		if (!trimmed) return;
		const preset = this.presets.find((p) => p.id === id);
		if (!preset) return;
		preset.name = trimmed;
		preset.updatedAt = Date.now();
		this.save();
	}

	/** Make this the preset a new conversation starts from, or clear it. */
	setDefaultPreset(id: string | null) {
		this.defaultPresetId = id && this.presets.some((p) => p.id === id) ? id : null;
		this.save();
	}

	exportPresets(): string {
		return JSON.stringify(this.presets, null, 2);
	}

	importPresets(json: string) {
		const imported: ChatPreset[] = JSON.parse(json);
		if (!Array.isArray(imported)) throw new Error('Invalid preset data');
		// Merge, avoiding duplicate IDs
		const existingIds = new Set(this.presets.map((p) => p.id));
		const newPresets = imported.filter((p) => !existingIds.has(p.id));
		this.presets = [...newPresets, ...this.presets];
		this.save();
	}
}

export const presetsStore = new PresetsStore();
