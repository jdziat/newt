import { browser } from '$app/environment';
import type { TrainingPreset, TrainingJobParams } from '$lib/types/training';

const STORAGE_KEY = 'Newt.trainingPresets';

const BUILTIN_PRESETS: TrainingPreset[] = [
	{
		name: 'Quick',
		params: { epochs: 1, learning_rate: 3e-4, auto_lr: false },
		builtin: true
	},
	{
		name: 'Standard',
		params: { epochs: 3, auto_lr: true, early_stopping_patience: 2 },
		builtin: true
	},
	{
		name: 'Thorough',
		params: {
			epochs: 5,
			learning_rate: 1e-5,
			early_stopping_patience: 3,
			warmup_steps: 50
		},
		builtin: true
	}
];

class TrainingPresetsStore {
	presets = $state<TrainingPreset[]>([]);

	constructor() {
		if (browser) {
			this.load();
		}
	}

	private load() {
		try {
			const raw = localStorage.getItem(STORAGE_KEY);
			if (raw) {
				const saved: TrainingPreset[] = JSON.parse(raw);
				this.presets = [...BUILTIN_PRESETS, ...saved.filter((p) => !p.builtin)];
			} else {
				this.presets = [...BUILTIN_PRESETS];
			}
		} catch {
			this.presets = [...BUILTIN_PRESETS];
		}
	}

	private save() {
		try {
			const userPresets = this.presets.filter((p) => !p.builtin);
			localStorage.setItem(STORAGE_KEY, JSON.stringify(userPresets));
			return true;
		} catch {
			return false;
		}
	}

	get allPresets(): TrainingPreset[] {
		return this.presets;
	}

	savePreset(name: string, params: Partial<TrainingJobParams>) {
		const preset: TrainingPreset = {
			name: name.trim(),
			params: { ...params },
			builtin: false
		};
		this.presets = [
			...this.presets.filter((existing) => existing.builtin || existing.name !== preset.name),
			preset
		];
		return this.save();
	}

	loadPreset(name: string): Partial<TrainingJobParams> | null {
		const preset = this.presets.find((p) => p.name === name);
		return preset ? { ...preset.params } : null;
	}

	deletePreset(name: string) {
		const preset = this.presets.find((p) => p.name === name);
		if (preset?.builtin) return; // cannot delete builtin
		this.presets = this.presets.filter((p) => p.name !== name);
		this.save();
	}
}

export const trainingPresetsStore = new TrainingPresetsStore();
