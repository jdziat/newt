import { browser } from '$app/environment';
import { localId } from '$lib/utils/local-id';

const STORAGE_KEY = 'LlamaCppWebui.systemPrompts';

export interface SavedSystemPrompt {
	id: string;
	name: string;
	content: string;
	createdAt: number;
}

class SystemPromptsStore {
	prompts = $state<SavedSystemPrompt[]>([]);

	constructor() {
		if (browser) {
			this.load();
		}
	}

	private load() {
		try {
			const raw = localStorage.getItem(STORAGE_KEY);
			if (raw) {
				this.prompts = JSON.parse(raw);
			}
		} catch {
			this.prompts = [];
		}
	}

	private save() {
		try {
			localStorage.setItem(STORAGE_KEY, JSON.stringify(this.prompts));
		} catch {
			// localStorage unavailable
		}
	}

	add(name: string, content: string) {
		const prompt: SavedSystemPrompt = {
			id: localId('prompt'),
			name: name.trim(),
			content,
			createdAt: Date.now()
		};
		this.prompts = [prompt, ...this.prompts];
		this.save();
	}

	remove(id: string) {
		this.prompts = this.prompts.filter((p) => p.id !== id);
		this.save();
	}

	search(query: string): SavedSystemPrompt[] {
		if (!query.trim()) return this.prompts;
		const q = query.toLowerCase();
		return this.prompts.filter(
			(p) => p.name.toLowerCase().includes(q) || p.content.toLowerCase().includes(q)
		);
	}
}

export const systemPromptsStore = new SystemPromptsStore();
