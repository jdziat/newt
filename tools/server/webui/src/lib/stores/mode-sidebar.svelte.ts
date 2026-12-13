import { browser } from '$app/environment';

const WIDTH_STORAGE_KEY = 'LlamaCppWebui.modeSidebarWidth';
const COLLAPSED_STORAGE_KEY = 'LlamaCppWebui.modeSidebarCollapsed';

export const MODE_SIDEBAR_MIN_WIDTH = 240;
export const MODE_SIDEBAR_MAX_WIDTH = 560;
export const MODE_SIDEBAR_DEFAULT_WIDTH = 288; // == the previous fixed 18rem

/**
 * Persisted width + collapsed state for the resizable mode sidebar (column 2 of
 * the app shell). Mirrors the proven `chat-config-sidebar` store pattern, with an
 * added `reset()` for double-click-to-default on the drag handle.
 */
class ModeSidebarStore {
	collapsed = $state(false);
	width = $state(MODE_SIDEBAR_DEFAULT_WIDTH);

	constructor() {
		if (browser) {
			this.load();
		}
	}

	private load() {
		try {
			const savedWidth = localStorage.getItem(WIDTH_STORAGE_KEY);
			if (savedWidth) {
				const w = parseInt(savedWidth, 10);
				if (w >= MODE_SIDEBAR_MIN_WIDTH && w <= MODE_SIDEBAR_MAX_WIDTH) {
					this.width = w;
				}
			}
			const savedCollapsed = localStorage.getItem(COLLAPSED_STORAGE_KEY);
			if (savedCollapsed !== null) {
				this.collapsed = savedCollapsed === 'true';
			}
		} catch {
			// localStorage unavailable
		}
	}

	saveWidth(w: number) {
		this.width = Math.min(MODE_SIDEBAR_MAX_WIDTH, Math.max(MODE_SIDEBAR_MIN_WIDTH, w));
		try {
			localStorage.setItem(WIDTH_STORAGE_KEY, String(this.width));
		} catch {
			// localStorage unavailable
		}
	}

	toggle() {
		this.collapsed = !this.collapsed;
		this.saveCollapsed();
	}

	collapse() {
		this.collapsed = true;
		this.saveCollapsed();
	}

	expand() {
		this.collapsed = false;
		this.saveCollapsed();
	}

	reset() {
		this.saveWidth(MODE_SIDEBAR_DEFAULT_WIDTH);
	}

	private saveCollapsed() {
		try {
			localStorage.setItem(COLLAPSED_STORAGE_KEY, String(this.collapsed));
		} catch {
			// localStorage unavailable
		}
	}
}

export const modeSidebarStore = new ModeSidebarStore();
