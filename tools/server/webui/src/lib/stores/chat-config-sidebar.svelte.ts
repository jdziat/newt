import { browser } from '$app/environment';

const WIDTH_STORAGE_KEY = 'LlamaCppWebui.chatConfigSidebarWidth';
const COLLAPSED_STORAGE_KEY = 'LlamaCppWebui.chatConfigSidebarCollapsed';

export const SIDEBAR_MIN_WIDTH = 200;
export const SIDEBAR_MAX_WIDTH = 600;
export const SIDEBAR_DEFAULT_WIDTH = 288;

class ChatConfigSidebarStore {
	collapsed = $state(true);
	width = $state(SIDEBAR_DEFAULT_WIDTH);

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
				if (w >= SIDEBAR_MIN_WIDTH && w <= SIDEBAR_MAX_WIDTH) {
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
		this.width = w;
		try {
			localStorage.setItem(WIDTH_STORAGE_KEY, String(w));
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

	private saveCollapsed() {
		try {
			localStorage.setItem(COLLAPSED_STORAGE_KEY, String(this.collapsed));
		} catch {
			// localStorage unavailable
		}
	}
}

export const chatConfigSidebarStore = new ChatConfigSidebarStore();
