import { describe, it, expect, beforeEach } from 'vitest';
import {
	modeSidebarStore,
	MODE_SIDEBAR_MIN_WIDTH,
	MODE_SIDEBAR_MAX_WIDTH,
	MODE_SIDEBAR_DEFAULT_WIDTH
} from '$lib/stores/mode-sidebar.svelte';

const WIDTH_KEY = 'LlamaCppWebui.modeSidebarWidth';
const COLLAPSED_KEY = 'LlamaCppWebui.modeSidebarCollapsed';

describe('modeSidebarStore', () => {
	beforeEach(() => {
		localStorage.clear();
		modeSidebarStore.width = MODE_SIDEBAR_DEFAULT_WIDTH;
		modeSidebarStore.collapsed = false;
	});

	it('defaults to 288px, uncollapsed', () => {
		expect(MODE_SIDEBAR_DEFAULT_WIDTH).toBe(288);
		expect(modeSidebarStore.width).toBe(288);
		expect(modeSidebarStore.collapsed).toBe(false);
	});

	it('saveWidth persists to localStorage', () => {
		modeSidebarStore.saveWidth(420);
		expect(modeSidebarStore.width).toBe(420);
		expect(localStorage.getItem(WIDTH_KEY)).toBe('420');
	});

	it('saveWidth clamps below the minimum', () => {
		modeSidebarStore.saveWidth(10);
		expect(modeSidebarStore.width).toBe(MODE_SIDEBAR_MIN_WIDTH);
	});

	it('saveWidth clamps above the maximum', () => {
		modeSidebarStore.saveWidth(9999);
		expect(modeSidebarStore.width).toBe(MODE_SIDEBAR_MAX_WIDTH);
	});

	it('reset() returns width to the default and persists it', () => {
		modeSidebarStore.saveWidth(500);
		expect(modeSidebarStore.width).toBe(500);
		modeSidebarStore.reset();
		expect(modeSidebarStore.width).toBe(MODE_SIDEBAR_DEFAULT_WIDTH);
		expect(localStorage.getItem(WIDTH_KEY)).toBe(String(MODE_SIDEBAR_DEFAULT_WIDTH));
	});

	it('toggle/collapse/expand persist the collapsed flag', () => {
		modeSidebarStore.collapse();
		expect(modeSidebarStore.collapsed).toBe(true);
		expect(localStorage.getItem(COLLAPSED_KEY)).toBe('true');

		modeSidebarStore.expand();
		expect(modeSidebarStore.collapsed).toBe(false);
		expect(localStorage.getItem(COLLAPSED_KEY)).toBe('false');

		modeSidebarStore.toggle();
		expect(modeSidebarStore.collapsed).toBe(true);
	});
});
