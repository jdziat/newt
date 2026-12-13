import { afterEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { serverStore } from '$lib/stores/server.svelte';
import { visibleNavItems } from '$lib/utils/nav-items';
import AppRail from './fixtures/AppRailHarness.svelte';
import AppRailMobile from '$lib/components/app/navigation/AppRailMobile.svelte';

vi.mock('mode-watcher', () => ({ mode: { current: 'light' }, toggleMode: vi.fn() }));
vi.mock('$app/environment', () => ({ browser: true }));

function props(
	capabilities: { images: boolean; videos: boolean },
	workspace_support?: { images: boolean; videos: boolean }
) {
	serverStore.props = {
		capabilities: { ...capabilities, lora: false },
		workspace_support
	} as ApiLlamaCppServerProps;
}
afterEach(() => {
	serverStore.props = null;
});
describe('workspace support is independent of model residency', () => {
	it('keeps unloaded supported workspaces in desktop and mobile navigation', () => {
		props({ images: false, videos: false }, { images: true, videos: true });
		expect(serverStore.hasImageGeneration).toBe(false);
		expect(serverStore.hasVideoGeneration).toBe(false);
		for (const Component of [AppRail, AppRailMobile]) {
			const screen = render(Component);
			for (const destination of ['images', 'videos', 'gallery'])
				expect(screen.container.querySelector(`a[href="#/${destination}"]`)).toBeTruthy();
		}
	});
	it('respects explicit unsupported workspaces even if a capability is true', () => {
		props({ images: true, videos: true }, { images: false, videos: false });
		expect(visibleNavItems().map((item) => item.id)).not.toContain('images');
		expect(visibleNavItems().map((item) => item.id)).not.toContain('videos');
		expect(visibleNavItems().map((item) => item.id)).toContain('gallery');
	});
	it('falls back to legacy capabilities without inventing server support', () => {
		props({ images: true, videos: false });
		expect(serverStore.supportsImageWorkspace).toBe(true);
		expect(serverStore.supportsVideoWorkspace).toBe(false);
		props({ images: false, videos: true });
		expect(serverStore.supportsImageWorkspace).toBe(false);
		expect(serverStore.supportsVideoWorkspace).toBe(true);
	});
	it('keeps local gallery reachable before server properties arrive', () => {
		serverStore.props = null;
		const destinations = visibleNavItems().map((item) => item.id);
		expect(destinations).toContain('gallery');
		expect(destinations).not.toContain('images');
		expect(destinations).not.toContain('videos');
	});
});
