/**
 * The primary navigation destinations — ONE list, for both rails.
 *
 * P3-1. The desktop rail and the mobile bar each carried a hand-maintained copy
 * of this array. Two lists that must agree and are edited separately eventually
 * do not agree, and the failure is silent: a surface reachable on a phone and
 * not on a desktop, or the reverse. Adding a function is one entry here.
 *
 * `show` is consulted at render time rather than baked in, because server workspace support
 * arrives after boot. An unloaded model does not remove a supported workspace.
 */
import {
	MessageSquare,
	Image,
	Film,
	GraduationCap,
	TrendingUp,
	Boxes,
	FileCode2,
	Package,
	LayoutGrid
, Search } from '@lucide/svelte';
import type { Component } from 'svelte';
import { supportsImageWorkspace, supportsVideoWorkspace } from '$lib/stores/server.svelte';

export type NavMode =
	| 'chat'
	| 'search'
	| 'images'
	| 'videos'
	| 'video-pipeline'
	| 'gallery'
	| 'admin'
	| 'models'
	| 'training'
	| 'forecast'
	| 'collections'
	| 'api-docs';

export interface NavItem {
	id: NavMode;
	/**
	 * The word shown under the icon and read by a screen reader.
	 *
	 * KEPT SHORT ON PURPOSE. It has to fit the rail without wrapping or
	 * truncating: a label clipped to "Collectio…" is worse than the icon alone,
	 * because it looks like a bug rather than a deliberate abbreviation.
	 */
	label: string;
	href: string;
	icon: Component;
	show?: () => boolean;
}

export const NAV_ITEMS: NavItem[] = [
	{ id: 'chat', label: 'Chat', href: '#/', icon: MessageSquare },
	// Everything this browser holds, in one query: chats by name, label or the
	// words inside them, and renders by prompt or label.
	{ id: 'search', label: 'Search', href: '#/search', icon: Search },
	{ id: 'images', label: 'Images', href: '#/images', icon: Image, show: supportsImageWorkspace },
	{ id: 'videos', label: 'Videos', href: '#/videos', icon: Film, show: supportsVideoWorkspace },
	{ id: 'video-pipeline', label: 'Pipeline', href: '#/video-pipeline', icon: Film, show: supportsVideoWorkspace },
	// Saved gallery entries live in this browser and survive model/server changes.
	{ id: 'admin', label: 'Admin', href: '#/admin', icon: Package },
	{ id: 'gallery', label: 'Gallery', href: '#/gallery', icon: LayoutGrid },
	{ id: 'training', label: 'Training', href: '#/training', icon: GraduationCap },
	{ id: 'forecast', label: 'Forecast', href: '#/forecast', icon: TrendingUp },
	{ id: 'collections', label: 'Sets', href: '#/collections', icon: Boxes },
	{ id: 'api-docs', label: 'API', href: '#/api-docs', icon: FileCode2 },
	{ id: 'models', label: 'Models', href: '#/models', icon: Package }
];

/**
 * The longer name, for places with room for it — the mobile overflow sheet's
 * list rows and every `aria-label`. The rail's own label is the short one;
 * these two must describe the same destination, which is why they live
 * together rather than being retyped at each call site.
 */
export const NAV_FULL_LABELS: Record<NavMode, string> = {
	chat: 'Chat',
	search: 'Search',
	images: 'Images',
	videos: 'Videos',
	'video-pipeline': 'Video Pipeline',
	gallery: 'Gallery',
	admin: 'Administration',
	training: 'Training',
	forecast: 'Forecast',
	collections: 'Collections',
	'api-docs': 'API Reference',
	models: 'Model Browser'
};

/** The destinations this server actually offers, in rail order. */
export function visibleNavItems(): NavItem[] {
	return NAV_ITEMS.filter((i) => (i.show ? i.show() : true));
}
