<script lang="ts">
	import { ChevronDown } from '@lucide/svelte';
	import type { Component, Snippet } from 'svelte';
	import * as Collapsible from '$lib/components/ui/collapsible';
	import { getContext } from 'svelte';

	/**
	 * ONE SHAPE FOR EVERY CONFIG SECTION.
	 *
	 * The six sections each drew their own heading, their own spacing and their
	 * own idea of a label, so the panel read as six panels. This is the group
	 * chrome, once: a titled, collapsible block with the same type scale and the
	 * same padding, so the sections differ only where they mean to.
	 *
	 * Open state lives in localStorage per section, because a config panel the
	 * user has arranged should still be arranged after a reload.
	 */
	interface Props {
		title: string;
		icon?: Component;
		/** Stable key for remembering whether this section is open. */
		id: string;
		/** Sections that are not the common case start closed. */
		defaultOpen?: boolean;
		/** A short status shown on the header row, right aligned. */
		badge?: string;
		/** Extra words the panel search should match this section on. */
		keywords?: string;
		children: Snippet;
	}

	let { title, icon: Icon, id, defaultOpen = true, badge, keywords = '', children }: Props = $props();

	// THE PANEL IS SEARCHABLE. A section that does not match the query is not
	// rendered at all, so the panel shortens to the answer rather than making
	// someone scan a full-length list with two things highlighted.
	const search = getContext<{
		get query(): string;
		report?: (id: string, matched: boolean) => void;
	}>('config-search');
	let query = $derived((search?.query ?? '').trim().toLowerCase());
	let matches = $derived(
		query.length === 0 || `${title} ${keywords}`.toLowerCase().includes(query)
	);

	$effect(() => {
		search?.report?.(id, matches);
	});

	const KEY = `llama.config-section.${id}`;

	let open = $state(read());

	function read(): boolean {
		if (typeof localStorage === 'undefined') return defaultOpen;
		try {
			const saved = localStorage.getItem(KEY);
			return saved === null ? defaultOpen : saved === '1';
		} catch {
			return defaultOpen;
		}
	}

	function onOpenChange(next: boolean) {
		open = next;
		try {
			localStorage.setItem(KEY, next ? '1' : '0');
		} catch {
			// A browser that refuses storage still gets a working panel.
		}
	}
</script>

{#if matches}
<Collapsible.Root
	open={query ? true : open}
	{onOpenChange}
	data-testid="config-section-{id}"
>
	<Collapsible.Trigger
		class="group flex w-full items-center gap-1.5 rounded-md py-1 pl-0 pr-1 text-left transition-colors hover:bg-sidebar-accent/60"
	>
		<ChevronDown
			class="h-3.5 w-3.5 shrink-0 text-muted-foreground transition-transform duration-200 {open
				? ''
				: '-rotate-90'}"
		/>
		{#if Icon}
			<Icon class="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
		{/if}
		<span class="flex-1 truncate text-xs font-medium uppercase tracking-wide text-muted-foreground">
			{title}
		</span>
		{#if badge}
			<span class="truncate text-[10px] text-muted-foreground/70">{badge}</span>
		{/if}
	</Collapsible.Trigger>

	<Collapsible.Content>
		<!-- THE CONTENT SHARES THE TITLE'S LEFT EDGE. The chevron and icon sit in
		     a fixed 22px gutter, so every section's controls line up with its
		     label instead of starting 44px to its left. -->
		<div class="space-y-2 pb-1 pl-[1.375rem] pr-1 pt-2">
			{@render children()}
		</div>
	</Collapsible.Content>
</Collapsible.Root>
{/if}
