<script lang="ts">
	import { Settings, Sun, Moon, Flame } from '@lucide/svelte';
	import { mode, toggleMode } from 'mode-watcher';
	import * as Tooltip from '$lib/components/ui/tooltip';
	import {
		NAV_FULL_LABELS,
		visibleNavItems,
		type NavItem,
		type NavMode
	} from '$lib/utils/nav-items';

	interface Props {
		currentMode?: NavMode;
		onOpenSettings?: () => void;
	}

	let { currentMode = 'chat', onOpenSettings }: Props = $props();

	let visibleItems = $derived(visibleNavItems());
</script>

<!--
	P3-1 — THE LABEL IS PART OF THE PAGE, NOT PART OF THE HOVER.

	Both reviews flagged this rail as icon-only. The accessible names were
	already right (`aria-label` on every anchor), so a screen reader was never
	lost; a sighted user on a touch device was, because a tooltip needs a hover
	and a phone has none. The label is now rendered text under each icon, always,
	and the tooltip carries the LONGER name where the rail's short one had to be
	abbreviated to fit — so hovering still tells you something rather than
	repeating what is already on screen.

	Eight destinations at 20px of type each still clear the fold on a 640px-tall
	viewport, and the nav zone scrolls if a ninth ever arrives.
-->
{#snippet railLink(item: NavItem)}
	{@const active = item.id === currentMode}
	<!-- ONE ACTIVE AFFORDANCE, NOT TWO. There used to be an edge bar at left:0 as
	     well as the accent pill; the bar was clipped in half by the rail's own
	     edge and its square-left, round-right shape matched nothing else. The
	     pill plus the primary icon colour already say which mode you are in. -->
	<div class="relative flex w-full items-center justify-center">
		<Tooltip.Root>
			<Tooltip.Trigger>
				{#snippet child({ props })}
					<a
						{...props}
						href={item.href}
						aria-label={NAV_FULL_LABELS[item.id]}
						aria-current={active ? 'page' : undefined}
						data-active={active ? 'true' : undefined}
						class="flex h-auto w-[60px] flex-col items-center justify-center gap-0.5 rounded-lg py-1.5 transition-colors duration-150 outline-none focus-visible:ring-2 focus-visible:ring-sidebar-ring focus-visible:ring-offset-2 focus-visible:ring-offset-sidebar
							{active
							? 'bg-sidebar-accent text-sidebar-primary'
							: 'text-sidebar-foreground/60 hover:bg-sidebar-accent hover:text-sidebar-accent-foreground'}"
					>
						<item.icon class="h-5 w-5 shrink-0" />
						<span class="text-[10px] leading-tight font-medium" data-testid="rail-label">
							{item.label}
						</span>
					</a>
				{/snippet}
			</Tooltip.Trigger>
			<Tooltip.Content side="right">{NAV_FULL_LABELS[item.id]}</Tooltip.Content>
		</Tooltip.Root>
	</div>
{/snippet}

<nav
	aria-label="Primary"
	class="flex h-full w-[68px] shrink-0 flex-col items-center border-r border-sidebar-border bg-sidebar pt-2 pb-2"
>
	<!-- Brand zone -->
	<a
		href="#/"
		aria-label="Home"
		class="mb-2 flex h-8 w-8 items-center justify-center rounded-lg text-sidebar-primary transition-colors duration-150 outline-none hover:bg-sidebar-accent focus-visible:ring-2 focus-visible:ring-sidebar-ring focus-visible:ring-offset-2 focus-visible:ring-offset-sidebar"
	>
		<Flame class="h-5 w-5" />
	</a>
	<div class="my-1 h-px w-8 bg-sidebar-border" aria-hidden="true"></div>

	<!-- Nav zone -->
	<div class="flex min-h-0 w-full flex-1 flex-col items-center gap-1 overflow-y-auto py-1">
		{#each visibleItems as item (item.id)}
			{@render railLink(item)}
		{/each}
	</div>

	<!-- Footer zone -->
	<div class="mt-auto flex w-full flex-col items-center gap-1">
		<div class="my-1 h-px w-8 bg-sidebar-border" aria-hidden="true"></div>
		<Tooltip.Root>
			<Tooltip.Trigger>
				{#snippet child({ props })}
					<button
						{...props}
						type="button"
						aria-label="Toggle theme"
						onclick={() => toggleMode()}
						class="flex h-auto w-[60px] flex-col items-center justify-center gap-0.5 rounded-lg py-1.5 text-sidebar-foreground/60 transition-colors duration-150 outline-none hover:bg-sidebar-accent hover:text-sidebar-accent-foreground focus-visible:ring-2 focus-visible:ring-sidebar-ring focus-visible:ring-offset-2 focus-visible:ring-offset-sidebar"
					>
						{#if mode.current === 'dark'}
							<Sun class="h-5 w-5 shrink-0" />
						{:else}
							<Moon class="h-5 w-5 shrink-0" />
						{/if}
						<span class="text-[10px] leading-tight font-medium" data-testid="rail-label">
							Theme
						</span>
					</button>
				{/snippet}
			</Tooltip.Trigger>
			<Tooltip.Content side="right">Toggle theme</Tooltip.Content>
		</Tooltip.Root>
		<Tooltip.Root>
			<Tooltip.Trigger>
				{#snippet child({ props })}
					<button
						{...props}
						type="button"
						aria-label="Settings"
						onclick={() => onOpenSettings?.()}
						class="flex h-auto w-[60px] flex-col items-center justify-center gap-0.5 rounded-lg py-1.5 text-sidebar-foreground/60 transition-colors duration-150 outline-none hover:bg-sidebar-accent hover:text-sidebar-accent-foreground focus-visible:ring-2 focus-visible:ring-sidebar-ring focus-visible:ring-offset-2 focus-visible:ring-offset-sidebar"
					>
						<Settings class="h-5 w-5 shrink-0" />
						<span class="text-[10px] leading-tight font-medium" data-testid="rail-label">
							Settings
						</span>
					</button>
				{/snippet}
			</Tooltip.Trigger>
			<Tooltip.Content side="right">Settings</Tooltip.Content>
		</Tooltip.Root>
	</div>
</nav>
