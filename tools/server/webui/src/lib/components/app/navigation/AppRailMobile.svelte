<script lang="ts">
	import { MoreHorizontal, Settings, Sun, Moon } from '@lucide/svelte';
	import { mode, toggleMode } from 'mode-watcher';
	import * as Sheet from '$lib/components/ui/sheet';
	// P3-1: the same list the desktop rail renders. It used to be a second
	// hand-maintained copy, which is a divergence waiting to happen -- a surface
	// reachable on one form factor and not the other, with nothing to catch it.
	import { NAV_FULL_LABELS, visibleNavItems, type NavMode } from '$lib/utils/nav-items';

	interface Props {
		currentMode?: NavMode;
		onOpenSettings?: () => void;
	}

	let { currentMode = 'chat', onOpenSettings }: Props = $props();

	let visibleItems = $derived(visibleNavItems());
	// Show the first 4 primary items inline; the rest live behind "More".
	let primaryItems = $derived(visibleItems.slice(0, 4));
	let overflowItems = $derived(visibleItems.slice(4));
	let overflowActive = $derived(overflowItems.some((item) => item.id === currentMode));

	let moreOpen = $state(false);
</script>

<nav
	aria-label="Primary"
	class="fixed inset-x-0 bottom-0 z-50 flex h-14 items-center justify-around border-t border-sidebar-border bg-sidebar pb-[env(safe-area-inset-bottom)] md:hidden"
>
	{#each primaryItems as item (item.id)}
		{@const active = item.id === currentMode}
		<a
			href={item.href}
			aria-label={NAV_FULL_LABELS[item.id]}
			aria-current={active ? 'page' : undefined}
			class="relative flex flex-1 flex-col items-center justify-center gap-0.5 text-[10px] transition-colors duration-150
				{active ? 'text-sidebar-primary' : 'text-sidebar-foreground/60'}"
		>
			{#if active}
				<span
					class="absolute inset-x-4 top-0 h-0.5 rounded-b-full bg-sidebar-primary"
					aria-hidden="true"
				></span>
			{/if}
			<item.icon class="h-5 w-5" />
			<span>{item.label}</span>
		</a>
	{/each}

	{#if overflowItems.length > 0 || onOpenSettings}
		<Sheet.Root bind:open={moreOpen}>
			<Sheet.Trigger
				class="relative flex flex-1 flex-col items-center justify-center gap-0.5 text-[10px] transition-colors duration-150 {overflowActive
					? 'text-sidebar-primary'
					: 'text-sidebar-foreground/60'}"
				aria-label={overflowActive
					? `More, current workspace: ${NAV_FULL_LABELS[currentMode]}`
					: 'More'}
			>
				<MoreHorizontal class="h-5 w-5" />
				<span>{overflowActive ? NAV_FULL_LABELS[currentMode] : 'More'}</span>
			</Sheet.Trigger>
			<Sheet.Content side="bottom" class="z-[99999]">
				<Sheet.Header>
					<Sheet.Title>More</Sheet.Title>
					<Sheet.Description class="sr-only">Additional navigation destinations</Sheet.Description>
				</Sheet.Header>
				<div class="grid grid-cols-3 gap-3 p-4">
					{#each overflowItems as item (item.id)}
						{@const active = item.id === currentMode}
						<a
							href={item.href}
							aria-label={NAV_FULL_LABELS[item.id]}
							aria-current={active ? 'page' : undefined}
							onclick={() => (moreOpen = false)}
							class="flex flex-col items-center justify-center gap-1 rounded-lg p-3 text-xs transition-colors duration-150
								{active
								? 'bg-sidebar-accent text-sidebar-primary'
								: 'text-sidebar-foreground/80 hover:bg-sidebar-accent'}"
						>
							<item.icon class="h-5 w-5" />
							<span>{NAV_FULL_LABELS[item.id]}</span>
						</a>
					{/each}
					<button
						type="button"
						aria-label="Toggle theme"
						onclick={() => toggleMode()}
						class="flex flex-col items-center justify-center gap-1 rounded-lg p-3 text-xs hover:bg-sidebar-accent"
					>
						{#if mode.current === 'dark'}<Sun class="h-5 w-5" />{:else}<Moon class="h-5 w-5" />{/if}
						<span>Theme</span>
					</button>
					{#if onOpenSettings}
						<button
							type="button"
							onclick={() => {
								moreOpen = false;
								onOpenSettings?.();
							}}
							class="flex flex-col items-center justify-center gap-1 rounded-lg p-3 text-xs hover:bg-sidebar-accent"
						>
							<Settings class="h-5 w-5" /><span>Settings</span>
						</button>
					{/if}
				</div>
			</Sheet.Content>
		</Sheet.Root>
	{/if}
</nav>
