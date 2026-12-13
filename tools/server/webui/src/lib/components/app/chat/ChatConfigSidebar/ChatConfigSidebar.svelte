<script lang="ts">
	import { PanelRightClose, PanelRightOpen, Settings } from '@lucide/svelte';
	import {
		chatConfigSidebarStore,
		SIDEBAR_MIN_WIDTH,
		SIDEBAR_MAX_WIDTH
	} from '$lib/stores/chat-config-sidebar.svelte';
	import { Button } from '$lib/components/ui/button';
	import * as Tooltip from '$lib/components/ui/tooltip';
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import Separator from '$lib/components/ui/separator/separator.svelte';
	import SidebarSamplingSection from './SidebarSamplingSection.svelte';
	import SidebarModelSection from './SidebarModelSection.svelte';
	import SidebarLoraSection from './SidebarLoraSection.svelte';
	import SidebarSystemPromptSection from './SidebarSystemPromptSection.svelte';
	import SidebarPresetSection from './SidebarPresetSection.svelte';
	import SidebarResourceMonitor from './SidebarResourceMonitor.svelte';
	import SidebarToolsSection from './SidebarToolsSection.svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import { Search, X } from '@lucide/svelte';
	import { setContext } from 'svelte';

	// THE PANEL IS SEARCHABLE. Six collapsible sections is a lot to scan for one
	// setting; the query is shared with every section through context and a
	// section that does not match is not rendered.
	let query = $state('');
	// Sections register whether they matched, so the panel can say when nothing
	// did rather than rendering an empty body.
	let matches = $state(new Set<string>());
	let matchCount = $derived(matches.size);
	setContext('config-search', {
		get query() {
			return query;
		},
		report(id: string, matched: boolean) {
			const next = new Set(matches);
			if (matched) next.add(id);
			else next.delete(id);
			if (next.size !== matches.size) matches = next;
		}
	});

	let isResizing = $state(false);
	let sidebarWidth = $derived(chatConfigSidebarStore.width);
	let collapsed = $derived(chatConfigSidebarStore.collapsed);

	// THE DRAG STAYS HAND-ROLLED. shadcn's sidebar is a fixed-width panel with a
	// rail; this one is resizable and that is the point of it, so the chrome
	// moves to the component library and the pointer maths does not.
	function startResize(e: MouseEvent) {
		e.preventDefault();
		isResizing = true;
		const startX = e.clientX;
		const startWidth = sidebarWidth;

		function onMouseMove(ev: MouseEvent) {
			const delta = startX - ev.clientX;
			chatConfigSidebarStore.width = Math.min(
				SIDEBAR_MAX_WIDTH,
				Math.max(SIDEBAR_MIN_WIDTH, startWidth + delta)
			);
		}

		function onMouseUp() {
			isResizing = false;
			chatConfigSidebarStore.saveWidth(chatConfigSidebarStore.width);
			document.removeEventListener('mousemove', onMouseMove);
			document.removeEventListener('mouseup', onMouseUp);
			document.body.style.cursor = '';
			document.body.style.userSelect = '';
		}

		document.addEventListener('mousemove', onMouseMove);
		document.addEventListener('mouseup', onMouseUp);
		document.body.style.cursor = 'col-resize';
		document.body.style.userSelect = 'none';
	}

	function handleKeydown(e: KeyboardEvent) {
		if ((e.ctrlKey || e.metaKey) && e.key === '.') {
			e.preventDefault();
			chatConfigSidebarStore.toggle();
		}
	}
</script>

<svelte:window onkeydown={handleKeydown} />

<!-- lg, NOT md. At 820px this panel kept its full 288px and squeezed the chat
     column to 464px, truncating the starter chips mid-phrase, while showing
     "No saved presets" and "none" three times. It now stands down until there
     is room for both. -->
<div class="hidden lg:flex">
	{#if collapsed}
		<div
			class="flex h-full w-12 flex-col items-center gap-1 border-l bg-sidebar pt-2"
			data-testid="config-sidebar-rail"
		>
			<Tooltip.Provider delayDuration={300}>
				<Tooltip.Root>
					<Tooltip.Trigger>
						{#snippet child({ props })}
							<Button
								{...props}
								variant="ghost"
								size="icon"
								class="h-8 w-8"
								onclick={() => chatConfigSidebarStore.expand()}
								aria-label="Expand config sidebar (Ctrl+.)"
							>
								<PanelRightClose class="h-4 w-4" />
							</Button>
						{/snippet}
					</Tooltip.Trigger>
					<Tooltip.Content side="left">Configuration (Ctrl+.)</Tooltip.Content>
				</Tooltip.Root>
			</Tooltip.Provider>
		</div>
	{:else}
		<aside
			class="relative flex h-full shrink-0 flex-col border-l bg-sidebar text-sidebar-foreground"
			style="width: {sidebarWidth}px;"
			aria-label="Configuration"
			data-testid="config-sidebar"
		>
			<!-- svelte-ignore a11y_no_static_element_interactions -->
			<div
				class="absolute left-0 top-0 z-10 h-full w-1 cursor-col-resize transition-colors hover:bg-sidebar-ring/40 {isResizing
					? 'bg-sidebar-ring/60'
					: ''}"
				onmousedown={startResize}
				role="separator"
				aria-orientation="vertical"
				aria-label="Resize configuration sidebar"
			></div>

			<header class="flex items-center justify-between px-3 py-2.5">
				<div class="flex items-center gap-2">
					<Settings class="h-4 w-4 text-muted-foreground" />
					<h2 class="text-sm font-semibold tracking-tight">Configuration</h2>
				</div>
				<Button
					variant="ghost"
					size="icon"
					class="h-7 w-7"
					onclick={() => chatConfigSidebarStore.collapse()}
					aria-label="Collapse config sidebar (Ctrl+.)"
				>
					<PanelRightOpen class="h-4 w-4" />
				</Button>
			</header>

			<div class="px-3 pb-2">
				<div class="relative">
					<!-- z-10, because input.svelte carries an inline backdrop-filter and
					     so paints as its own stacking context over this later-DOM
					     sibling. The padding was reserved for an icon nobody saw. -->
					<Search
						class="pointer-events-none absolute left-2.5 top-1/2 z-10 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground"
					/>
				<Input
					bind:value={query}
					placeholder="Search settings"
					aria-label="Search settings"
					data-testid="config-search"
					class="h-8 pl-7 pr-7 text-xs"
				/>
					{#if query}
						<Button
							variant="ghost"
							size="icon"
							class="absolute right-1 top-1/2 h-6 w-6 -translate-y-1/2"
							onclick={() => (query = '')}
							aria-label="Clear search"
						>
							<X class="h-3.5 w-3.5" />
						</Button>
					{/if}
				</div>
			</div>

			<Separator />

			<!-- min-h-0 IS LOAD-BEARING: without it the flex child takes its
			     content's height and the panel grows past the viewport instead of
			     scrolling. -->
			<ScrollArea class="min-h-0 flex-1">
				<div class="flex flex-col gap-3 px-3 py-3">
					<SidebarPresetSection />
					<SidebarModelSection />
					<SidebarToolsSection />
					<SidebarLoraSection />
					<SidebarSamplingSection />
					<SidebarSystemPromptSection />
					<SidebarResourceMonitor />

					<!-- A QUERY THAT MATCHES NOTHING must not leave a blank panel: an
					     empty body under a separator is indistinguishable from a
					     crash. -->
					{#if query && matchCount === 0}
						<p class="px-1 py-6 text-center text-xs text-muted-foreground" data-testid="config-no-match">
							No settings match "{query}"
						</p>
					{/if}
				</div>
			</ScrollArea>
		</aside>
	{/if}
</div>
