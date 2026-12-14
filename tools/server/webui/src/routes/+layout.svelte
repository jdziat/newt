<script lang="ts">
	import '../app.css';
	import { asset } from '$app/paths';
	const base = asset('').replace(/\/$/, '');
	import { page } from '$app/state';
	import { untrack } from 'svelte';
	import { ChatSidebar, DialogConversationTitleUpdate } from '$lib/components/app';
	import ImageSidebar from '$lib/components/app/image/ImageSidebar/ImageSidebar.svelte';
	import VideoSidebar from '$lib/components/app/video/VideoSidebar/VideoSidebar.svelte';
	import ModelBrowserSidebar from '$lib/components/app/models/ModelBrowser/ModelBrowserSidebar.svelte';
	import ForecastSidebar from '$lib/components/app/forecast/ForecastSidebar/ForecastSidebar.svelte';
	import CollectionsSidebar from '$lib/components/app/collections/CollectionsSidebar/CollectionsSidebar.svelte';
	import VideoPipelineSidebar from '$lib/components/app/video-pipeline/VideoPipelineSidebar.svelte';
	import VideoPipelineConfigSidebar from '$lib/components/app/video-pipeline/VideoPipelineConfigSidebar.svelte';
	import { isLoading } from '$lib/stores/chat.svelte';
	import { conversationsStore, activeMessages } from '$lib/stores/conversations.svelte';
	import * as Sidebar from '$lib/components/ui/sidebar/index.js';
	import * as Tooltip from '$lib/components/ui/tooltip';
	import { isRouterMode, serverStore } from '$lib/stores/server.svelte';
	import { config, settingsStore } from '$lib/stores/settings.svelte';
	import { ModeWatcher } from 'mode-watcher';
	import { Toaster } from 'svelte-sonner';
	import { goto } from '$app/navigation';
	import { modelsStore } from '$lib/stores/models.svelte';
	import { TOOLTIP_DELAY_DURATION } from '$lib/constants/tooltip-config';
	import { IsMobile } from '$lib/hooks/is-mobile.svelte';
	import GenerationActivityBar from '$lib/components/app/generation/GenerationActivityBar.svelte';
	import AppRail from '$lib/components/app/navigation/AppRail.svelte';
	import AppRailMobile from '$lib/components/app/navigation/AppRailMobile.svelte';
	import { DialogChatSettings } from '$lib/components/app';
	import {
		modeSidebarStore,
		MODE_SIDEBAR_MIN_WIDTH,
		MODE_SIDEBAR_MAX_WIDTH
	} from '$lib/stores/mode-sidebar.svelte';

	// P3-1 widened the rail from 52 to 68 so every icon carries a text label.
	const RAIL_WIDTH = 68;

	let { children } = $props();

	let isChatRoute = $derived(page.route.id === '/chat/[id]');
	let isHomeRoute = $derived(page.route.id === '/');
	let isImageRoute = $derived(page.route.id === '/images');
	let isVideoRoute = $derived(page.route.id === '/videos');
	let isGalleryRoute = $derived(page.route.id === '/gallery');
	let isAdminRoute = $derived(page.route.id === '/admin');
	let isModelsRoute = $derived(page.route.id === '/models');
	let isTrainingRoute = $derived(
		page.route.id === '/training' ||
			page.route.id === '/training/analysis' ||
			page.route.id === '/training/images'
	);
	let isForecastRoute = $derived(page.route.id === '/forecast');
	let isCollectionsRoute = $derived(page.route.id === '/collections');
	let isVideoPipelineRoute = $derived(page.route.id === '/video-pipeline');
	// Routes whose main-content workbench renders its own top-left header — a
	// floating sidebar-open trigger would collide with it (see the trigger block).
	let workbenchOwnsHeader = $derived(
		isForecastRoute ||
		isCollectionsRoute ||
			isVideoPipelineRoute ||
			isImageRoute ||
			isVideoRoute ||
			isGalleryRoute ||
			isAdminRoute ||
			isModelsRoute ||
			isTrainingRoute
	);

	let isApiDocsRoute = $derived(page.route.id === '/api-docs');
	let currentMode = $derived<
		| 'chat'
		| 'images'
		| 'videos'
		| 'gallery'
		| 'admin'
		| 'models'
		| 'training'
		| 'forecast'
		| 'collections'
		| 'video-pipeline'
		| 'api-docs'
	>(
		isAdminRoute ? 'admin' : isImageRoute
			? 'images'
			: isVideoRoute
				? 'videos'
				: isGalleryRoute
					? 'gallery'
					: isModelsRoute
						? 'models'
						: isTrainingRoute
							? 'training'
							: isForecastRoute
								? 'forecast'
				: isCollectionsRoute
					? 'collections'
					: isVideoPipelineRoute
						? 'video-pipeline'
									: isApiDocsRoute
										? 'api-docs'
										: 'chat'
	);
	let isNewChatMode = $derived(page.url.searchParams.get('new_chat') === 'true');
	let showSidebarByDefault = $derived(activeMessages().length > 0 || isLoading());
	let alwaysShowSidebarOnDesktop = $derived(config().alwaysShowSidebarOnDesktop);
	let autoShowSidebarOnNewChat = $derived(config().autoShowSidebarOnNewChat);
	let isMobile = new IsMobile();
	let isDesktop = $derived(!isMobile.current);
	let sidebarOpen = $state(false);
	let innerHeight = $state<number | undefined>();
	let settingsDialogOpen = $state(false);

	// Effective mode-sidebar width — collapsed forces 0 so the column disappears
	// while the rail + main content fill the space.
	let effectiveSidebarWidth = $derived(modeSidebarStore.collapsed ? 0 : modeSidebarStore.width);

	// ── Resizable mode sidebar (right-edge drag handle) ─────────────────────────
	let isResizing = $state(false);

	function startResize(e: MouseEvent) {
		e.preventDefault();
		isResizing = true;
		const startX = e.clientX;
		const startWidth = modeSidebarStore.width;

		function onMouseMove(ev: MouseEvent) {
			const delta = ev.clientX - startX; // right-edge handle → grow with cursor
			modeSidebarStore.width = Math.min(
				MODE_SIDEBAR_MAX_WIDTH,
				Math.max(MODE_SIDEBAR_MIN_WIDTH, startWidth + delta)
			);
		}

		function onMouseUp() {
			isResizing = false;
			modeSidebarStore.saveWidth(modeSidebarStore.width);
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

	function handleResizeKeydown(e: KeyboardEvent) {
		if (e.key === 'ArrowLeft') {
			e.preventDefault();
			modeSidebarStore.saveWidth(modeSidebarStore.width - 16);
		} else if (e.key === 'ArrowRight') {
			e.preventDefault();
			modeSidebarStore.saveWidth(modeSidebarStore.width + 16);
		}
	}
	let chatSidebar:
		| { activateSearchMode?: () => void; editActiveConversation?: () => void }
		| undefined = $state();

	// Conversation title update dialog state
	let titleUpdateDialogOpen = $state(false);
	let titleUpdateCurrentTitle = $state('');
	let titleUpdateNewTitle = $state('');
	let titleUpdateResolve: ((value: boolean) => void) | null = null;

	// Global keyboard shortcuts
	function handleKeydown(event: KeyboardEvent) {
		const isCtrlOrCmd = event.ctrlKey || event.metaKey;

		if (isCtrlOrCmd && event.key === 'k') {
			event.preventDefault();
			if (chatSidebar?.activateSearchMode) {
				chatSidebar.activateSearchMode();
				sidebarOpen = true;
			}
		}

		if (isCtrlOrCmd && event.shiftKey && event.key === 'O') {
			event.preventDefault();
			goto('?new_chat=true#/');
		}

		if (event.shiftKey && isCtrlOrCmd && event.key === 'E') {
			event.preventDefault();

			if (chatSidebar?.editActiveConversation) {
				chatSidebar.editActiveConversation();
			}
		}
	}

	function handleTitleUpdateCancel() {
		titleUpdateDialogOpen = false;
		if (titleUpdateResolve) {
			titleUpdateResolve(false);
			titleUpdateResolve = null;
		}
	}

	function handleTitleUpdateConfirm() {
		titleUpdateDialogOpen = false;
		if (titleUpdateResolve) {
			titleUpdateResolve(true);
			titleUpdateResolve = null;
		}
	}

	$effect(() => {
		if (alwaysShowSidebarOnDesktop && isDesktop) {
			sidebarOpen = true;
			return;
		}

		if (isHomeRoute && !isNewChatMode) {
			// Auto-collapse sidebar when navigating to home route (but not in new chat mode)
			sidebarOpen = false;
		} else if (isHomeRoute && isNewChatMode) {
			// Keep sidebar open in new chat mode
			sidebarOpen = true;
		} else if (isChatRoute) {
			// On chat routes, only auto-show sidebar if setting is enabled
			if (autoShowSidebarOnNewChat) {
				sidebarOpen = true;
			}
			// If setting is disabled, don't change sidebar state - let user control it manually
		} else if (isVideoPipelineRoute) {
			// A pipeline's saved-workflow history is the left workbench panel.
			// Open it on entry just like chat opens its conversation history; the
			// shared trigger still lets the user collapse and reopen it.
			sidebarOpen = true;
		} else {
			// Other routes follow default behavior
			sidebarOpen = showSidebarByDefault;
		}
	});

	// Initialize server properties on app load (run once)
	$effect(() => {
		// Only fetch if we don't already have props
		if (!serverStore.props) {
			untrack(() => {
				serverStore.fetch();
			});
		}
	});

	// Sync settings when server props are loaded
	$effect(() => {
		const serverProps = serverStore.props;

		if (serverProps) {
			settingsStore.syncWithServerDefaults();
		}
	});

	// Fetch router models when in router mode (for status and modalities)
	// Wait for models to be loaded first, run only once
	let routerModelsFetched = false;

	$effect(() => {
		const isRouter = isRouterMode();
		const modelsCount = modelsStore.models.length;

		// Only fetch router models once when we have models loaded and in router mode
		if (isRouter && modelsCount > 0 && !routerModelsFetched) {
			routerModelsFetched = true;
			untrack(() => {
				modelsStore.fetchRouterModels();
			});
		}
	});

	// Monitor API key changes and redirect to error page if removed or changed when required
	$effect(() => {
		const apiKey = config().apiKey;

		if (
			(page.route.id === '/' || page.route.id === '/chat/[id]') &&
			page.status !== 401 &&
			page.status !== 403
		) {
			const headers: Record<string, string> = {
				'Content-Type': 'application/json'
			};

			if (apiKey && apiKey.trim() !== '') {
				headers.Authorization = `Bearer ${apiKey.trim()}`;
			}

			fetch(`${base}/props`, { headers })
				.then((response) => {
					if (response.status === 401 || response.status === 403) {
						window.location.reload();
					}
				})
				.catch((e) => {
					console.error('Error checking API key:', e);
				});
		}
	});

	// Set up title update confirmation callback
	$effect(() => {
		conversationsStore.setTitleUpdateConfirmationCallback(
			async (currentTitle: string, newTitle: string) => {
				return new Promise<boolean>((resolve) => {
					titleUpdateCurrentTitle = currentTitle;
					titleUpdateNewTitle = newTitle;
					titleUpdateResolve = resolve;
					titleUpdateDialogOpen = true;
				});
			}
		);
	});
	// Every useful mode sidebar must remain reopenable. Gallery has no sidebar.
	let showSidebarTrigger = $derived(!(alwaysShowSidebarOnDesktop && isDesktop) && !isGalleryRoute);
</script>

<Tooltip.Provider delayDuration={TOOLTIP_DELAY_DURATION}>
	<ModeWatcher />

	<Toaster richColors />

	<DialogConversationTitleUpdate
		bind:open={titleUpdateDialogOpen}
		currentTitle={titleUpdateCurrentTitle}
		newTitle={titleUpdateNewTitle}
		onConfirm={handleTitleUpdateConfirm}
		onCancel={handleTitleUpdateCancel}
	/>

	<DialogChatSettings
		open={settingsDialogOpen}
		onOpenChange={(open) => (settingsDialogOpen = open)}
	/>

	<!-- Drive --sidebar-width from the resize store on the PROVIDER itself: the
	     shadcn provider hardcodes `--sidebar-width: 18rem` on its own root and only
	     honors a value passed via its `style` prop (which it appends last), so
	     setting it on an inner <div> is shadowed and the store width never applies. -->
	<Sidebar.Provider bind:open={sidebarOpen} style="--sidebar-width: {effectiveSidebarWidth}px">
		<!--
			`data-app-shell` is the hook the generation activity bar's height
			reservation keys off (see `[data-app-shell]` in app.css). The bar is
			fixed across the bottom edge of the viewport, so without this the rail's
			Settings button, the chat composer and every workbench footer are drawn
			underneath it and cannot be clicked. The shell is `border-box`, so the
			padding takes the strip off the CONTENT height -- the rail's `h-full`
			and the inset both shrink by it, and by zero when the bar is gone.
		-->
		<div
			data-app-shell
			class="flex h-screen w-full"
			style:height="{innerHeight}px"
			style:--sidebar-width="{effectiveSidebarWidth}px"
			data-resizing={isResizing ? 'true' : undefined}
		>
			<!-- Column 1: persistent icon rail (desktop only) -->
			{#if isDesktop}
				<AppRail {currentMode} onOpenSettings={() => (settingsDialogOpen = true)} />
			{/if}

			<!-- Column 2: per-mode sidebar (fixed container offset past the rail) -->
			<Sidebar.Root class="h-full md:left-[68px]">
				{#if currentMode === 'images'}
					<ImageSidebar />
				{:else if currentMode === 'videos'}
					<VideoSidebar />
				{:else if currentMode === 'models'}
					<ModelBrowserSidebar />
				{:else if currentMode === 'forecast'}
					<ForecastSidebar />
				{:else if currentMode === 'collections'}
					<CollectionsSidebar />
				{:else if currentMode === 'video-pipeline'}
					<VideoPipelineSidebar />
				{:else if currentMode === 'gallery' || currentMode === 'admin'}
					<!--
						Deliberately empty. The Gallery IS the browse surface; a second
						history list beside it would be the same rows twice, and the
						detail panel it opens already occupies the right-hand column.
					-->
				{:else}
					<ChatSidebar bind:this={chatSidebar} />
				{/if}
			</Sidebar.Root>

			<!-- Right-edge drag handle (desktop, only when the sidebar is visible) -->
			{#if isDesktop && sidebarOpen && !modeSidebarStore.collapsed}
				<div
					class="fixed top-0 bottom-[var(--activity-bar-height)] z-[950] hidden w-1 cursor-col-resize md:block {isResizing
						? 'bg-primary/40'
						: 'hover:bg-primary/30'}"
					style="left: calc({RAIL_WIDTH}px + var(--sidebar-width));"
					onmousedown={startResize}
					ondblclick={() => modeSidebarStore.reset()}
					onkeydown={handleResizeKeydown}
					role="separator"
					aria-orientation="vertical"
					aria-label="Resize sidebar"
					tabindex="0"
				></div>
			{/if}

			<!-- Chat keeps its overlay control. Workbench controls live above the
			     scrolling content so they cannot cover form fields after scrolling. -->
			{#if showSidebarTrigger && !workbenchOwnsHeader}
				<Sidebar.Trigger
					class="transition-left absolute left-0 z-[900] h-8 w-8 duration-200 ease-linear {sidebarOpen
						? 'md:left-[calc(68px+var(--sidebar-width))]'
						: 'md:left-[68px]'}"
					style="translate: 1rem 1rem;"
				/>
			{/if}

			<Sidebar.Inset class="flex flex-1 flex-col overflow-hidden {isDesktop ? '' : 'pb-14'}">
				{#if showSidebarTrigger && workbenchOwnsHeader}
					<div
						class="flex h-12 shrink-0 items-center border-b bg-background px-4"
						data-testid="workspace-sidebar-toolbar"
					>
						<Sidebar.Trigger />
					</div>
				{/if}
				<div class="min-h-0 flex-1 overflow-hidden" data-testid="workspace-content">
					{@render children?.()}
				</div>
			</Sidebar.Inset>
			{#if currentMode === 'video-pipeline'}<VideoPipelineConfigSidebar />{/if}
		</div>
	</Sidebar.Provider>

	<!-- Mobile bottom navigation bar (replaces the rail on small screens) -->
	{#if !isDesktop}
		<AppRailMobile {currentMode} onOpenSettings={() => (settingsDialogOpen = true)} />
	{/if}

	<!-- Generation activity bar (persistent across all pages) -->
	<GenerationActivityBar />
</Tooltip.Provider>

<svelte:window onkeydown={handleKeydown} bind:innerHeight />

<style>
	/* Track the cursor 1:1 while dragging — kill the sidebar's width transition. */
	:global([data-resizing='true'] [data-slot='sidebar-gap']),
	:global([data-resizing='true'] [data-slot='sidebar-container']) {
		transition: none !important;
	}
</style>
