<script lang="ts">
	import { copyToClipboard } from '$lib/utils/clipboard';
	import { diffusionModelApiId, diffusionNameHidesExtension } from '$lib/utils/model-names';
	import {
		Copy,
		PanelRightClose,
		PanelRightOpen,
		RefreshCw,
		Loader2,
		X,
		Trash2
	} from '@lucide/svelte';
	import DiffusionModelSelector from './DiffusionModelSelector.svelte';
	import * as AlertDialog from '$lib/components/ui/alert-dialog';
	import { formatFileSize } from '$lib/utils';
	import LoraStack from './LoraStack.svelte';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
	import { onMount } from 'svelte';

	interface Props {
		mode: 'image' | 'video';
		/**
		 * Rendered inside the narrow-viewport drawer (P2-4). Suppresses the two
		 * things that make no sense there: the fixed pixel width (the sheet owns
		 * the width) and the collapse/resize affordances (a drawer is already
		 * dismissible, and there is no adjacent column to give space back to).
		 */
		inDrawer?: boolean;
	}

	let { mode, inDrawer = false }: Props = $props();

	let collapsed = $state(false);

	// Resizable sidebar state
	const SIDEBAR_MIN_WIDTH = 200;
	const SIDEBAR_MAX_WIDTH = 600;
	const SIDEBAR_DEFAULT_WIDTH = 288;
	const STORAGE_KEY = 'diffusion-sidebar-width';

	let sidebarWidth = $state(SIDEBAR_DEFAULT_WIDTH);
	let isResizing = $state(false);

	function loadSavedWidth() {
		try {
			const saved = localStorage.getItem(STORAGE_KEY);
			if (saved) {
				const w = parseInt(saved, 10);
				if (w >= SIDEBAR_MIN_WIDTH && w <= SIDEBAR_MAX_WIDTH) {
					sidebarWidth = w;
				}
			}
		} catch {
			// localStorage unavailable
		}
	}

	function saveSidebarWidth(w: number) {
		try {
			localStorage.setItem(STORAGE_KEY, String(w));
		} catch {
			// localStorage unavailable
		}
	}

	function startResize(e: MouseEvent) {
		e.preventDefault();
		isResizing = true;
		const startX = e.clientX;
		const startWidth = sidebarWidth;

		function onMouseMove(ev: MouseEvent) {
			// Sidebar is on the right, so dragging left increases width
			const delta = startX - ev.clientX;
			const newWidth = Math.min(SIDEBAR_MAX_WIDTH, Math.max(SIDEBAR_MIN_WIDTH, startWidth + delta));
			sidebarWidth = newWidth;
		}

		function onMouseUp() {
			isResizing = false;
			saveSidebarWidth(sidebarWidth);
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

	// Reactive derived state
	let loading = $derived(diffusionModelsStore.loading);
	let modelLoading = $derived(diffusionModelsStore.modelLoading);
	let error = $derived(diffusionModelsStore.error);

	let mainModels = $derived(
		mode === 'image' ? diffusionModelsStore.imageModels : diffusionModelsStore.videoModels
	);
	let loadedModel = $derived(
		mode === 'image' ? diffusionModelsStore.loadedImageModel : diffusionModelsStore.loadedVideoModel
	);
	let vaeModels = $derived(diffusionModelsStore.vaeModels);
	let loraModels = $derived(diffusionModelsStore.loraModels);
	let imageLoraAvailable = $derived(
		diffusionModelsStore.loadedImageCapabilities.lora === true &&
			diffusionModelsStore.compatibleLoras.length > 0
	);
	let controlnetModels = $derived(diffusionModelsStore.controlnetModels);
	let ipAdapterModels = $derived(diffusionModelsStore.ipAdapterModels);
	let loras = $derived(diffusionModelsStore.loras);
	let controlnet = $derived(diffusionModelsStore.controlnet);
	let ipAdapter = $derived(diffusionModelsStore.ipAdapter);

	// ControlNet strength slider state
	let controlnetStrength = $state(1.0);
	let ipAdapterStrength = $state(1.0);

	$effect(() => {
		if (controlnet) {
			controlnetStrength = controlnet.strength;
		}
	});

	$effect(() => {
		if (ipAdapter) {
			ipAdapterStrength = ipAdapter.strength;
		}
	});

	onMount(() => {
		loadSavedWidth();
		diffusionModelsStore.fetchModels();
		diffusionModelsStore.restoreSelections();
	});

	function handleRescan() {
		diffusionModelsStore.rescanModels();
	}

	// ── A MULTI-GIGABYTE LOAD ASKS FIRST (P2-6) ──────────────────────────────
	//
	// Picking a name from a dropdown used to start a 15.7 GB read with no
	// confirmation, no size shown at the moment of the decision, and -- per the
	// design review's D#19 -- roughly two minutes during which the server stops
	// answering HTTP. That is a large, slow, disruptive action behind a control
	// that looks like a preference.
	//
	// The threshold is deliberately high. Confirming a 300 MB VAE would train
	// people to dismiss the dialog without reading it, which is worse than not
	// having one; anything under the threshold still loads on a single click.
	const CONFIRM_ABOVE_BYTES = 8 * 1024 * 1024 * 1024; // 8 GB

	let pendingModel = $state<import('$lib/types').DiffusionModelInfo | null>(null);

	function handleMainModelSelect(model: import('$lib/types').DiffusionModelInfo) {
		if (model.size_bytes > CONFIRM_ABOVE_BYTES) {
			pendingModel = model;
			return;
		}
		diffusionModelsStore.loadModel(model.id);
	}

	function confirmPendingLoad() {
		const m = pendingModel;
		pendingModel = null;
		if (m) diffusionModelsStore.loadModel(m.id);
	}

	function handleMainModelUnload() {
		diffusionModelsStore.unloadModel();
	}

	function handleLoraAdd(path: string, scale: number) {
		diffusionModelsStore.addLora(path, scale);
	}

	function handleLoraRemove(index: number) {
		diffusionModelsStore.removeLora(index);
	}

	function handleLoraScaleChange(index: number, scale: number) {
		diffusionModelsStore.updateLoraScale(index, scale);
	}

	function handleControlnetSelect(model: import('$lib/types').DiffusionModelInfo) {
		diffusionModelsStore.setControlnet(model.path, controlnetStrength);
	}

	function handleControlnetClear() {
		diffusionModelsStore.clearControlnet();
	}

	function handleIpAdapterSelect(model: import('$lib/types').DiffusionModelInfo) {
		diffusionModelsStore.setIpAdapter(model.path, ipAdapterStrength);
	}

	function handleIpAdapterClear() {
		diffusionModelsStore.clearIpAdapter();
	}
</script>

{#if collapsed && !inDrawer}
	<!-- Collapsed thin bar -->
	<div class="flex h-full w-10 flex-col items-center border-l bg-card/50 pt-3">
		<button
			type="button"
			class="rounded p-1.5 text-muted-foreground hover:bg-accent hover:text-accent-foreground"
			onclick={() => (collapsed = false)}
			title="Expand model sidebar"
		>
			<PanelRightClose class="h-4 w-4" />
		</button>
	</div>
{:else}
	<!-- Expanded sidebar with resize handle -->
	<div
		class="relative flex h-full flex-col bg-card/50 {inDrawer
			? 'w-full min-w-0'
			: 'shrink-0 border-l'}"
		style={inDrawer ? '' : `width: ${sidebarWidth}px;`}
		data-testid="diffusion-model-sidebar"
	>
		{#if !inDrawer}
			<!-- Resize handle. Mouse-driven, so it is meaningless on touch anyway. -->
			<!-- svelte-ignore a11y_no_static_element_interactions -->
			<div
				class="absolute top-0 left-0 z-10 h-full w-1 cursor-col-resize hover:bg-primary/30 {isResizing
					? 'bg-primary/40'
					: ''}"
				onmousedown={startResize}
			></div>
		{/if}

		<!-- Header -->
		<div class="flex items-center justify-between border-b px-3 py-2.5">
			<!-- The drawer supplies its own title; only the heading is duplicated. -->
			<h3 class="text-sm font-semibold" class:sr-only={inDrawer}>Models</h3>
			<div class="flex items-center gap-1">
				<button
					type="button"
					class="rounded p-1 text-muted-foreground hover:bg-accent hover:text-accent-foreground disabled:cursor-not-allowed disabled:opacity-50"
					onclick={handleRescan}
					disabled={loading}
					title="Rescan models directory"
				>
					{#if loading}
						<Loader2 class="h-3.5 w-3.5 animate-spin" />
					{:else}
						<RefreshCw class="h-3.5 w-3.5" />
					{/if}
				</button>
				{#if !inDrawer}
					<button
						type="button"
						class="rounded p-1 text-muted-foreground hover:bg-accent hover:text-accent-foreground"
						onclick={() => (collapsed = true)}
						title="Collapse sidebar"
						aria-label="Collapse model sidebar"
					>
						<PanelRightOpen class="h-3.5 w-3.5" />
					</button>
				{/if}
			</div>
		</div>

		<!-- Scrollable content -->
		<div class="flex-1 space-y-4 overflow-x-hidden overflow-y-auto px-3 py-3">
			<!-- Error -->
			{#if error}
				<div
					class="rounded-md border border-destructive/50 bg-destructive/10 px-2 py-1.5 text-xs text-destructive"
				>
					{error}
				</div>
			{/if}

			<!-- Main Model Section -->
			<div class="space-y-1.5">
				<label class="text-xs font-medium text-muted-foreground">
					{mode === 'image' ? 'Image Model' : 'Video Model'}
				</label>
				<DiffusionModelSelector
					models={mainModels}
					selected={loadedModel}
					loading={modelLoading}
					placeholder={mode === 'image' ? 'Select image model...' : 'Select video model...'}
					onSelect={handleMainModelSelect}
					onUnload={handleMainModelUnload}
				/>
				{#if loadedModel}
					<!--
						P3-2. A bare green dot with an architecture string beside it
						says nothing about what is green. The dot now carries its own
						reading, and the words are on the page rather than only in a
						`title` -- the point of the finding is that hover is not a
						place to keep meaning.
					-->
					<div
						class="flex items-center gap-1.5 text-[10px] text-muted-foreground"
						data-testid="model-load-state"
					>
						<span class="h-1.5 w-1.5 shrink-0 rounded-full bg-green-500" aria-hidden="true"></span>
						<span class="shrink-0">Resident</span>
						<span aria-hidden="true">·</span>
						<span class="truncate">{loadedModel.architecture}</span>
						{#if loadedModel.quantization}
							<span class="rounded bg-muted px-1 py-0.5">{loadedModel.quantization}</span>
						{/if}
					</div>
					<!--
						P3-6. Everywhere in this sidebar a model is shown with its
						extension stripped, and the API's `model` field wants the
						filename WITH it -- so copying the string on screen produced a
						request the server could not resolve. The exact id is now on the
						page, in a control that puts it on the clipboard, rather than
						being something a user has to guess by re-adding ".gguf".
					-->
					{#if diffusionNameHidesExtension(loadedModel)}
						<button
							type="button"
							data-testid="copy-model-id"
							class="flex w-full items-center gap-1 rounded px-0.5 py-0.5 text-left text-[10px] text-muted-foreground/80 transition-colors hover:bg-muted hover:text-foreground"
							title="Copy the id the API needs"
							onclick={() =>
								copyToClipboard(
									diffusionModelApiId(loadedModel),
									'Model id copied — this is the value the API needs'
								)}
						>
							<Copy class="h-2.5 w-2.5 shrink-0" aria-hidden="true" />
							<span class="truncate font-mono">{diffusionModelApiId(loadedModel)}</span>
						</button>
					{/if}
				{/if}
			</div>

			<!-- VAE Section -->
			<div class="space-y-1.5">
				<label class="text-xs font-medium text-muted-foreground">VAE</label>
				<p class="text-[10px] leading-snug text-muted-foreground/80">
					Decodes latents into pixels. Taken from the model unless one is chosen here.
				</p>
				<DiffusionModelSelector
					models={vaeModels}
					selected={null}
					placeholder="Auto-detected"
					onSelect={() => {}}
					disabled={vaeModels.length === 0}
				/>
			</div>

			<!-- LoRA Section -->
			{#if mode !== 'image' || imageLoraAvailable}
				<div class="space-y-1.5">
					<label class="text-xs font-medium text-muted-foreground">LoRA</label>
					{#if mode === 'image'}
						<p class="text-[10px] leading-snug text-muted-foreground/80">
							Choose an adapter and strength in the image form. Each generation uses that selection.
						</p>
					{:else}
						<!--
					P3-9. Three "None" dropdowns with no explanation. One line each,
					naming what the thing does and what "None" therefore means, so a
					user can tell "I have not configured this" from "this is broken".
				-->
						<p class="text-[10px] leading-snug text-muted-foreground/80">
							Small weight patches that shift style or subject. None active.
						</p>
						<LoraStack
							{loras}
							availableModels={loraModels}
							onAdd={handleLoraAdd}
							onRemove={handleLoraRemove}
							onScaleChange={handleLoraScaleChange}
							disabled={modelLoading}
						/>
					{/if}
				</div>
			{/if}

			<!-- ControlNet Section -->
			<div class="space-y-1.5">
				<label class="text-xs font-medium text-muted-foreground">ControlNet</label>
				<p class="text-[10px] leading-snug text-muted-foreground/80">
					{controlnetModels.length === 0
						? 'Guides composition from a reference edge or depth map. No ControlNet models are installed.'
						: 'Guides composition from a reference edge or depth map. Optional.'}
				</p>
				{#if controlnet}
					<div class="space-y-1.5 rounded-md border bg-background p-2">
						<div class="flex items-center justify-between">
							<span class="min-w-0 flex-1 truncate text-xs font-medium" title={controlnet.path}>
								{controlnet.name}
							</span>
							<button
								type="button"
								class="shrink-0 rounded p-0.5 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
								onclick={handleControlnetClear}
								title="Remove ControlNet"
							>
								<Trash2 class="h-3.5 w-3.5" />
							</button>
						</div>
						<div class="flex items-center gap-2">
							<span class="text-[10px] text-muted-foreground">Strength</span>
							<input
								type="range"
								min="0"
								max="2"
								step="0.05"
								bind:value={controlnetStrength}
								class="h-1 flex-1 cursor-pointer accent-primary"
							/>
							<span class="w-8 text-right text-[10px] text-muted-foreground tabular-nums">
								{controlnetStrength.toFixed(2)}
							</span>
						</div>
					</div>
				{:else}
					<DiffusionModelSelector
						models={controlnetModels}
						selected={null}
						placeholder="None"
						onSelect={handleControlnetSelect}
						disabled={controlnetModels.length === 0}
					/>
				{/if}
			</div>

			<!-- IP-Adapter Section -->
			<div class="space-y-1.5">
				<label class="text-xs font-medium text-muted-foreground">IP-Adapter</label>
				<p class="text-[10px] leading-snug text-muted-foreground/80">
					{ipAdapterModels.length === 0
						? 'Carries style from a reference image instead of from words. No IP-Adapter models are installed.'
						: 'Carries style from a reference image instead of from words. Optional.'}
				</p>
				{#if ipAdapter}
					<div class="space-y-1.5 rounded-md border bg-background p-2">
						<div class="flex items-center justify-between">
							<span class="min-w-0 flex-1 truncate text-xs font-medium" title={ipAdapter.path}>
								{ipAdapter.name}
							</span>
							<button
								type="button"
								class="shrink-0 rounded p-0.5 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
								onclick={handleIpAdapterClear}
								title="Remove IP-Adapter"
							>
								<Trash2 class="h-3.5 w-3.5" />
							</button>
						</div>
						<div class="flex items-center gap-2">
							<span class="text-[10px] text-muted-foreground">Scale</span>
							<input
								type="range"
								min="0"
								max="2"
								step="0.05"
								bind:value={ipAdapterStrength}
								class="h-1 flex-1 cursor-pointer accent-primary"
							/>
							<span class="w-8 text-right text-[10px] text-muted-foreground tabular-nums">
								{ipAdapterStrength.toFixed(2)}
							</span>
						</div>
					</div>
				{:else}
					<DiffusionModelSelector
						models={ipAdapterModels}
						selected={null}
						placeholder="None"
						onSelect={handleIpAdapterSelect}
						disabled={ipAdapterModels.length === 0}
					/>
				{/if}
			</div>
		</div>
	</div>
{/if}

<!-- P2-6: the size, and what the load costs, BEFORE the load starts. -->
<AlertDialog.Root
	open={pendingModel !== null}
	onOpenChange={(o) => {
		if (!o) pendingModel = null;
	}}
>
	<AlertDialog.Content data-testid="large-model-confirm">
		<AlertDialog.Header>
			<AlertDialog.Title
				>Load a {formatFileSize(pendingModel?.size_bytes ?? 0)} model?</AlertDialog.Title
			>
			<AlertDialog.Description>
				<span class="block font-mono text-xs break-all" data-testid="large-model-name">
					{pendingModel?.path.split('/').pop() ?? pendingModel?.id}
				</span>
				<span class="mt-2 block">
					Reading
					<strong data-testid="large-model-size"
						>{formatFileSize(pendingModel?.size_bytes ?? 0)}</strong
					>
					from disk takes a while, and this server answers no other request while a model is loading.
					Any model currently loaded in this pipeline is replaced.
				</span>
			</AlertDialog.Description>
		</AlertDialog.Header>
		<AlertDialog.Footer>
			<AlertDialog.Cancel>Cancel</AlertDialog.Cancel>
			<AlertDialog.Action onclick={confirmPendingLoad} data-testid="large-model-confirm-load">
				Load it
			</AlertDialog.Action>
		</AlertDialog.Footer>
	</AlertDialog.Content>
</AlertDialog.Root>
