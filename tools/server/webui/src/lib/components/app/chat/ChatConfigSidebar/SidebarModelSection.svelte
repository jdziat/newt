<script lang="ts">
	import { Loader2 } from '@lucide/svelte';
	import { modelsStore, modelOptions, selectedModelId } from '$lib/stores/models.svelte';
	import { isRouterMode } from '$lib/stores/server.svelte';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
	import { onMount } from 'svelte';
	import { Boxes } from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import { Badge } from '$lib/components/ui/badge';
	import { Label } from '$lib/components/ui/label';
	import * as Tooltip from '$lib/components/ui/tooltip';
	import * as Select from '$lib/components/ui/select';
	import ConfigSection from './ConfigSection.svelte';

	let options = $derived(modelOptions());
	let selectedLabel = $derived(
		options.find((o) => o.id === selectedId)?.label ??
			options.find((o) => o.id === selectedId)?.model ??
			'Select a model'
	);

	function chooseModelId(id: string) {
		handleModelChange({ currentTarget: { value: id } } as unknown as Event);
	}
	let selectedId = $derived(selectedModelId());
	let isRouter = $derived(isRouterMode());
	let loading = $derived(modelsStore.loading);

	let selectedModel = $derived(
		options.find((m) => m.id === selectedId) ?? options[0] ?? null
	);

	function handleModelChange(e: Event) {
		const id = (e.currentTarget as HTMLSelectElement).value;
		if (id) {
			modelsStore.selectModelById(id);
		}
	}
	// The router's default model: what a request that names none gets, and
	// what a fresh session selects. Set from here so the operator never has
	// to edit a file on the host.
	let defaultName = $derived(modelsStore.defaultModelName);
	let isDefault = $derived(!!selectedModel && selectedModel.model === defaultName);
	let defaultError = $state<string | null>(null);
	let settingDefault = $state(false);
	async function makeDefault() {
		if (!selectedModel || settingDefault) return;
		settingDefault = true;
		defaultError = null;
		try {
			await modelsStore.setDefaultModel(selectedModel.model);
		} catch (error) {
			defaultError = error instanceof Error ? error.message : String(error);
		} finally {
			settingDefault = false;
		}
	}
	// THE CHAT'S IMAGE MODEL, SET WHERE THE CHAT MODEL IS SET.
	//
	// Not hardcoded and not a second settings file: the same POST /v1/settings
	// that carries the default model carries this one, persisted host-local in
	// <models-dir>/.llama-router.json. Empty means the chat is never told
	// the generate_image tool exists.
	// THE LISTS BELOW WERE EMPTY UNLESS YOU HAD VISITED THE IMAGES OR VIDEOS
	// PAGE FIRST. Nothing on this sidebar ever fetched the diffusion inventory,
	// so a session that went straight to chat saw only "Off" in both dropdowns
	// and could not turn the tools on (user report, 2026-09-16).
	onMount(() => {
		if (diffusionModelsStore.allModels.length === 0) {
			diffusionModelsStore.fetchModels();
		}
	});

	let imageModels = $derived(diffusionModelsStore.imageModels);
	let imageModel = $derived(modelsStore.imageToolModel);
	let imageError = $state<string | null>(null);
	let settingImage = $state(false);
	async function chooseImageModel(id: string) {
		settingImage = true;
		imageError = null;
		try {
			await modelsStore.setImageToolModel(id || null);
		} catch (error) {
			imageError = error instanceof Error ? error.message : String(error);
		} finally {
			settingImage = false;
		}
	}

	// THE CHAT'S VIDEO MODEL, on the same row and the same document. A separate
	// control because it is a separate capability: a host with a diffusion
	// checkpoint and no LTX bundle can draw and cannot film.
	let videoModels = $derived(diffusionModelsStore.videoModels);
	let videoModel = $derived(modelsStore.videoToolModel);
	let videoError = $state<string | null>(null);
	let settingVideo = $state(false);
	async function chooseVideoModel(id: string) {
		settingVideo = true;
		videoError = null;
		try {
			await modelsStore.setVideoToolModel(id || null);
		} catch (error) {
			videoError = error instanceof Error ? error.message : String(error);
		} finally {
			settingVideo = false;
		}
	}
</script>

<ConfigSection id="model" title="Model" icon={Boxes}>
	{#if loading}
		<div class="flex items-center gap-1.5 text-xs text-muted-foreground">
			<Loader2 class="h-3 w-3 animate-spin" />
			<span>Loading models...</span>
		</div>
	{:else if options.length === 0}
		<p class="text-xs text-muted-foreground/70">No models available</p>
	{:else if !isRouter && options.length === 1}
		<div class="truncate rounded-md border bg-background px-2 py-1.5 text-xs">
			{options[0].label ?? options[0].model}
		</div>
	{:else}
		<!-- LABELLED LIKE ITS PEERS. "Images in chat" and "Video in chat" each
		     carry a visible label; this one had only an aria-label, so the
		     section read as one unlabelled dropdown followed by two labelled
		     ones. -->
		<Label class="text-[11px] text-muted-foreground">Text in chat</Label>

		<!-- ONE DROPDOWN AFFORDANCE. A native select put the OS chevron next to
		     the library's own, 40px apart, and could not carry the tooltip the
		     rest of the panel uses for names too long to show. -->
		<Tooltip.Provider delayDuration={400}>
			<Tooltip.Root>
				<Tooltip.Trigger class="block w-full">
					<Select.Root type="single" value={selectedId ?? ''} onValueChange={chooseModelId}>
						<Select.Trigger aria-label="Chat model" class="h-9 w-full text-xs">
							<span class="truncate">{selectedLabel}</span>
						</Select.Trigger>
						<Select.Content class="max-h-72">
							{#each options as opt (opt.id)}
								<Select.Item value={opt.id} label={opt.label ?? opt.model}>
									{opt.label ?? opt.model}
								</Select.Item>
							{/each}
						</Select.Content>
					</Select.Root>
				</Tooltip.Trigger>
				<Tooltip.Content side="left" class="max-w-xs break-all">{selectedLabel}</Tooltip.Content>
			</Tooltip.Root>
		</Tooltip.Provider>
	{/if}

	{#if isRouter && selectedModel}
		<div class="flex flex-wrap items-center gap-1.5" data-testid="default-model-row">
			{#if isDefault}
				<Badge variant="secondary" class="h-5 px-1.5 text-[10px]" data-testid="default-model-badge">
					default model
				</Badge>
			{:else}
				<Button
					variant="outline"
					size="sm"
					class="h-6 px-2 text-[10px]"
					onclick={makeDefault}
					disabled={settingDefault}
					data-testid="set-default-model"
				>
					{settingDefault ? 'Setting...' : 'Set as default'}
				</Button>
				{#if defaultName}
					<span class="truncate text-[10px] text-muted-foreground">
						default: {defaultName.split('/').pop()}
					</span>
				{/if}
			{/if}
		</div>
		{#if defaultError}<p role="alert" class="text-[10px] text-destructive">{defaultError}</p>{/if}
	{/if}

	{#if isRouter}
		<div class="space-y-1.5 pt-1" data-testid="image-tool-row">
			<Label class="text-[11px] text-muted-foreground" for="chat-image-model">Images in chat</Label>
			<Select.Root
				type="single"
				value={imageModel ?? ''}
				onValueChange={chooseImageModel}
				disabled={settingImage}
			>
				<Select.Trigger
					id="chat-image-model"
					aria-label="Images in chat"
					class="h-9 w-full text-xs"
					data-testid="chat-image-model"
				>
					<span class="truncate">{imageModel ?? 'Off, the model cannot make pictures'}</span>
				</Select.Trigger>
				<Select.Content class="max-h-72">
					<Select.Item value="">Off, the model cannot make pictures</Select.Item>
					{#each imageModels as m (m.id)}
						<Select.Item value={m.id} label={m.id}>{m.id}</Select.Item>
					{/each}
				</Select.Content>
			</Select.Root>
			{#if imageError}<p role="alert" class="text-[10px] text-destructive">{imageError}</p>{/if}
		</div>

		<div class="space-y-1.5" data-testid="video-tool-row">
			<Label class="text-[11px] text-muted-foreground" for="chat-video-model">Video in chat</Label>
			<Select.Root
				type="single"
				value={videoModel ?? ''}
				onValueChange={chooseVideoModel}
				disabled={settingVideo}
			>
				<Select.Trigger
					id="chat-video-model"
					aria-label="Video in chat"
					class="h-9 w-full text-xs"
					data-testid="chat-video-model"
				>
					<span class="truncate">{videoModel ?? 'Off, the model cannot make clips'}</span>
				</Select.Trigger>
				<Select.Content class="max-h-72">
					<Select.Item value="">Off, the model cannot make clips</Select.Item>
					{#each videoModels as m (m.id)}
						<Select.Item value={m.id} label={m.id}>{m.id}</Select.Item>
					{/each}
				</Select.Content>
			</Select.Root>
			{#if videoError}<p role="alert" class="text-[10px] text-destructive">{videoError}</p>{/if}
		</div>
	{/if}

</ConfigSection>
