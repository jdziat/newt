<script lang="ts">
	import { onMount } from 'svelte';
	import {
		emptyTextTrainingDraft,
		readTextTrainingDraft,
		writeTextTrainingDraft,
		type TextTrainingDraft
	} from '$lib/services/text-training-draft';
	import { ChevronDown, ChevronRight, Play, Loader2, FolderOpen, RotateCcw } from '@lucide/svelte';
	import { trainingStore } from '$lib/stores/training.svelte';
	import type { TrainingJobParams } from '$lib/types/training';
	import TrainingPresetPicker from './TrainingPresetPicker.svelte';
	import TrainingFileBrowser from './TrainingFileBrowser.svelte';
	import * as Select from '$lib/components/ui/select';
	import Label from '$lib/components/ui/label/label.svelte';

	// P3-8. The option lists move out of the markup so the trigger can render
	// the selected LABEL rather than the raw value -- a shadcn Select shows
	// whatever its trigger is given, and "adamw" is not what the old <option>
	// displayed.
	const OPTIMIZERS = [
		{ value: 'adamw', label: 'AdamW' },
		{ value: 'sgd', label: 'SGD' }
	] as const;

	// Flash Attn is a tri-state NUMBER on the wire (-1 inherit / 0 off / 1 on)
	// and the Select binds strings, so the conversion is explicit and one-way
	// in each direction rather than a coercion nobody can see.
	const FLASH_ATTN = [
		{ value: '-1', label: 'Inherit' },
		{ value: '0', label: 'Disabled' },
		{ value: '1', label: 'Enabled' }
	] as const;

	const initialDraft = emptyTextTrainingDraft();
	let model = $state(initialDraft.model);
	let repeatedParams = $state<Partial<TrainingJobParams>>(initialDraft.repeatedParams);
	let dataMode = $state<'path' | 'text'>(initialDraft.dataMode);
	let dataPath = $state(initialDraft.dataPath);
	let dataText = $state(initialDraft.dataText);
	let epochs = $state(initialDraft.epochs);
	let learningRate = $state(initialDraft.learningRate);
	let optimizer = $state<'adam' | 'sgd' | 'adamw'>(initialDraft.optimizer);
	let batchSize = $state(initialDraft.batchSize);
	let contextLength = $state(initialDraft.contextLength);

	let useLora = $state(initialDraft.useLora);
	let loraRank = $state(initialDraft.loraRank);
	let loraAlpha = $state(initialDraft.loraAlpha);

	let autoLr = $state(initialDraft.autoLr);

	let showAdvanced = $state(initialDraft.showAdvanced);
	let validationSplit = $state(initialDraft.validationSplit);
	let weightDecay = $state(initialDraft.weightDecay);
	let gradientCheckpointing = $state(initialDraft.gradientCheckpointing);
	let warmupSteps = $state(initialDraft.warmupSteps);
	let earlyStoppingPatience = $state(initialDraft.earlyStoppingPatience);

	let fileBrowserOpen = $state(false);
	let maxGradNorm = $state(initialDraft.maxGradNorm);
	let chunkTokens = $state(initialDraft.chunkTokens);
	let ubatchSize = $state(initialDraft.ubatchSize);
	let flashAttnValue = $state<string>(initialDraft.flashAttnValue);
	let flashAttn = $derived(Number(flashAttnValue));
	let packing = $state(initialDraft.packing);
	let stride = $state(initialDraft.stride);
	let savePath = $state(initialDraft.savePath);
	let lrMin = $state(initialDraft.lrMin);
	let lrDecayEpochs = $state(initialDraft.lrDecayEpochs);

	let draftReady = $state(false);
	let draftWarning = $state('');
	function restoreDraft(draft: TextTrainingDraft) {
		model = draft.model;
		dataMode = draft.dataMode;
		dataPath = draft.dataPath;
		dataText = draft.dataText;
		epochs = draft.epochs;
		learningRate = draft.learningRate;
		optimizer = draft.optimizer;
		batchSize = draft.batchSize;
		contextLength = draft.contextLength;
		useLora = draft.useLora;
		loraRank = draft.loraRank;
		loraAlpha = draft.loraAlpha;
		autoLr = draft.autoLr;
		showAdvanced = draft.showAdvanced;
		validationSplit = draft.validationSplit;
		weightDecay = draft.weightDecay;
		gradientCheckpointing = draft.gradientCheckpointing;
		warmupSteps = draft.warmupSteps;
		earlyStoppingPatience = draft.earlyStoppingPatience;
		maxGradNorm = draft.maxGradNorm;
		chunkTokens = draft.chunkTokens;
		ubatchSize = draft.ubatchSize;
		flashAttnValue = draft.flashAttnValue;
		packing = draft.packing;
		stride = draft.stride;
		savePath = draft.savePath;
		lrMin = draft.lrMin;
		lrDecayEpochs = draft.lrDecayEpochs;
		repeatedParams = draft.repeatedParams;
	}
	onMount(() => {
		try {
			const saved = readTextTrainingDraft(localStorage);
			if (saved) restoreDraft(saved);
		} catch {
			/* Saving below reports unavailable browser storage. */
		}
		draftReady = true;
	});
	$effect(() => {
		if (!draftReady) return;
		const draft = {
			model,
			dataMode,
			dataPath,
			dataText,
			epochs,
			learningRate,
			optimizer,
			batchSize,
			contextLength,
			useLora,
			loraRank,
			loraAlpha,
			autoLr,
			showAdvanced,
			validationSplit,
			weightDecay,
			gradientCheckpointing,
			warmupSteps,
			earlyStoppingPatience,
			maxGradNorm,
			chunkTokens,
			ubatchSize,
			flashAttnValue,
			packing,
			stride,
			savePath,
			lrMin,
			lrDecayEpochs,
			repeatedParams
		};
		try {
			draftWarning = writeTextTrainingDraft(localStorage, draft)
				? ''
				: 'Draft could not be saved on this device. Keep this page open or copy your text and settings before leaving.';
		} catch {
			draftWarning =
				'Draft could not be saved on this device. Keep this page open or copy your text and settings before leaving.';
		}
	});
	function newDraft() {
		restoreDraft(emptyTextTrainingDraft());
		fileBrowserOpen = false;
	}

	let loading = $derived(trainingStore.loading);
	let hasActiveJob = $derived(trainingStore.hasActiveJob);

	// Reusable presets contain training settings, never data, model identity,
	// output destinations, or draft-only UI state.
	function currentSettings(): Partial<TrainingJobParams> {
		const {
			model: _model,
			data_path: _path,
			data_text: _text,
			save_path: _output,
			...settings
		} = currentParameters();
		return settings;
	}

	function applyPreset(params: Partial<TrainingJobParams>) {
		if (params.epochs !== undefined) epochs = params.epochs;
		if (params.learning_rate !== undefined) learningRate = params.learning_rate;
		if (params.optimizer !== undefined) optimizer = params.optimizer;
		if (params.batch_size !== undefined) batchSize = params.batch_size;
		if (params.context_length !== undefined) contextLength = params.context_length;
		if (params.use_lora !== undefined) useLora = params.use_lora;
		if (params.lora_rank !== undefined) loraRank = params.lora_rank;
		if (params.lora_alpha !== undefined) loraAlpha = params.lora_alpha;
		if (params.auto_lr !== undefined) autoLr = params.auto_lr;
		if (params.validation_split !== undefined) validationSplit = params.validation_split;
		if (params.weight_decay !== undefined) weightDecay = params.weight_decay;
		if (params.gradient_checkpointing !== undefined)
			gradientCheckpointing = params.gradient_checkpointing;
		if (params.warmup_steps !== undefined) warmupSteps = params.warmup_steps;
		if (params.early_stopping_patience !== undefined)
			earlyStoppingPatience = params.early_stopping_patience;
		if (params.max_grad_norm !== undefined) maxGradNorm = params.max_grad_norm;
		if (params.chunk_tokens !== undefined) chunkTokens = params.chunk_tokens;
		if (params.ubatch_size !== undefined) ubatchSize = params.ubatch_size;
		if (params.packing !== undefined) packing = params.packing;
		if (params.stride !== undefined) stride = params.stride;
		if (params.lr_min !== undefined) lrMin = params.lr_min;
		if (params.lr_decay_epochs !== undefined) lrDecayEpochs = params.lr_decay_epochs;
		if (params.flash_attn !== undefined) flashAttnValue = String(params.flash_attn);
		for (const key of [
			'chunk_tokens',
			'ubatch_size',
			'flash_attn',
			'packing',
			'stride',
			'lr_min',
			'lr_decay_epochs'
		] as const) {
			if (params[key] !== undefined) repeatedParams = { ...repeatedParams, [key]: params[key] };
		}
	}

	function repeatLast() {
		const params = trainingStore.repeatLastJob();
		if (!params) return;
		// Repeating replaces the draft. Older jobs with missing fields use the
		// form defaults, never unrelated values left in the current draft.
		repeatedParams = params;
		model = params.model ?? '';
		dataPath = params.data_path ?? '';
		dataText = params.data_text ?? '';
		dataMode =
			params.data_path !== undefined ? 'path' : params.data_text !== undefined ? 'text' : 'path';
		epochs = params.epochs ?? 1;
		learningRate = params.learning_rate ?? 1e-5;
		optimizer = params.optimizer ?? 'adamw';
		batchSize = params.batch_size ?? 1;
		contextLength = params.context_length ?? 512;
		useLora = params.use_lora ?? true;
		loraRank = params.lora_rank ?? 16;
		loraAlpha = params.lora_alpha ?? 32;
		autoLr = params.auto_lr ?? false;
		validationSplit = params.validation_split ?? 0.05;
		weightDecay = params.weight_decay ?? 0.01;
		gradientCheckpointing = params.gradient_checkpointing ?? true;
		warmupSteps = params.warmup_steps ?? 10;
		earlyStoppingPatience = params.early_stopping_patience ?? 0;
		maxGradNorm = params.max_grad_norm ?? 1;
		chunkTokens = params.chunk_tokens ?? 0;
		ubatchSize = params.ubatch_size ?? 0;
		flashAttnValue = String(params.flash_attn ?? -1);
		packing = params.packing ?? false;
		stride = params.stride ?? 0;
		savePath = params.save_path ?? '';
		lrMin = params.lr_min ?? 0;
		lrDecayEpochs = params.lr_decay_epochs ?? 0;
	}

	function currentParameters(): TrainingJobParams {
		const params: TrainingJobParams = {
			model,
			epochs,
			learning_rate: learningRate,
			optimizer,
			batch_size: batchSize,
			context_length: contextLength,
			use_lora: useLora,
			lora_rank: loraRank,
			lora_alpha: loraAlpha,
			validation_split: validationSplit,
			weight_decay: weightDecay,
			gradient_checkpointing: gradientCheckpointing,
			warmup_steps: warmupSteps,
			auto_lr: autoLr,
			early_stopping_patience: earlyStoppingPatience,
			max_grad_norm: maxGradNorm,
			...(chunkTokens > 0 || repeatedParams.chunk_tokens !== undefined
				? { chunk_tokens: chunkTokens }
				: {}),
			...(ubatchSize > 0 || repeatedParams.ubatch_size !== undefined
				? { ubatch_size: ubatchSize }
				: {}),
			...(flashAttn >= 0 || repeatedParams.flash_attn !== undefined
				? { flash_attn: flashAttn }
				: {}),
			...(packing || repeatedParams.packing !== undefined ? { packing } : {}),
			...(stride > 0 || repeatedParams.stride !== undefined ? { stride } : {}),
			...(savePath || repeatedParams.save_path !== undefined ? { save_path: savePath } : {}),
			...(lrMin > 0 || repeatedParams.lr_min !== undefined ? { lr_min: lrMin } : {}),
			...(lrDecayEpochs > 0 || repeatedParams.lr_decay_epochs !== undefined
				? { lr_decay_epochs: lrDecayEpochs }
				: {})
		};

		if (dataMode === 'path') {
			params.data_path = dataPath.trim();
		} else {
			params.data_text = dataText;
		}

		return params;
	}

	async function handleSubmit() {
		await trainingStore.createJob(currentParameters());
	}
</script>

<fieldset
	disabled={!draftReady}
	class="min-w-0 space-y-4 rounded-lg border bg-card p-4"
	data-testid="text-training-form"
>
	<div class="flex flex-wrap items-center justify-between gap-2">
		<p class="text-xs text-muted-foreground" role="status">
			{!draftReady
				? 'Loading draft…'
				: draftWarning || 'Draft saved on this device, including pasted text.'}
		</p>
		<button
			type="button"
			class="rounded border px-3 py-1.5 text-sm hover:bg-accent"
			onclick={newDraft}>New training draft</button
		>
	</div>
	<div class="flex flex-wrap items-center gap-2">
		<h3 class="text-lg font-semibold">Start Training Job</h3>
		<div class="ml-auto flex items-center gap-2">
			<TrainingPresetPicker onSelect={applyPreset} getCurrentSettings={currentSettings} />
			<button
				type="button"
				class="flex items-center gap-1 rounded border px-2 py-1 text-xs text-muted-foreground hover:bg-accent hover:text-foreground"
				onclick={repeatLast}
				title="Repeat last job config"
			>
				<RotateCcw class="h-3 w-3" />
				Repeat Last
			</button>
		</div>
	</div>

	<!-- Data source tabs -->
	<div>
		<div class="flex gap-1 border-b">
			<button
				type="button"
				class="px-3 py-1.5 text-sm {dataMode === 'path'
					? 'border-b-2 border-primary font-medium'
					: 'text-muted-foreground hover:text-foreground'}"
				onclick={() => (dataMode = 'path')}
			>
				File Path
			</button>
			<button
				type="button"
				class="px-3 py-1.5 text-sm {dataMode === 'text'
					? 'border-b-2 border-primary font-medium'
					: 'text-muted-foreground hover:text-foreground'}"
				onclick={() => (dataMode = 'text')}
			>
				Paste Text
			</button>
		</div>

		<div class="mt-2">
			{#if dataMode === 'path'}
				<div class="flex gap-1">
					<input
						type="text"
						aria-label="Training file path"
						placeholder="/path/to/training-data.txt"
						bind:value={dataPath}
						class="w-full rounded border bg-background px-3 py-2 text-sm placeholder:text-muted-foreground/50"
					/>
					<button
						type="button"
						class="shrink-0 rounded border px-2 hover:bg-accent"
						aria-label="Browse server training files"
						onclick={() => (fileBrowserOpen = true)}
					>
						<FolderOpen class="h-4 w-4 text-muted-foreground" />
					</button>
				</div>
				<p class="mt-1 text-xs text-muted-foreground">
					This is a path on the server. The draft saves the path, not the file; select it again if
					the server file moves or is removed.
				</p>
				<TrainingFileBrowser
					open={fileBrowserOpen}
					onSelect={(path) => {
						dataPath = path;
						fileBrowserOpen = false;
					}}
					onClose={() => (fileBrowserOpen = false)}
				/>
			{:else}
				<textarea
					aria-label="Training text"
					placeholder="Paste training text here..."
					bind:value={dataText}
					rows="4"
					class="w-full resize-y rounded border bg-background px-3 py-2 text-sm placeholder:text-muted-foreground/50"
				></textarea>
			{/if}
		</div>
	</div>

	<!-- Basic params -->
	<div class="grid grid-cols-2 gap-3 sm:grid-cols-3">
		<div>
			<label class="mb-1 block text-xs text-muted-foreground">Epochs</label>
			<input
				type="number"
				min="1"
				aria-label="Epochs"
				bind:value={epochs}
				class="w-full rounded border bg-background px-2 py-1.5 text-sm"
			/>
		</div>
		<div>
			<label class="mb-1 block text-xs text-muted-foreground">Learning Rate</label>
			{#if autoLr}
				<input
					type="text"
					value="(auto)"
					disabled
					class="w-full rounded border bg-muted px-2 py-1.5 text-sm text-muted-foreground italic"
				/>
			{:else}
				<input
					type="number"
					min="0"
					step="0.00001"
					aria-label="Learning rate"
					bind:value={learningRate}
					class="w-full rounded border bg-background px-2 py-1.5 text-sm"
				/>
			{/if}
		</div>
		<div>
			<!--
				P3-8. A raw native dropdown element beside custom-styled number inputs and a
				custom checkbox: three different control vocabularies in one row, and
				the native one renders with the OS widget rather than the app's. Same
				shadcn Select the image and video forms use, so the training page
				stops being the one surface that looks unfinished.
			-->
			<Label class="mb-1 block text-xs text-muted-foreground" for="train-optimizer">
				Optimizer
			</Label>
			<Select.Root type="single" bind:value={optimizer}>
				<Select.Trigger
					id="train-optimizer"
					aria-label="Optimizer"
					class="h-auto w-full py-1.5 text-sm"
				>
					{OPTIMIZERS.find((o) => o.value === optimizer)?.label ?? optimizer}
				</Select.Trigger>
				<Select.Content>
					{#each OPTIMIZERS as o (o.value)}
						<Select.Item value={o.value}>{o.label}</Select.Item>
					{/each}
				</Select.Content>
			</Select.Root>
		</div>
	</div>

	<!-- Auto LR toggle -->
	<label class="flex items-center gap-2 text-sm font-medium">
		<input type="checkbox" bind:checked={autoLr} class="accent-primary" />
		Auto LR
		<span class="font-normal text-muted-foreground">(find optimal learning rate automatically)</span
		>
	</label>

	<!-- LoRA section -->
	<div class="space-y-2 rounded border p-3">
		<label class="flex items-center gap-2 text-sm font-medium">
			<input type="checkbox" bind:checked={useLora} class="accent-primary" />
			LoRA Fine-Tuning
		</label>
		{#if useLora}
			<div class="grid grid-cols-2 gap-3">
				<div>
					<label class="mb-1 block text-xs text-muted-foreground">Rank</label>
					<input
						type="number"
						min="1"
						aria-label="LoRA rank"
						bind:value={loraRank}
						class="w-full rounded border bg-background px-2 py-1.5 text-sm"
					/>
				</div>
				<div>
					<label class="mb-1 block text-xs text-muted-foreground">Alpha</label>
					<input
						type="number"
						min="1"
						aria-label="LoRA alpha"
						bind:value={loraAlpha}
						class="w-full rounded border bg-background px-2 py-1.5 text-sm"
					/>
				</div>
			</div>
		{/if}
	</div>

	<!-- Advanced toggle -->
	<button
		type="button"
		class="flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground"
		onclick={() => (showAdvanced = !showAdvanced)}
	>
		{#if showAdvanced}
			<ChevronDown class="h-4 w-4" />
		{:else}
			<ChevronRight class="h-4 w-4" />
		{/if}
		Advanced Options
	</button>

	{#if showAdvanced}
		<div class="grid grid-cols-2 gap-3 sm:grid-cols-4">
			<div>
				<label class="mb-1 block text-xs text-muted-foreground">Context Length</label>
				<input
					type="number"
					min="256"
					aria-label="Context length"
					bind:value={contextLength}
					class="w-full rounded border bg-background px-2 py-1.5 text-sm"
				/>
			</div>
			<div>
				<label class="mb-1 block text-xs text-muted-foreground">Val. Split</label>
				<input
					type="number"
					min="0"
					max="0.5"
					step="0.01"
					aria-label="Validation split"
					bind:value={validationSplit}
					class="w-full rounded border bg-background px-2 py-1.5 text-sm"
				/>
			</div>
			<div>
				<label class="mb-1 block text-xs text-muted-foreground">Weight Decay</label>
				<input
					type="number"
					min="0"
					step="0.001"
					aria-label="Weight decay"
					bind:value={weightDecay}
					class="w-full rounded border bg-background px-2 py-1.5 text-sm"
				/>
			</div>
			<div>
				<label class="mb-1 block text-xs text-muted-foreground">Warmup Steps</label>
				<input
					type="number"
					min="0"
					aria-label="Warmup steps"
					bind:value={warmupSteps}
					class="w-full rounded border bg-background px-2 py-1.5 text-sm"
				/>
			</div>
			<div>
				<label class="mb-1 block text-xs text-muted-foreground">Early Stop Patience</label>
				<input
					type="number"
					min="0"
					aria-label="Early stop patience"
					bind:value={earlyStoppingPatience}
					class="w-full rounded border bg-background px-2 py-1.5 text-sm"
					title="Stop after N epochs without eval loss improvement (0 = disabled)"
				/>
			</div>
			<div class="flex items-end">
				<label class="flex items-center gap-2 text-sm">
					<input type="checkbox" bind:checked={gradientCheckpointing} class="accent-primary" />
					Gradient Checkpointing
				</label>
			</div>
			<div>
				<label class="mb-1 block text-xs text-muted-foreground">Max Grad Norm</label>
				<input
					type="number"
					min="0"
					step="0.1"
					aria-label="Max gradient norm"
					bind:value={maxGradNorm}
					class="w-full rounded border bg-background px-2 py-1.5 text-sm"
				/>
			</div>
			<div>
				<label class="mb-1 block text-xs text-muted-foreground">Chunk Tokens</label>
				<input
					type="number"
					min="0"
					aria-label="Chunk tokens"
					bind:value={chunkTokens}
					class="w-full rounded border bg-background px-2 py-1.5 text-sm"
					title="0 = auto"
				/>
			</div>
			<div>
				<label class="mb-1 block text-xs text-muted-foreground">uBatch Size</label>
				<input
					type="number"
					min="0"
					aria-label="Microbatch size"
					bind:value={ubatchSize}
					class="w-full rounded border bg-background px-2 py-1.5 text-sm"
					title="0 = auto"
				/>
			</div>
			<div>
				<Label class="mb-1 block text-xs text-muted-foreground" for="train-flash-attn">
					Flash Attn
				</Label>
				<Select.Root type="single" bind:value={flashAttnValue}>
					<Select.Trigger
						id="train-flash-attn"
						aria-label="Flash attention"
						class="h-auto w-full py-1.5 text-sm"
					>
						{FLASH_ATTN.find((f) => f.value === flashAttnValue)?.label ?? 'Inherit'}
					</Select.Trigger>
					<Select.Content>
						{#each FLASH_ATTN as f (f.value)}
							<Select.Item value={f.value}>{f.label}</Select.Item>
						{/each}
					</Select.Content>
				</Select.Root>
			</div>
			<div class="flex items-end">
				<label class="flex items-center gap-2 text-sm">
					<input type="checkbox" bind:checked={packing} class="accent-primary" />
					Sequence Packing
				</label>
			</div>
		</div>
	{/if}

	<!-- Submit -->
	<button
		type="button"
		class="flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary/90 disabled:cursor-not-allowed disabled:opacity-50"
		onclick={handleSubmit}
		disabled={loading || (dataMode === 'path' ? !dataPath.trim() : !dataText.trim())}
	>
		{#if loading}
			<Loader2 class="h-4 w-4 animate-spin" />
			Starting...
		{:else if hasActiveJob}
			<Play class="h-4 w-4" />
			Add to Queue
		{:else}
			<Play class="h-4 w-4" />
			Start Training
		{/if}
	</button>
</fieldset>
