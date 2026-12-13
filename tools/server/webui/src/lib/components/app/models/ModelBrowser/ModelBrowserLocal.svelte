<script lang="ts">
	import { RefreshCw, FolderOpen, Loader2, Circle, Play, Square } from '@lucide/svelte';
	import { untrack } from 'svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import { modelsStore, modelOptions, routerModels } from '$lib/stores/models.svelte';
	import { serverStore } from '$lib/stores/server.svelte';
	import { ServerModelStatus } from '$lib/enums';

	let isRouter = $derived(serverStore.isRouterMode);
	let models = $derived(
		isRouter
			? routerModels()
			: modelOptions().map((model) => ({
					id: model.id,
					path: '',
					status: { value: ServerModelStatus.LOADED }
				}))
	);
	let refreshing = $state(false);
	let error = $state('');
	let loading = $derived(refreshing || modelsStore.loading);
	let refreshId = 0;

	async function refresh() {
		const id = ++refreshId;
		refreshing = true;
		error = '';
		try {
			if (isRouter) await modelsStore.fetchRouterModels(true);
			else await modelsStore.fetch(true);
		} catch (cause) {
			if (id === refreshId)
				error = cause instanceof Error ? cause.message : 'Could not load local models';
		} finally {
			if (id === refreshId) refreshing = false;
		}
	}

	async function changeModel(id: string, load: boolean) {
		error = '';
		try {
			if (load) await modelsStore.loadModel(id);
			else await modelsStore.unloadModel(id);
		} catch (cause) {
			error = cause instanceof Error ? cause.message : 'Could not change model status';
		}
	}

	function statusColor(status: ServerModelStatus): string {
		switch (status) {
			case ServerModelStatus.LOADED:
				return 'text-green-500';
			case ServerModelStatus.LOADING:
				return 'text-yellow-500 animate-pulse';
			case ServerModelStatus.CRASHED:
			case ServerModelStatus.FAILED:
				return 'text-destructive';
			default:
				return 'text-muted-foreground';
		}
	}

	function statusLabel(status: ServerModelStatus): string {
		switch (status) {
			case ServerModelStatus.LOADED:
				return 'Loaded';
			case ServerModelStatus.LOADING:
				return 'Loading...';
			case ServerModelStatus.CRASHED:
				return 'Crashed';
			case ServerModelStatus.FAILED:
				return 'Failed';
			default:
				return 'Unloaded';
		}
	}

	$effect(() => {
		// Only a server-role change reloads the inventory. Store loading/model
		// writes during fetch must not subscribe this effect to another fetch.
		void serverStore.role;
		untrack(() => {
			void refresh();
		});
	});
</script>

<div class="space-y-4">
	<div class="flex items-center justify-between">
		<p class="text-sm text-muted-foreground">
			{models.length} model{models.length !== 1 ? 's' : ''} available
		</p>
		<Button variant="outline" size="sm" class="h-8" onclick={refresh} disabled={loading}>
			{#if loading}
				<Loader2 class="mr-1 h-3.5 w-3.5 animate-spin" />
			{:else}
				<RefreshCw class="mr-1 h-3.5 w-3.5" />
			{/if}
			{error ? 'Retry' : 'Refresh'}
		</Button>
	</div>
	{#if error}
		<p
			role="alert"
			class="rounded-lg border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive"
		>
			{error}
		</p>
	{/if}

	{#if models.length > 0}
		<div class="space-y-2">
			{#each models as model (model.id)}
				<div class="flex items-center gap-3 rounded-lg border bg-card p-3">
					<div class="min-w-0 flex-1">
						<div class="flex items-center gap-2">
							<p class="truncate text-sm font-medium">{model.id}</p>
							<span
								class="flex shrink-0 items-center gap-1 text-xs {statusColor(model.status.value)}"
							>
								<Circle class="h-2 w-2 fill-current" />
								{statusLabel(model.status.value)}
							</span>
						</div>
						{#if model.path}
							<p class="truncate text-xs text-muted-foreground" title={model.path}>
								{model.path}
							</p>
						{/if}
					</div>
					{#if isRouter}
						<div class="shrink-0">
							{#if model.status.value === ServerModelStatus.LOADED}
								<Button
									variant="outline"
									size="sm"
									class="h-7 px-2"
									onclick={() => changeModel(model.id, false)}
									disabled={modelsStore.isModelOperationInProgress(model.id)}
								>
									{#if modelsStore.isModelOperationInProgress(model.id)}
										<Loader2 class="mr-1 h-3.5 w-3.5 animate-spin" />
									{:else}
										<Square class="mr-1 h-3.5 w-3.5" />
									{/if}
									Unload
								</Button>
							{:else if model.status.value === ServerModelStatus.UNLOADED || model.status.value === ServerModelStatus.CRASHED || model.status.value === ServerModelStatus.FAILED}
								<Button
									variant="outline"
									size="sm"
									class="h-7 px-2"
									onclick={() => changeModel(model.id, true)}
									disabled={modelsStore.isModelOperationInProgress(model.id)}
								>
									{#if modelsStore.isModelOperationInProgress(model.id)}
										<Loader2 class="mr-1 h-3.5 w-3.5 animate-spin" />
									{:else}
										<Play class="mr-1 h-3.5 w-3.5" />
									{/if}
									Load
								</Button>
							{:else if model.status.value === ServerModelStatus.LOADING}
								<Button variant="ghost" size="sm" class="h-7 px-2" disabled>
									<Loader2 class="mr-1 h-3.5 w-3.5 animate-spin" />
									Loading...
								</Button>
							{/if}
						</div>
					{/if}
				</div>
			{/each}
		</div>
	{:else if !loading && !error}
		<div class="py-12 text-center">
			<FolderOpen class="mx-auto mb-3 h-8 w-8 text-muted-foreground" />
			<p class="text-sm text-muted-foreground">No local models found</p>
			<p class="text-xs text-muted-foreground">
				Use <code class="rounded bg-muted px-1">--models-dir PATH</code> to scan a directory for models
			</p>
		</div>
	{/if}
</div>
