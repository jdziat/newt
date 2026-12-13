<script lang="ts">
	import { onMount } from 'svelte';
	import { Trash2, Workflow, Plus } from '@lucide/svelte';
	import * as Sidebar from '$lib/components/ui/sidebar';
	import ScrollArea from '$lib/components/ui/scroll-area/scroll-area.svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import { VideoPipelineService, type VideoPipeline } from '$lib/services/video-pipeline';

	let pipelines = $state<VideoPipeline[]>([]);
	let query = $state('');
	let active = $state('');
	let loading = $state(false);
	let filtered = $derived(pipelines.filter((p) => {
		const q = query.trim().toLowerCase();
		return !q || p.id.toLowerCase().includes(q) || p.description.toLowerCase().includes(q) || (p.references ?? []).some((r) => r.label.toLowerCase().includes(q));
	}));

	async function refresh() {
		try { pipelines = (await VideoPipelineService.list()).data; active = localStorage.getItem('llama.video-pipeline.active') ?? ''; } catch { /* page reports API failures */ }
	}
	function open(id: string) {
		active = id; localStorage.setItem('llama.video-pipeline.active', id);
		document.dispatchEvent(new CustomEvent('video-pipeline-open', { detail: { id } }));
	}
	function newPipeline() { document.dispatchEvent(new CustomEvent('video-pipeline-new')); }
	async function remove(p: VideoPipeline) {
		if (p.status === 'rendering' || !confirm('Delete this video pipeline and its artifacts?')) return;
		loading = true;
		try { await VideoPipelineService.remove(p.id); pipelines = pipelines.filter((item) => item.id !== p.id); if (active === p.id) active = ''; } finally { loading = false; }
	}
	onMount(() => { void refresh(); const handler = () => refresh(); document.addEventListener('video-pipeline-refresh', handler); return () => document.removeEventListener('video-pipeline-refresh', handler); });
</script>

<ScrollArea class="h-full">
	<Sidebar.Header class="gap-4 bg-sidebar/50 px-4 py-4 pb-2 backdrop-blur-lg md:sticky md:top-0">
		<div class="flex items-center gap-2"><Workflow class="h-4 w-4 text-muted-foreground" /><h1 class="text-lg font-semibold">Video pipelines</h1></div>
		<Button variant="outline" size="sm" class="w-full justify-start gap-2" onclick={newPipeline}><Plus class="h-4 w-4" />New pipeline</Button>
		<Input bind:value={query} aria-label="Search saved video pipelines" placeholder="Search pipelines…" class="h-8 text-xs" />
	</Sidebar.Header>
	<Sidebar.Group class="mt-3 space-y-2 p-0 px-3"><Sidebar.GroupLabel>Saved pipelines</Sidebar.GroupLabel><Sidebar.GroupContent><Sidebar.Menu>
		{#each filtered as p (p.id)}
			<Sidebar.MenuItem class="mb-1"><div class="flex items-center gap-1 rounded-md {active === p.id ? 'bg-primary/10' : ''}">
				<button class="min-w-0 flex-1 px-2 py-2 text-left" onclick={() => open(p.id)}><div class="truncate text-sm">{p.description || p.id}</div><div class="truncate text-xs text-muted-foreground">{p.status} · {(p.references ?? []).map((r) => r.label).join(', ') || 'no references'}</div></button>
				<Button variant="ghost" size="icon" class="h-7 w-7 shrink-0 text-muted-foreground hover:text-destructive" disabled={loading || p.status === 'rendering'} aria-label={'Delete ' + p.id} onclick={() => remove(p)}><Trash2 class="h-3.5 w-3.5" /></Button>
			</div></Sidebar.MenuItem>
		{:else}<p class="px-2 py-6 text-center text-xs text-muted-foreground">No saved pipelines</p>{/each}
	</Sidebar.Menu></Sidebar.GroupContent></Sidebar.Group>
</ScrollArea>
