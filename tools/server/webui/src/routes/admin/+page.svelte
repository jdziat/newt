<script lang="ts">
 import { onMount } from 'svelte';
 import { getJsonHeaders } from '$lib/utils';
 import Button from '$lib/components/ui/button/button.svelte';
 let models = $state<any[]>([]);
 let jobs = $state<any[]>([]);
 let image = $state<any>({});
 let video = $state<any>({});
 let error = $state('');
 let busy = $state(false);
 async function request(path: string, body?: object) {
  const response = await fetch(new URL(`.${path}`, window.location.href), {method: body ? 'POST' : 'GET', headers: getJsonHeaders(), ...(body ? {body: JSON.stringify(body)} : {})});
  if (!response.ok) throw new Error(`${path}: ${await response.text()}`);
  return response.json();
 }
 async function refresh() {
  try {
   const results = await Promise.all([request('/models'), request('/v1/images/status'), request('/v1/videos/status'), request('/v1/diffusion/training/jobs')]);
   models = results[0].data ?? []; image = results[1]; video = results[2]; jobs = results[3].jobs ?? results[3].data ?? [];
   error = '';
  } catch (e) { error = e instanceof Error ? e.message : String(e); }
 }
 async function action(path: string, body: object, message: string) {
  if (!confirm(message)) return;
  busy = true;
  try { await request(path, body); await refresh(); }
  catch (e) { error = e instanceof Error ? e.message : String(e); }
  finally { busy = false; }
 }
 async function restart(model: string) {
  if (!confirm(`Restart ${model}? Active requests on this model will be interrupted.`)) return;
  busy = true;
  try {
   await request('/models/unload', {model});
   const deadline = Date.now() + 120000;
   for (;;) {
    const status = await request('/models');
    const worker = status.data?.find((entry: any) => entry.id === model);
    if (!worker || worker.status?.value === 'unloaded') break;
    if (Date.now() >= deadline) throw new Error('Model did not stop within two minutes. Refresh to check its state.');
    await new Promise((resolve) => setTimeout(resolve, 1000));
   }
   await request('/models/load', {model}); await refresh();
  }
  catch (e) { error = e instanceof Error ? e.message : String(e); }
  finally { busy = false; }
 }
 onMount(() => { void refresh(); const timer = setInterval(() => { if (!busy) void refresh(); }, 5000); return () => clearInterval(timer); });
</script>
<svelte:head><title>Administration</title></svelte:head>
<main class="mx-auto w-full max-w-5xl overflow-auto p-6 space-y-6">
 <div class="flex items-center justify-between"><h1 class="text-2xl font-semibold">Administration</h1><Button onclick={refresh} disabled={busy}>Refresh</Button></div>
 {#if error}<p role="alert" class="text-destructive">{error}</p>{/if}
 <section class="rounded-lg border p-4 space-y-3"><h2 class="text-lg font-medium">Generation jobs</h2>
  <div class="flex items-center justify-between"><span>Images: {image.is_generating ? `running, step ${image.current_step}/${image.total_steps}` : 'idle'}</span><Button disabled={busy || !image.is_generating} onclick={() => action('/v1/images/cancel', {}, 'Stop the active image generation?')}>Stop image job</Button></div>
  <div class="flex items-center justify-between"><span>Videos: {video.is_generating ? `running, step ${video.current_step}/${video.total_steps}` : 'idle'}</span><Button disabled={busy || !video.is_generating} onclick={() => action('/v1/videos/cancel', {}, 'Stop the active video generation?')}>Stop video job</Button></div>
 </section>
 <section class="rounded-lg border p-4 space-y-3"><h2 class="text-lg font-medium">Image training jobs</h2>
 {#each jobs as job (job.id)}<div class="flex items-center justify-between gap-3"><span>{job.id} · {job.status}</span><Button disabled={busy || !['running','pending','queued'].includes(job.status)} onclick={() => action(`/v1/diffusion/training/jobs/${encodeURIComponent(job.id)}/cancel`, {}, `Stop training job ${job.id}?`)}>Stop job</Button></div>{:else}<p>No image training jobs.</p>{/each}
 </section>
 <section class="rounded-lg border p-4 space-y-3"><h2 class="text-lg font-medium">Model processes</h2>
 {#each models.filter((m) => m.status?.value === 'loaded') as model (model.id)}<div class="flex items-center justify-between gap-3"><span>{model.id}</span><div class="flex gap-2"><Button disabled={busy} onclick={() => restart(model.id)}>Restart</Button><Button disabled={busy} onclick={() => action('/models/unload', {model:model.id}, `Stop ${model.id}? Active requests will be interrupted.`)}>Stop</Button></div></div>{:else}<p>No model worker processes running.</p>{/each}
 </section>
</main>
