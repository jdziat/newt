<script lang="ts">
	import ConfigSection from './ConfigSection.svelte';
	import { Activity } from '@lucide/svelte';
	import { resourceMonitorStore } from '$lib/stores/resource-monitor.svelte';
	import { chatStore } from '$lib/stores/chat.svelte';
	import { onMount } from 'svelte';

	// CONTEXT COMES FROM THE TURN, NOT FROM /slots.
	//
	// This read `/slots`, summing `n_decoded` across every slot of every
	// resident model. That field is absent on this server, so after the NaN
	// guard the panel settled on a confident "0% ctx" while the composer's own
	// stats line, four inches away, read "Context: 3871/32768 (6%)". One of
	// them was measuring the conversation and the other was measuring nothing.
	//
	// chatStore.activeProcessingState is what the composer uses: prompt plus
	// cache plus predicted tokens for THIS conversation, against the context
	// the loaded model actually has.
	let turn = $derived(chatStore.activeProcessingState);
	let ctx = $derived(
		turn && turn.contextTotal > 0 && turn.contextUsed >= 0
			? {
					used: turn.contextUsed,
					total: turn.contextTotal,
					percent: (turn.contextUsed / turn.contextTotal) * 100
				}
			: null
	);
	let health = $derived(resourceMonitorStore.health);
	let tokPerSec = $derived(resourceMonitorStore.lastTokPerSec);
	let sys = $derived(resourceMonitorStore.system);

	// With no turn yet there is no context to report, and the panel said
	// nothing at all. Device memory is the next most useful fact about a host.
	let vramBadge = $derived.by(() => {
		const gpu = sys?.devices?.find((d) => d.gpu && d.memory_total_bytes > 0);
		if (!gpu) return undefined;
		const used = gpu.memory_total_bytes - gpu.memory_free_bytes;
		return `${Math.round((used / gpu.memory_total_bytes) * 100)}% vram`;
	});

	/** Bytes as GiB, one decimal, which is the resolution a person reads. */
	function gib(bytes: number): string {
		return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
	}

	onMount(() => {
		resourceMonitorStore.startPolling(5000);
		return () => resourceMonitorStore.stopPolling();
	});
</script>

<ConfigSection
	id="resources"
	title="Resources"
	icon={Activity}
	defaultOpen={false}
	badge={ctx ? `${Math.round(ctx.percent)}% ctx` : vramBadge}
	keywords="context memory tokens per second health"
>
	<!-- Server status -->
	{#if health}
		<div class="flex items-center gap-1.5 text-[10px]">
			<span
				class="h-1.5 w-1.5 rounded-full {health.status === 'ok'
					? 'bg-green-500'
					: 'bg-yellow-500'}"
			></span>
			<span class="text-muted-foreground">
				{health.status === 'ok' ? 'Server OK' : health.status}
			</span>
			{#if health.slots_idle !== undefined}
				<span class="text-muted-foreground/70">
					{health.slots_idle} idle / {(health.slots_idle ?? 0) + (health.slots_processing ?? 0)} slots
				</span>
			{/if}
		</div>
	{/if}

	<!-- Context usage bar -->
	{#if ctx}
		<div class="space-y-0.5">
			<div class="flex items-center justify-between text-[10px] text-muted-foreground">
				<span>Context</span>
				<span class="tabular-nums">{ctx.used.toLocaleString()} / {ctx.total.toLocaleString()}</span>
			</div>
			<div class="h-1.5 w-full overflow-hidden rounded-full bg-muted">
				<div
					class="h-full rounded-full transition-all duration-300 {ctx.percent > 90
						? 'bg-destructive'
						: ctx.percent > 70
							? 'bg-yellow-500'
							: 'bg-primary'}"
					style="width: {Math.min(100, ctx.percent)}%"
				></div>
			</div>
		</div>
	{/if}

	<!-- DEVICE MEMORY, PER DEVICE. This fleet has CUDA, ROCm and Vulkan hosts,
	     and a machine can register a non-CUDA GPU first, so reporting "the GPU"
	     would describe the wrong card on some of them. -->
	{#each sys?.devices ?? [] as dev (dev.name)}
		{#if dev.gpu && dev.memory_total_bytes > 0}
			{@const used = dev.memory_total_bytes - dev.memory_free_bytes}
			{@const pct = (used / dev.memory_total_bytes) * 100}
			<div class="space-y-0.5" data-testid="device-memory">
				<div class="flex items-center justify-between text-[10px] text-muted-foreground">
					<span class="truncate" title={dev.description || dev.name}>{dev.name}</span>
					<span class="tabular-nums">{gib(used)} / {gib(dev.memory_total_bytes)}</span>
				</div>
				<div class="h-1.5 w-full overflow-hidden rounded-full bg-muted">
					<div
						class="h-full rounded-full transition-all duration-300 {pct > 90
							? 'bg-destructive'
							: pct > 70
								? 'bg-yellow-500'
								: 'bg-primary'}"
						style="width: {Math.min(100, pct)}%"
					></div>
				</div>
			</div>
		{/if}
	{/each}

	<!-- HOST MEMORY AND LOAD, absent rather than zeroed when /proc is not there. -->
	{#if sys?.host?.memory_total_bytes}
		<div class="flex items-center justify-between text-[10px] text-muted-foreground">
			<span>Host memory</span>
			<span class="tabular-nums">
				{gib((sys.host.memory_total_bytes ?? 0) - (sys.host.memory_available_bytes ?? 0))} / {gib(
					sys.host.memory_total_bytes ?? 0
				)}
			</span>
		</div>
	{/if}
	{#if sys?.host?.load_1m !== undefined}
		<div class="flex items-center justify-between text-[10px] text-muted-foreground">
			<span>Load (1m)</span>
			<!-- A run queue, not a percentage, and not dressed up as one. -->
			<span class="tabular-nums">
				{sys.host.load_1m.toFixed(2)}{sys.host.cpu_count ? ` of ${sys.host.cpu_count} cpus` : ''}
			</span>
		</div>
	{/if}

	<!-- Tokens per second -->
	{#if tokPerSec !== null}
		<div class="flex items-center justify-between text-[10px] text-muted-foreground">
			<span>Last gen speed</span>
			<span class="tabular-nums">{tokPerSec.toFixed(1)} tok/s</span>
		</div>
	{/if}

	{#if !health && !ctx && tokPerSec === null && !sys}
		<p class="text-[10px] text-muted-foreground/70">Connecting...</p>
	{/if}
</ConfigSection>
