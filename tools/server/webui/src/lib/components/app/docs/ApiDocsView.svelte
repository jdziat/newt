<script lang="ts">
	import { mode } from 'mode-watcher';
	import { browser } from '$app/environment';

	let iframeError = $state(false);

	let currentTheme = $derived(mode.current === 'dark' ? 'dark' : 'light');
	let iframeSrc = $derived(`/docs?theme=${currentTheme}`);
</script>

<div class="relative flex h-full w-full flex-col overflow-hidden">
	{#if iframeError}
		<div class="flex h-full items-center justify-center">
			<p class="text-muted-foreground text-sm">
				Unable to load embedded docs.
				<a href="/openapi.json" class="text-primary underline">View openapi.json directly</a>
			</p>
		</div>
	{:else}
		<iframe
			title="API documentation"
			src={iframeSrc}
			class="h-full w-full flex-1 border-0"
			onerror={() => (iframeError = true)}
		></iframe>
		{#if browser && !iframeError}
			<p class="sr-only">
				If the embedded docs do not load,
				<a href="/openapi.json">view openapi.json directly</a>
			</p>
		{/if}
	{/if}
</div>
