<script lang="ts">
	/**
	 * "N non-chat models hidden", with the server's own reason for each.
	 *
	 * P2-7. The picker withholds artifacts the SERVER classified as embedders,
	 * projectors or diffusion models. Withholding them silently would replace one
	 * confusing list (27 filenames) with a different confusion (a model that is
	 * installed, loadable through the API, and absent from the UI with no
	 * explanation). So the count is always visible and each reason is one
	 * disclosure away.
	 *
	 * Its own component rather than inline markup because the picker's list lives
	 * inside a portalled popover, which a component test cannot mount — this can
	 * be rendered and queried as real DOM on its own.
	 */
	import { EyeOff } from '@lucide/svelte';
	import type { TriagedModels, ClassifiableModel } from '$lib/utils/model-kind';

	let {
		hidden
	}: {
		hidden: TriagedModels<ClassifiableModel & { name?: string }>['hidden'];
	} = $props();

	let expanded = $state(false);
</script>

{#if hidden.length > 0}
	<div class="my-1 h-px bg-border"></div>
	<button
		type="button"
		data-testid="model-picker-hidden-toggle"
		class="flex w-full items-center gap-1.5 px-4 py-2 text-left text-xs text-muted-foreground hover:bg-muted"
		aria-expanded={expanded}
		onclick={(e) => {
			e.stopPropagation();
			expanded = !expanded;
		}}
	>
		<EyeOff class="h-3.5 w-3.5" />
		{hidden.length} non-chat {hidden.length === 1 ? 'model' : 'models'} hidden
	</button>
	{#if expanded}
		<ul class="px-4 pb-2" data-testid="model-picker-hidden-list">
			{#each hidden as entry (entry.model.id)}
				<li class="border-b py-1.5 last:border-b-0">
					<p class="truncate text-xs font-medium text-muted-foreground">
						{entry.model.name || entry.model.id}
						<span class="ml-1 rounded bg-muted px-1 text-[10px]">{entry.label}</span>
					</p>
					<p class="text-[11px] leading-tight text-muted-foreground/80">{entry.reason}</p>
				</li>
			{/each}
		</ul>
	{/if}
{/if}
