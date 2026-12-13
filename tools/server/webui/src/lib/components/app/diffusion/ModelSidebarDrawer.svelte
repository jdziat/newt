<script lang="ts">
	import { SlidersHorizontal } from '@lucide/svelte';
	import { diffusionDisplayName } from '$lib/utils/model-names';
	import * as Sheet from '$lib/components/ui/sheet';
	import Button from '$lib/components/ui/button/button.svelte';
	import DiffusionModelSidebar from './DiffusionModelSidebar.svelte';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';

	/**
	 * THE MODEL SIDEBAR AS A DRAWER, FOR NARROW VIEWPORTS (P2-4).
	 *
	 * Both reviewers measured the same thing at 390 px: `flex h-full` with a
	 * fixed-width sidebar left the main column around 40 px wide -- the sidebar
	 * took roughly 70% of the viewport and the prompt box collapsed to a sliver.
	 * The page was not merely cramped, it was unusable.
	 *
	 * The fix is the pattern this codebase already uses for its chat sidebar:
	 * below `md` the sidebar is not laid out at all and this button opens the
	 * same component inside a Sheet. Nothing about the sidebar itself changes,
	 * so there is one implementation of the model controls and not two that can
	 * drift.
	 *
	 * The trigger names the loaded model rather than saying "Models", because on
	 * the narrow layout that is the only place the selection is visible at all --
	 * a button that hides which model is loaded would trade one problem for
	 * another.
	 */
	interface Props {
		mode: 'image' | 'video';
	}

	let { mode }: Props = $props();

	let open = $state(false);

	let loaded = $derived(
		mode === 'image' ? diffusionModelsStore.loadedImageModel : diffusionModelsStore.loadedVideoModel
	);

	// P3-6: the third copy of the strip regex. Shared now.
	let shortName = $derived(loaded ? diffusionDisplayName(loaded) : null);
</script>

<Sheet.Root bind:open>
	<Sheet.Trigger>
		{#snippet child({ props })}
			<Button
				{...props}
				variant="outline"
				size="sm"
				class="max-w-[38vw] gap-1.5"
				data-testid="model-drawer-trigger"
				aria-label={shortName ? `Models — ${shortName} loaded` : 'Models — none loaded'}
			>
				<SlidersHorizontal class="h-4 w-4 shrink-0" />
				<span class="truncate text-xs">{shortName ?? 'Models'}</span>
			</Button>
		{/snippet}
	</Sheet.Trigger>

	<Sheet.Content side="right" class="w-[88vw] max-w-sm p-0 sm:max-w-sm">
		<Sheet.Header class="px-4 pt-4">
			<Sheet.Title>Models</Sheet.Title>
			<Sheet.Description class="text-xs">
				The model, VAE, LoRA, ControlNet and IP-Adapter for {mode} generation.
			</Sheet.Description>
		</Sheet.Header>
		<!--
			`min-h-0` and `flex-1` so the sidebar's own internal scroll area works
			inside the sheet instead of overflowing it. Without both, a host with
			many models renders a list the user cannot reach the bottom of.
		-->
		<div class="flex min-h-0 flex-1" data-testid="model-drawer-body">
			<DiffusionModelSidebar {mode} inDrawer />
		</div>
	</Sheet.Content>
</Sheet.Root>
