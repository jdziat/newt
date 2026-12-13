<script lang="ts">
	import * as Tooltip from '$lib/components/ui/tooltip';
	import AppRail from '$lib/components/app/navigation/AppRail.svelte';
	import GenerationActivityBar from '$lib/components/app/generation/GenerationActivityBar.svelte';

	// Mirrors the shell contract of `src/routes/+layout.svelte`: one full-viewport
	// flex row carrying `data-app-shell`, the rail inside it, the generation
	// activity bar fixed on top of everything.
	//
	// The reservation itself lives in `src/app.css` (the `[data-app-shell]` rule)
	// and in `GenerationActivityBar` (which measures itself into
	// `--activity-bar-height`). NOTHING about it is duplicated here, so this
	// harness cannot make the test pass by containing the fix. The companion
	// assertion in the test reads `+layout.svelte` to prove the real shell
	// carries the attribute this harness stands in for.
</script>

<div data-app-shell class="flex h-screen w-full">
	<Tooltip.Provider>
		<AppRail currentMode="chat" />
	</Tooltip.Provider>
</div>

<GenerationActivityBar />
