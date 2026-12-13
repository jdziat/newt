<script lang="ts">
	import * as Tooltip from '$lib/components/ui/tooltip';
	import AppRail from '$lib/components/app/navigation/AppRail.svelte';

	// Forward all props to AppRail; the harness only supplies the Tooltip.Provider
	// context that the real +layout.svelte provides at runtime.
	let props = $props();
</script>

<Tooltip.Provider>
	<AppRail {...props} />
</Tooltip.Provider>
