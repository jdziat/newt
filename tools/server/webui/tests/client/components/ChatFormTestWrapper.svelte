<script lang="ts">
	import type { ComponentProps } from 'svelte';
	import * as Tooltip from '$lib/components/ui/tooltip';
	import ChatForm from '$lib/components/app/chat/ChatForm/ChatForm.svelte';
	let { uploadedFiles = $bindable([]), ...props }: ComponentProps<typeof ChatForm> = $props();
</script>

<Tooltip.Provider>
	<ChatForm {...props} bind:uploadedFiles />
</Tooltip.Provider>
