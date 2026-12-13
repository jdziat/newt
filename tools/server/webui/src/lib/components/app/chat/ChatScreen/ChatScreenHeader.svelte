<script lang="ts">
	import { Settings, PanelRight } from '@lucide/svelte';
	import { DialogChatSettings } from '$lib/components/app';
	import { Button } from '$lib/components/ui/button';
	import { chatConfigSidebarStore } from '$lib/stores/chat-config-sidebar.svelte';

	let settingsOpen = $state(false);

	function toggleSettings() {
		settingsOpen = true;
	}

	function toggleConfigSidebar() {
		chatConfigSidebarStore.toggle();
	}
</script>

<!-- A SOLID BAND, NOT A TINT.
     At 40% background with a blur, message text slid under the toggles and
     stayed legible enough to read and wrong enough to misread as UI copy. The
     band is opaque for its own height and fades out over the 24px below it, so
     text disappears before it reaches the buttons instead of ghosting through
     them. -->
<header
	class="pointer-events-none absolute top-0 right-0 left-0 z-50 flex h-14 items-center justify-end bg-background px-4
	       after:pointer-events-none after:absolute after:top-full after:right-0 after:left-0 after:h-6
	       after:bg-gradient-to-b after:from-background after:to-transparent after:content-['']"
>
	<div class="pointer-events-auto flex items-center space-x-2">
		<!-- Settings dialog (mobile fallback) -->
		<Button variant="ghost" size="sm" onclick={toggleSettings} class="md:hidden">
			<Settings class="h-4 w-4" />
		</Button>
		<!-- Config sidebar toggle (desktop) -->
		<Button
			variant="ghost"
			size="sm"
			onclick={toggleConfigSidebar}
			class="hidden md:inline-flex"
			title="Toggle config sidebar (Ctrl+.)"
		>
			<PanelRight class="h-4 w-4" />
		</Button>
	</div>
</header>

<DialogChatSettings open={settingsOpen} onOpenChange={(open) => (settingsOpen = open)} />
