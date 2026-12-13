<script lang="ts">
	import { Image, Video, Wrench } from '@lucide/svelte';
	import { modelsStore } from '$lib/stores/models.svelte';
	import { isRouterMode } from '$lib/stores/server.svelte';
	import { Badge } from '$lib/components/ui/badge';
	import * as Tooltip from '$lib/components/ui/tooltip';
	import { midTruncateModel } from '$lib/utils/model-name';
	import ConfigSection from './ConfigSection.svelte';

	/**
	 * WHAT THE MODEL CAN ACTUALLY DO, on the same panel as everything else.
	 *
	 * A tool is offered to the model only when the host has something to run it
	 * with (getApiOptions gates on imageToolModel / videoToolModel), and until
	 * now the only way to know whether the chat could draw was to ask it. This
	 * lists the tools, whether each is on, and what it would render with.
	 */
	let isRouter = $derived(isRouterMode());
	let imageModel = $derived(modelsStore.imageToolModel);
	let videoModel = $derived(modelsStore.videoToolModel);

	let tools = $derived([
		{
			name: 'generate_image',
			label: 'Draw a picture',
			icon: Image,
			model: imageModel,
			off: 'No image model set, so the chat is never told this tool exists'
		},
		{
			name: 'generate_video',
			label: 'Render a clip',
			icon: Video,
			model: videoModel,
			off: 'No video model set, so the chat is never told this tool exists'
		}
	]);

	let enabled = $derived(tools.filter((t) => !!t.model).length);
</script>

{#if isRouter}
	<ConfigSection
		id="tools"
		title="Tools"
		icon={Wrench}
		badge={`${enabled}/${tools.length} on`}
		keywords="image video render draw clip generate_image generate_video"
	>
		<ul class="space-y-1.5" data-testid="tools-list">
			{#each tools as tool (tool.name)}
				<li class="flex items-start gap-2" data-testid="tool-row-{tool.name}">
					<tool.icon
						class="mt-0.5 h-3.5 w-3.5 shrink-0 {tool.model
							? 'text-foreground'
							: 'text-muted-foreground/40'}"
					/>
					<div class="min-w-0 flex-1">
						<div class="flex items-center gap-1.5">
							<span class="truncate text-xs {tool.model ? '' : 'text-muted-foreground'}">
								{tool.label}
							</span>
							<Badge
								variant={tool.model ? 'secondary' : 'outline'}
								class="h-4 shrink-0 px-1 text-[9px] font-normal"
							>
								{tool.model ? 'on' : 'off'}
							</Badge>
						</div>

						{#if tool.model}
							<!-- TRUNCATED, WITH THE WHOLE THING ON HOVER. A model file name
							     is longer than this panel and the tail is the part that
							     differs. -->
							<Tooltip.Provider delayDuration={300}>
								<Tooltip.Root>
									<!-- SHORTENED ON THE SAME RULE AS THE SELECT ABOVE. This 10px
									     label printed the whole filename while the larger,
									     interactive control two rows up truncated it: the
									     decorative line revealing what the control hid. -->
									<Tooltip.Trigger
										class="block w-full truncate text-left text-[10px] text-muted-foreground"
									>
										{midTruncateModel(tool.model, 26)}
									</Tooltip.Trigger>
									<Tooltip.Content side="left" class="max-w-xs break-all">
										{tool.model}
									</Tooltip.Content>
								</Tooltip.Root>
							</Tooltip.Provider>
						{:else}
							<p class="text-[10px] text-muted-foreground/70">{tool.off}</p>
						{/if}
					</div>
				</li>
			{/each}
		</ul>
	</ConfigSection>
{/if}
