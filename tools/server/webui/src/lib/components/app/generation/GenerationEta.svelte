<script lang="ts">
	import { Clock, Hourglass } from '@lucide/svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import { formatDuration, formatEtaBand } from '$lib/utils/render-eta';

	/**
	 * ELAPSED TIME AND AN ETA (P2-1).
	 *
	 * Both reviewers, on different hosts, recorded the same thing: a render that
	 * takes between three and fifteen minutes, showing a percentage and nothing
	 * else. There was no way to tell a slow render from a hung one, and the page
	 * held every input needed to say.
	 *
	 * What is deliberately NOT here:
	 *
	 *  * A single number. The estimate is a band, and the band is wide early and
	 *    narrow late (see bandWidth in render-eta.ts). "4:12 remaining" would be
	 *    a third significant figure nobody measured.
	 *  * An estimate before there is evidence for one. Until this render has
	 *    made measurable progress, or this model has finished a render before,
	 *    the ETA line is absent and the elapsed clock stands alone. That is a
	 *    true statement; "about 5 minutes" from nothing is not.
	 *  * A clock on an adopted render. A job that was already running when this
	 *    page loaded has no start time this client can see, so it says so
	 *    instead of counting up from a zero it invented.
	 */
	let active = $derived(activityStore.activeGeneration);
	let elapsed = $derived(activityStore.elapsedMs);
	let eta = $derived(activityStore.currentEta);

	// ── AN EXPIRED BAND STOPS CLAIMING (review finding 9) ────────────────────
	//
	// The band is a deadline counted down against the clock, and revisions only
	// fire on a progress event. So a render whose server stops reporting used to
	// pin at "~0:00 left" indefinitely -- a countdown that has run out is not an
	// estimate of zero, it is an estimate that has expired, and saying "any
	// moment now" for ten minutes is the same class of lie as no clock at all.
	let expired = $derived(!!eta && eta.highSeconds <= 0);
</script>

{#if active}
	<div
		class="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground"
		data-testid="generation-eta"
	>
		<span class="inline-flex items-center gap-1.5">
			<Clock class="h-3.5 w-3.5" />
			{#if elapsed === null}
				<span data-testid="eta-elapsed">started before this page loaded</span>
			{:else}
				<span class="tabular-nums" data-testid="eta-elapsed">
					{formatDuration(elapsed / 1000)} elapsed
				</span>
			{/if}
		</span>

		{#if eta && !expired}
			<span class="inline-flex items-center gap-1.5">
				<Hourglass class="h-3.5 w-3.5" />
				<span class="tabular-nums" data-testid="eta-remaining" data-basis={eta.basis}>
					{formatEtaBand(eta)}
				</span>
				<!--
					THE BASIS IS SHOWN, because the three are not equally good and
					the user is entitled to weigh them. An estimate carried over
					from previous renders of this model is a different claim from
					one measured on the render in front of them.
				-->
				<span class="opacity-70">
					{#if eta.basis === 'history'}
						(from past renders of this model)
					{:else if eta.basis === 'blend'}
						(past renders, adjusting)
					{:else}
						(measured on this render)
					{/if}
				</span>
			</span>
		{:else if expired}
			<span class="inline-flex items-center gap-1.5 opacity-70" data-testid="eta-expired">
				<Hourglass class="h-3.5 w-3.5" />
				running longer than estimated
			</span>
		{:else}
			<span class="inline-flex items-center gap-1.5 opacity-70" data-testid="eta-unknown">
				<Hourglass class="h-3.5 w-3.5" />
				estimating…
			</span>
		{/if}
	</div>
{/if}
