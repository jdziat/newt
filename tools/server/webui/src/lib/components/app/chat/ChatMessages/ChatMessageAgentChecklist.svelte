<script lang="ts">
	import { Check, Loader2, Minus, X } from '@lucide/svelte';
	import { attemptHistory, parseAgentState } from '$lib/services/agent-loop';

	interface Props {
		/** The serialized AgentRunState from the message. */
		agent?: string;
		/** True while the turn is still running, so the header spins. */
		live?: boolean;
	}

	let { agent, live = false }: Props = $props();

	/** What the run stopped for, in words, when it was not simply satisfied. */
	const REASONS: Record<string, string> = {
		satisfied: 'met',
		'no-progress': 'stopped: the same revision came back twice',
		unparseable: 'stopped: the render failed and was not explained',
		unverified: 'delivered, not self-checked',
		'tool-failing': 'stopped: the render kept failing',
		blind: 'judged from the tool result, since this model cannot see what it made',
		ceiling: 'stopped at the attempt limit',
		aborted: 'stopped by you'
	};

	const LABEL: Record<string, string> = { yes: 'met', no: 'not met', none: 'not judged' };
	const key = (met: boolean | null) => (met === true ? 'yes' : met === false ? 'no' : 'none');

	/** The one word that goes in the header pill, per stop reason. */
	const VERDICT: Record<string, string> = {
		satisfied: 'met',
		'no-progress': 'stalled',
		unparseable: 'unreadable',
		unverified: 'unchecked',
		'tool-failing': 'failed',
		blind: 'unseen',
		ceiling: 'gave up',
		aborted: 'stopped'
	};

	/** Green for a clean finish, amber for a hedge, red for a failure. */
	const TONE: Record<string, string> = {
		satisfied:
			'border-green-600/30 bg-green-600/10 text-green-700 dark:border-green-400/30 dark:bg-green-400/10 dark:text-green-400',
		'no-progress': 'border-amber-600/30 bg-amber-600/10 text-amber-700 dark:text-amber-400',
		ceiling: 'border-amber-600/30 bg-amber-600/10 text-amber-700 dark:text-amber-400',
		unverified: 'border-border bg-muted text-muted-foreground',
		blind: 'border-border bg-muted text-muted-foreground',
		aborted: 'border-border bg-muted text-muted-foreground',
		unparseable: 'border-destructive/30 bg-destructive/10 text-destructive',
		'tool-failing': 'border-destructive/30 bg-destructive/10 text-destructive'
	};

	let state = $derived(parseAgentState(agent));
	let rows = $derived(state ? attemptHistory(state) : []);
	let attempts = $derived(state?.results.length ?? 0);
	let stopped = $derived(state?.stopped);
	/** Anything but a clean finish is worth reading, so it is not whispered. */
	let notable = $derived(!!stopped && stopped !== 'satisfied' && stopped !== 'unverified');

	// THE VERDICT IS THE HEADLINE, NOT THE FOOTNOTE. It used to render at 12px
	// muted grey below four criteria rows, the least-scanned pixel in the card,
	// while being the single most important fact of the turn. It now sits in the
	// header beside the goal; the footer keeps only the prose that explains an
	// unhappy ending.
	let tries = $derived(`${attempts} ${attempts === 1 ? 'attempt' : 'attempts'}`);
	let pill = $derived(
		stopped
			? `${VERDICT[stopped] ?? stopped} \u00b7 ${tries}`
			: attempts > 0
				? tries
				: null
	);
	let pillTone = $derived(
		(stopped && TONE[stopped]) || 'border-border bg-muted text-muted-foreground'
	);

	/** Colour only, for the headline sentence: no border, no fill. */
	const SENTENCE_TONE: Record<string, string> = {
		satisfied: 'text-green-700 dark:text-green-400',
		'no-progress': 'text-amber-700 dark:text-amber-400',
		ceiling: 'text-amber-700 dark:text-amber-400',
		unparseable: 'text-destructive',
		'tool-failing': 'text-destructive'
	};
	let verdictTone = $derived((stopped && SENTENCE_TONE[stopped]) || 'text-foreground');

	let verdictSentence = $derived(
		stopped === 'satisfied'
			? attempts === 1
				? 'Met on the first attempt'
				: `Met after ${attempts} attempts`
			: stopped
				? `${(VERDICT[stopped] ?? stopped).replace(/^./, (m) => m.toUpperCase())}, ${tries}`
				: attempts > 0
					? tries
					: null
	);
	let footer = $derived(notable && stopped ? REASONS[stopped] : null);
</script>

{#if state?.goal && rows.length > 0}
	<div
		class="mb-2 rounded-lg bg-muted/40 px-3 py-2.5 text-xs"
		data-testid="agent-checklist"
	>
			<!-- THE VERDICT IS THE FIRST LINE, as a sentence. A pill parked at the
			     right terminus of the goal line moved it from the footer to the
			     gutter, not to the headline. The goal is context the reader
			     already has; the verdict is the fact they came for. -->
			{#if verdictSentence && !live}
				<p class="mb-1 text-[13px] font-semibold leading-snug {verdictTone}" data-testid="agent-verdict">
					{verdictSentence}
				</p>
			{/if}

		<div class="mb-2 flex items-start gap-2">
			<p class="min-w-0 flex-1 text-xs leading-snug text-muted-foreground">
				{state.goal.goal}
			</p>
			<!-- ONE SPINNER FOR ONE ACTIVITY. Six spinning rows implied six checks
			     running at once; a single render is happening. -->
			{#if live}
				<Loader2 class="mt-0.5 h-3.5 w-3.5 shrink-0 animate-spin text-muted-foreground" />
			{/if}
		</div>

		<ul class="space-y-1.5">
			{#each rows as row (row.id)}
				{@const latest = row.attempts.filter((a) => a !== null).at(-1) ?? null}
				<li data-testid="agent-criterion">
					<div class="flex items-start gap-2">
						<!-- THE SHAPE OF THE RUN, one pip per attempt. A criterion that
						     passed, broke on a revision and passed again used to render
						     exactly like one that passed first time. -->
						<span
							class="mt-0.5 flex shrink-0 items-center gap-0.5"
							data-testid="agent-pips"
							aria-hidden="true"
						>
							{#each row.attempts as met, i (i)}
								{#if met === true}
									<Check class="h-3.5 w-3.5 text-green-600 dark:text-green-400" />
								{:else if met === false}
									<X class="h-3.5 w-3.5 text-destructive" />
								{:else}
									<Minus class="h-3.5 w-3.5 text-muted-foreground/40" />
								{/if}
							{/each}
							{#if row.attempts.length === 0}
								<Minus class="h-3.5 w-3.5 text-muted-foreground/40" />
							{/if}
						</span>

						<span
							class="min-w-0 flex-1 {latest === true ? 'text-muted-foreground' : 'text-foreground'}"
						>
							{row.text}
							<span class="sr-only">
								, {LABEL[key(latest)]}{row.attempts.length > 1
									? ` after ${row.attempts.length} attempts`
									: ''}
							</span>
						</span>
					</div>

					<!-- THE NOTE GETS ITS OWN LINE. Inline in parentheses, a critique and
					     the thing it criticises ran together into one sentence. -->
					{#if row.note}
						<p class="ml-[1.375rem] mt-0.5 line-clamp-2 text-[11px] text-muted-foreground">
							{row.note}
						</p>
					{/if}
				</li>
			{/each}
		</ul>

		{#if footer}
			<p class="mt-2 text-xs text-foreground" data-testid="agent-footer">
				{footer}
			</p>
		{/if}
	</div>
{/if}
