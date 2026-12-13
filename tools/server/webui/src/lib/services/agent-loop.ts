/**
 * THE AGENT LOOP'S DECISIONS, APART FROM ITS EFFECTS.
 *
 * A chat turn used to be: ask, render one picture, acknowledge it, stop. The
 * model never saw what it made and could not try again. This module is the
 * state machine that turns that into ACT -> EXECUTE -> REFLECT, repeated until
 * the model's own acceptance criteria are met.
 *
 * Everything here is PURE: no Svelte, no fetch, no store. The driver in
 * chat.svelte.ts performs the effects and hands the results back. That split is
 * what makes the loop testable without a GPU, and it is where the rules that
 * must not rot live:
 *
 *   - A request that carries a `role:'tool'` message is a REFLECT turn and
 *     keeps `tool_choice:'none'`. Measured 2026-09-15: without it gemma-4-26B
 *     hallucinates a `dalle.text2im` block. `decideNextStep` never returns an
 *     act step for such a request, and a unit test pins that.
 *   - Every parser returns null on malformed input and never throws, the same
 *     contract parseImageToolCall keeps, because a model that emits rubbish
 *     must leave the transcript intact rather than take the tab down.
 */
import type { ApiChatMessageData, ApiChatMessageContentPart } from '$lib/types/api';
import type { DatabaseMessage } from '$lib/types/database';

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

/** One thing the finished work has to be true of, named so it can be ticked. */
export interface AgentCriterion {
	id: string;
	text: string;
}

/** What the model committed to at the start of the turn. */
export interface AgentGoal {
	goal: string;
	criteria: AgentCriterion[];
}

/** One criterion's verdict on one attempt. */
export interface AgentCriterionCheck {
	id: string;
	met: boolean;
	/** Why not, in the model's words. Only meaningful when `met` is false. */
	note?: string;
}

/** What the model said after looking at what it made. */
export interface AgentCheck {
	criteria: AgentCriterionCheck[];
	verdict: 'done' | 'revise';
	/** The replacement prompt, when the verdict is `revise`. */
	revision?: string;
}

/** A tool result as the loop sees it: the JSON string plus what it produced. */
export interface AgentToolResult {
	/** The tool message's content, which is `{"status":"ok"|"error",...}`. */
	toolContent: string;
	/** A `data:` URL, present only when something was actually rendered. */
	artifactDataUrl?: string;
	/** Which tool ran, for the checklist and for narrowing the next act turn. */
	toolName: string;
}

export interface AgentRunState {
	goal: AgentGoal | null;
	/** Serialized tool calls from the most recent act turn, or ''. */
	toolCalls: string;
	results: AgentToolResult[];
	checks: AgentCheck[];
	/** Completed act+execute+reflect cycles. */
	turn: number;
	ceiling: number;
	/**
	 * True when the judge cannot see what was made: a text-only model, or a
	 * video, which no converter turns into something a model can read. A blind
	 * run stops after one successful render rather than guessing forever.
	 */
	blind: boolean;
	/** How many execute steps have closed; a turn may contain several renders. */
	batches?: number;
	/**
	 * The tool names this turn was offered, so the act step can name one the
	 * goal still needs. Without it the instruction could only say "call a
	 * tool", which is what a model that has already drawn a picture reads as
	 * "draw another one".
	 */
	tools?: string[];
	/** Set once the loop is done; the reason is shown and stored. */
	stopped?: AgentStopReason;
}

export type AgentStopReason =
	| 'satisfied'
	| 'no-progress'
	| 'unparseable'
	| 'tool-failing'
	| 'blind'
	| 'unverified'
	| 'ceiling'
	| 'no-goal'
	| 'aborted';

export type AgentStep =
	| { kind: 'execute'; toolCalls: string }
	| { kind: 'reflect' }
	| { kind: 'act'; toolName: string; instruction: string }
	| { kind: 'stop'; reason: AgentStopReason };

/** What the judge is allowed to be shown, from the model's own modalities. */
export interface AgentMedia {
	images: boolean;
}

// ─────────────────────────────────────────────────────────────────────────────
// Blocks
// ─────────────────────────────────────────────────────────────────────────────

const GOAL_FENCE = 'agent-goal';
const REPORT_FENCE = 'agent-report';
const CHECK_FENCE = 'agent-check';

/**
 * The judge speaks on the turn where tool calling is FORBIDDEN, so it cannot be
 * a tool call: it is a fenced block in the assistant's content. This finds the
 * LAST one, so a model that restates itself is read at its final word.
 */
function lastFencedBlock(text: string, fence: string): string | null {
	if (!text) return null;
	const re = new RegExp('```' + fence + '\\s*\\n([\\s\\S]*?)```', 'g');
	let match: RegExpExecArray | null;
	let found: string | null = null;
	while ((match = re.exec(text)) !== null) found = match[1];
	return found;
}

function parseJsonObject(raw: string | null): Record<string, unknown> | null {
	if (!raw) return null;
	try {
		const value = JSON.parse(raw);
		return value && typeof value === 'object' && !Array.isArray(value)
			? (value as Record<string, unknown>)
			: null;
	} catch {
		return null;
	}
}

/** The goal and its criteria, or null. Never throws. */
export function parseAgentGoalBlock(content: string): AgentGoal | null {
	const obj = parseJsonObject(lastFencedBlock(content, GOAL_FENCE));
	if (!obj) return null;
	const goal = typeof obj.goal === 'string' ? obj.goal.trim() : '';
	const rawCriteria = Array.isArray(obj.criteria) ? obj.criteria : [];
	const criteria: AgentCriterion[] = [];
	for (const entry of rawCriteria) {
		if (!entry || typeof entry !== 'object') continue;
		const c = entry as Record<string, unknown>;
		const id = typeof c.id === 'string' ? c.id.trim() : '';
		const text = typeof c.text === 'string' ? c.text.trim() : '';
		if (id && text) criteria.push({ id, text });
	}
	// A goal with no criteria is not a judge: there would be nothing to stop on.
	if (!goal || criteria.length === 0) return null;
	return { goal, criteria };
}

/** One attempt's verdict, or null. Never throws. */
export function parseAgentCheckBlock(content: string): AgentCheck | null {
	const obj = parseJsonObject(lastFencedBlock(content, CHECK_FENCE));
	if (!obj) return null;
	const rawCriteria = Array.isArray(obj.criteria) ? obj.criteria : [];
	const criteria: AgentCriterionCheck[] = [];
	for (const entry of rawCriteria) {
		if (!entry || typeof entry !== 'object') continue;
		const c = entry as Record<string, unknown>;
		const id = typeof c.id === 'string' ? c.id.trim() : '';
		if (!id) continue;
		criteria.push({
			id,
			met: c.met === true,
			...(typeof c.note === 'string' && c.note.trim() ? { note: c.note.trim() } : {})
		});
	}
	if (criteria.length === 0) return null;
	const verdict = obj.verdict === 'done' ? 'done' : 'revise';
	const revision = typeof obj.revision === 'string' ? obj.revision.trim() : '';
	return { criteria, verdict, ...(revision ? { revision } : {}) };
}

/**
 * ONE BLOCK CARRYING BOTH HALVES.
 *
 * Observed with Gemma-4-E4B: asked for an agent-goal
 * block and an agent-check block in one reply it writes the first, then the
 * bare word "done" as prose. Asked for one block it writes one block. The goal
 * half is optional so the same shape serves every later turn.
 */
export function parseAgentReport(content: string): {
	goal: AgentGoal | null;
	check: AgentCheck | null;
} {
	const obj = parseJsonObject(lastFencedBlock(content, REPORT_FENCE));
	if (!obj) {
		// Older two-block replies, and anything that still writes them.
		return { goal: parseAgentGoalBlock(content), check: parseAgentCheckBlock(content) };
	}

	const rawCriteria = Array.isArray(obj.criteria) ? obj.criteria : [];
	const criteria: AgentCriterion[] = [];
	const verdicts: AgentCriterionCheck[] = [];
	for (const entry of rawCriteria) {
		if (!entry || typeof entry !== 'object') continue;
		const c = entry as Record<string, unknown>;
		const id = typeof c.id === 'string' ? c.id.trim() : '';
		if (!id) continue;
		const text = typeof c.text === 'string' ? c.text.trim() : '';
		if (text) criteria.push({ id, text });
		if ('met' in c) {
			verdicts.push({
				id,
				met: c.met === true,
				...(typeof c.note === 'string' && c.note.trim() ? { note: c.note.trim() } : {})
			});
		}
	}

	const goalText = typeof obj.goal === 'string' ? obj.goal.trim() : '';
	const goal = goalText && criteria.length > 0 ? { goal: goalText, criteria } : null;
	const revision = typeof obj.revision === 'string' ? obj.revision.trim() : '';
	const check =
		verdicts.length > 0
			? {
					criteria: verdicts,
					verdict: obj.verdict === 'done' ? ('done' as const) : ('revise' as const),
					...(revision ? { revision } : {})
				}
			: null;
	return { goal, check };
}

/**
 * Remove the loop's own blocks from what the user reads. Runs in the store
 * before the text reaches the database or the markdown renderer, so a
 * transcript never shows the machinery. A fence that is not ours is left
 * alone, which is why this matches the two names rather than "any fence".
 */
export function stripAgentBlocks(content: string): string {
	if (!content) return content;
	const re = new RegExp(
		'```(?:' + GOAL_FENCE + '|' + CHECK_FENCE + '|' + REPORT_FENCE + ')\\s*\\n[\\s\\S]*?```',
		'g'
	);
	return content.replace(re, '').replace(/\n{3,}/g, '\n\n').trim();
}

/**
 * A Hermes 2 Pro model under `tool_choice: none` emits its tool call as VISIBLE
 * TEXT: the handler still claims the request (common/chat.cpp:3331) and the
 * parser appends the raw markup to content (common/chat-parser.cpp:1138). Every
 * reflect turn is a `none` turn, so the loop would surface that markup on every
 * iteration. The server fix is separate; this keeps it out of the transcript
 * meanwhile.
 */
/**
 * The wrappers a model emits when its tool grammar leaks into visible text.
 * Matched pairs first; whatever is left opens a call that never closed.
 */
const TOOL_CALL_PAIRS: RegExp[] = [
	/<tool_call>[\s\S]*?<\/tool_call>/g,
	/<\|tool_call>[\s\S]*?<tool_call\|>/g,
	/<function=[\s\S]*?<\/function>/g
];

/** An opener with no partner: everything from it to the end of the text is markup. */
const TOOL_CALL_OPENERS = /(?:<tool_call>|<\|tool_call>|<function=)[\s\S]*$/;

/** A fenced block is documentation of the format, not an escaped call. */
const FENCE = /```[\s\S]*?```/g;

export function stripHermesToolCallLeak(content: string): string {
	if (!content) return content;

	// FENCED BLOCKS ARE QUOTED, NOT EMITTED. Someone asking what the wire format
	// looks like gets an answer containing these tags on purpose, and stripping
	// them from a code fence silently corrupts the reply. Mask, strip, restore.
	const fences: string[] = [];
	let text = content.replace(FENCE, (block) => {
		fences.push(block);
		return `\u0000FENCE${fences.length - 1}\u0000`;
	});

	for (const pair of TOOL_CALL_PAIRS) text = text.replace(pair, '');

	// A SECOND CALL IN ONE TURN ARRIVES UNTERMINATED. The lazy grammar's trigger
	// fires once; on the next call the model opens the wrapper and the closing
	// tag never comes, so a stripper that insists on a matched pair leaves the
	// opening fragment, the function name and half the arguments on screen.
	// Everything from an unmatched opener to the end of the text is markup.
	text = text.replace(TOOL_CALL_OPENERS, '');

	text = text.replace(/\u0000FENCE(\d+)\u0000/g, (_, i) => fences[Number(i)] ?? '');

	return text.replace(/[ \t]+$/gm, '').replace(/\n{3,}/g, '\n\n').trim();
}

// ─────────────────────────────────────────────────────────────────────────────
// State
// ─────────────────────────────────────────────────────────────────────────────

export const DEFAULT_AGENT_CEILING = 6;

export function initAgentState(
	goal: AgentGoal | null,
	toolCalls: string,
	options: { ceiling?: number; blind?: boolean; tools?: string[] } = {}
): AgentRunState {
	return {
		goal,
		toolCalls: toolCalls || '',
		results: [],
		checks: [],
		turn: 0,
		ceiling: Math.max(1, Math.floor(options.ceiling ?? DEFAULT_AGENT_CEILING)),
		blind: options.blind === true,
		batches: 0,
		...(options.tools && options.tools.length ? { tools: options.tools } : {})
	};
}

export function withToolCalls(state: AgentRunState, toolCalls: string): AgentRunState {
	return { ...state, toolCalls: toolCalls || '' };
}

export function withToolResult(state: AgentRunState, result: AgentToolResult): AgentRunState {
	return { ...state, results: [...state.results, result], toolCalls: '' };
}

export function withCheck(state: AgentRunState, check: AgentCheck | null): AgentRunState {
	return {
		...state,
		checks: check ? [...state.checks, check] : state.checks,
		// A reflect turn always closes a cycle, parseable or not: an unreadable
		// verdict must still count against the ceiling, or a model that cannot
		// produce one would loop forever. `decideNextStep` reads that as
		// turns-without-checks.
		turn: state.turn + 1
	};
}

/**
 * ONE EXECUTE STEP CLOSED, however many calls it contained.
 *
 * `results` counts renders and a turn may now contain six of them. The reflect
 * turn is owed once per BATCH, not once per picture, so the judge looks at the
 * set the model asked for rather than being run six times over one storyboard.
 */
export function withBatch(state: AgentRunState): AgentRunState {
	return { ...state, batches: (state.batches ?? 0) + 1 };
}

export function withStop(state: AgentRunState, reason: AgentStopReason): AgentRunState {
	return { ...state, stopped: reason };
}

function isErrorResult(result: AgentToolResult): boolean {
	try {
		const parsed = JSON.parse(result.toolContent);
		return parsed?.status === 'error';
	} catch {
		return false;
	}
}

function normalizeRevision(text: string | undefined): string {
	return (text ?? '').toLowerCase().replace(/\s+/g, ' ').trim();
}

/**
 * The checklist as it stands: the latest verdict for each criterion, with the
 * ones nobody has judged yet left pending. Latest wins, so a criterion that was
 * met and then broken by a revision shows as broken.
 */
export function mergeChecklist(
	state: AgentRunState
): Array<AgentCriterion & { met: boolean | null; note?: string }> {
	const criteria = state.goal?.criteria ?? [];
	const latest = new Map<string, AgentCriterionCheck>();
	for (const check of state.checks) {
		for (const c of check.criteria) latest.set(c.id, c);
	}
	return criteria.map((c) => {
		const seen = latest.get(c.id);
		return {
			...c,
			met: seen ? seen.met : null,
			...(seen?.note ? { note: seen.note } : {})
		};
	});
}

/**
 * THE SHAPE OF THE RUN, not just its end state.
 *
 * `mergeChecklist` collapses every attempt to one verdict per criterion, which
 * makes a criterion that passed, broke on a revision and passed again look
 * exactly like one that passed first time. The loop exists to revise; this is
 * the per-attempt history the checklist draws as pips.
 *
 * `null` means that attempt did not judge that criterion.
 */
export function attemptHistory(
	state: AgentRunState
): Array<AgentCriterion & { attempts: Array<boolean | null>; note?: string }> {
	const criteria = state.goal?.criteria ?? [];
	return criteria.map((c) => {
		const attempts = state.checks.map((check) => {
			const seen = check.criteria.find((x) => x.id === c.id);
			return seen ? seen.met : null;
		});
		// The most recent note that says why it is not met, which is the one a
		// reader needs; earlier ones are history the pips already carry.
		let note: string | undefined;
		for (const check of state.checks) {
			const seen = check.criteria.find((x) => x.id === c.id);
			if (seen && !seen.met && seen.note) note = seen.note;
			if (seen && seen.met) note = undefined;
		}
		return { ...c, attempts, ...(note ? { note } : {}) };
	});
}

/**
 * What to do next. The ONLY place the loop's shape is decided.
 *
 * Order matters: the stop conditions are checked before any work is proposed,
 * so a state that should end never produces one more render.
 */
export function decideNextStep(state: AgentRunState): AgentStep {
	if (state.stopped) return { kind: 'stop', reason: state.stopped };

	// No goal means no judge, which means no loop: run whatever the model asked
	// for once and stop. This is the path every ordinary turn takes.
	if (!state.goal) {
		if (state.toolCalls) return { kind: 'execute', toolCalls: state.toolCalls };
		// `turn`, not `checks`: a reflect turn whose verdict did not parse still
		// closed a cycle, and reading `checks` here would ask for another one
		// forever.
		if (state.results.length > 0 && state.turn === 0) return { kind: 'reflect' };
		// THE REFLECT DID NOT ESTABLISH A GOAL, BUT THERE ARE UNUSED TOOLS.
		//
		// Qwen3 (and others) emit content:"" on the turn they call a tool, so
		// the goal block never appears in the opening turn. The reflect is the
		// first place the model can speak, and it is supposed to set the goal
		// there. If it does not — either the model said "verdict: done" for one
		// image when the task called for images AND a clip, or its block was
		// malformed — the loop must not strand the remaining tool. When exactly
		// one offered tool has not been used yet, proceed to the act turn that
		// can call it, same as the goal-present path does.
		if (state.results.length > 0 && state.turn >= 1 && state.turn < state.ceiling) {
			const used = new Set(state.results.map((r) => r.toolName).filter(Boolean));
			const unused = (state.tools ?? []).filter((t) => !used.has(t));
			if (unused.length === 1) {
				return {
					kind: 'act',
					toolName: unused[0],
					instruction:
						`You have already used ${[...used].join(', ')}. ` +
						`Call ${unused[0]} now to complete the task. Do not answer in prose.`
				};
			}
		}
		return { kind: 'stop', reason: 'no-goal' };
	}

	const lastCheck = state.checks[state.checks.length - 1];
	if (lastCheck) {
		if (lastCheck.verdict === 'done' || lastCheck.criteria.every((c) => c.met)) {
			return { kind: 'stop', reason: 'satisfied' };
		}
		const previous = state.checks[state.checks.length - 2];
		if (
			previous &&
			normalizeRevision(previous.revision) === normalizeRevision(lastCheck.revision) &&
			normalizeRevision(lastCheck.revision) !== ''
		) {
			return { kind: 'stop', reason: 'no-progress' };
		}
	}

	// THE MODEL DID NOT REPORT BACK, BUT IT DID DELIVER.
	//
	// A reflect turn that produced no readable verdict is not a failure the user
	// needs scolding about when the picture is on screen: many models simply
	// will not emit a fenced block on a turn where they are acknowledging an
	// image. Take the render at face value and stop, rather than spending
	// another GPU minute chasing a protocol the model is not going to follow.
	// ONE RETRY FIRST. This used to fire on the first unreadable verdict, which
	// ended a multi-frame sequence after picture one. A reflect turn is text,
	// not a render, so asking twice is cheap; the third time we take the render
	// at face value as before.
	if (state.turn >= 2 && state.checks.length === 0) {
		return {
			kind: 'stop',
			reason: state.results.some((r) => !isErrorResult(r)) ? 'unverified' : 'unparseable'
		};
	}

	// TWO FAILURES IN A ROW, not two failures ever. Counting every error in the
	// run killed a six frame arc where frames two and five failed transiently
	// and the other four were fine.
	let trailingErrors = 0;
	for (let i = state.results.length - 1; i >= 0 && isErrorResult(state.results[i]); i--) {
		trailingErrors++;
	}
	if (trailingErrors >= 2) return { kind: 'stop', reason: 'tool-failing' };

	if (state.blind && state.results.some((r) => !isErrorResult(r))) {
		return { kind: 'stop', reason: 'blind' };
	}

	if (state.turn >= state.ceiling) return { kind: 'stop', reason: 'ceiling' };

	if (state.toolCalls) return { kind: 'execute', toolCalls: state.toolCalls };

	// A render that has not had its reflect turn yet. Counted against `turn`,
	// not against `checks`: a reflect turn whose verdict did not parse still
	// happened, and reading `checks` here asked for it again forever.
	// PER BATCH, NOT PER RENDER. Six pictures asked for in one turn are one
	// thing to judge. Older persisted states carry no `batches`; falling back to
	// the render count reproduces exactly what they did before.
	const closed = Math.max(state.batches ?? state.results.length, state.results.length > 0 ? 1 : 0);
	if (closed > state.turn) return { kind: 'reflect' };

	// THE FORGOT-TO-CALL CURE. The model set out a goal and then answered in
	// prose, which is the reported failure. Ask again, with an instruction that
	// names what to do.
	//
	// NARROWING IS ONLY FOR A REVISION. `toolName` is passed to the act turn,
	// which filters the tool list down to that one entry; keying it off "the
	// last tool used" stranded any goal whose next step is a DIFFERENT tool.
	// "Draw two frames, then animate between them" got its pictures, then every
	// later turn was offered generate_image and nothing else, so it could never
	// reach generate_video and the turn ran out of attempts instead. A revision
	// is the one case where the tool really is known: it is a re-run of the
	// thing that just produced a result.
	const lastTool = state.results[state.results.length - 1]?.toolName ?? '';
	const revision = lastCheck?.revision;

	// AN UNUSED TOOL THE GOAL NEEDS WINS OVER A REVISION.
	//
	// "Draw two frames, then link them into a clip" makes the judge return
	// verdict:revise on every turn — the goal is not met until the video
	// exists. Honouring the revision first narrowed the act turn to the tool
	// that just ran (generate_image) and redrew the picture, so the loop
	// polished frames forever and never reached generate_video. When exactly
	// one offered tool has not been used yet and the last render succeeded,
	// advance to that tool instead: the next deliverable matters more than
	// another pass at the last one. A revision still governs re-runs of the
	// same tool once every tool has been reached.
	const used = new Set(state.results.map((r) => r.toolName).filter(Boolean));
	const unused = (state.tools ?? []).filter((t) => !used.has(t));
	const lastOk = state.results.length > 0 && !isErrorResult(state.results[state.results.length - 1]);
	if (unused.length === 1 && lastOk) {
		return {
			kind: 'act',
			toolName: unused[0],
			instruction:
				`You have already used ${[...used].join(', ')}, and the goal is not met yet. ` +
				`Call ${unused[0]} now. Do not answer in prose.`
		};
	}

	// NARROWING TO THE LAST TOOL IS FOR A REVISION: a re-run of the thing that
	// just produced a result, with a replacement prompt the judge supplied.
	if (revision) {
		return {
			kind: 'act',
			toolName: lastTool,
			instruction: `Call ${lastTool || 'the tool'} again with this prompt: ${revision}`
		};
	}
	return {
		kind: 'act',
		toolName: '',
		instruction: 'Call a tool now to work towards the goal. Do not answer in prose.'
	};
}

// ─────────────────────────────────────────────────────────────────────────────
// The reflect turn's messages
// ─────────────────────────────────────────────────────────────────────────────

/**
 * ASK FOR THE GOAL HERE TOO, because on the turn it calls a tool the model has
 * nowhere to put it. Observed with Gemma-4-E4B: with
 * tools on the table the assistant message comes back with content "" and the
 * tool call alone; with no tools it writes the agent-goal block happily. The
 * reflect turn is the first place it can speak, so that is where the judge is
 * established when the opening turn had no room for it.
 */
export const GOAL_PROMPT_SUFFIX = [
	'',
	'You have not said what "done" means yet. Look at the ORIGINAL USER REQUEST above',
	'(not just this image) and set a goal that covers EVERY deliverable they asked for.',
	'If they asked for images AND a clip, both must be criteria. Include `goal` and a',
	'`text` for each criterion. Use "revise" unless every deliverable is already done.'
].join('\n');

export const JUDGE_PROMPT_VISION = [
	'Look at the image above and judge it.',
	'',
	'Reply with ONE block, filled in, before anything else:',
	'```agent-report',
	'{"goal":"<one line>","criteria":[{"id":"short-id","text":"<what must be true>","met":true}],"verdict":"done","revision":""}',
	'```',
	'Two to four criteria, each something you could check by looking. Use',
	'"revise" and a full replacement prompt only if it falls short; if it is',
	'right, say done.',
	'',
	'After the block, one short sentence. Do not describe the image back to the',
	'user: they can see it.'
].join('\n');

export const JUDGE_PROMPT_BLIND =
	'You cannot see what was produced. Judge only from the tool result above, mark ' +
	'anything about appearance as met, and reply with an ```agent-check``` block ' +
	'whose verdict is "done" unless the tool reported an error.';

/**
 * The reflect turn's message list.
 *
 * THE ARTIFACT IS APPENDED HERE, and that is the point. The old follow-up sent
 * `prior + {assistant,tool_calls} + {tool}`, where `prior` is the transcript
 * BEFORE the assistant message the picture was attached to, so the model was
 * asked to comment on an image that was not in the request. It had never seen
 * one of its own renders.
 *
 * The artifact rides a `role:'user'` message: that is the shape uploads already
 * take, and an image part on an assistant turn is not reliably templated.
 */
export function buildReflectMessages(
	prior: (DatabaseMessage | ApiChatMessageData)[],
	call: { id: string },
	result: AgentToolResult,
	toolCallsJson: string,
	media: AgentMedia,
	needGoal = false
): (DatabaseMessage | ApiChatMessageData)[] {
	const messages: (DatabaseMessage | ApiChatMessageData)[] = [
		...prior,
		{ role: 'assistant', content: '', tool_calls: JSON.parse(toolCallsJson) },
		{ role: 'tool', tool_call_id: call.id, content: result.toolContent }
	] as (DatabaseMessage | ApiChatMessageData)[];

	const canSee = media.images && !!result.artifactDataUrl;
	const ask = (canSee ? JUDGE_PROMPT_VISION : JUDGE_PROMPT_BLIND) +
		(needGoal ? '\n' + GOAL_PROMPT_SUFFIX : '');
	const parts: ApiChatMessageContentPart[] = [{ type: 'text', text: ask }];
	if (canSee) {
		parts.push({ type: 'image_url', image_url: { url: result.artifactDataUrl as string } });
	}
	messages.push({ role: 'user', content: parts } as ApiChatMessageData);
	return messages;
}

/**
 * WHAT THE MODEL HAS TO BE TOLD for any of this to work.
 *
 * Added only when render tools are actually on the table, so a host with none
 * never sees it. Folded INTO an existing system message rather than prepended
 * as a second one: several chat templates render only the first system turn,
 * and a protocol the model never reads is worse than no protocol.
 */
export const AGENT_PROTOCOL = [
	'When the user asks you to make a picture or a clip:',
	'',
	'1. Call the tool. Give each picture a short `label` so you can name it later.',
	'2. You will then be shown what you made. Reply with ONE block, first thing,',
	'   before any prose:',
	'   ```agent-report',
	'   {"goal":"<one line>","criteria":[{"id":"short-id","text":"<what must be true>","met":true}],"verdict":"done","revision":""}',
	'   ```',
	'   Two to four criteria, each something you could check by looking. Use',
	'   "revise" and a full replacement prompt only when it falls short. Be',
	'   willing to say done: a good picture does not need another attempt.',
	'3. To animate between pictures you drew, call generate_video with a',
	'   `keyframes` list naming them by label.',
	'',
	'The block is read by the app, not the user, and they never see it. Outside',
	'it, say as little as possible: do not announce what you are about to do, do',
	'not narrate the steps, and do not describe the picture back to the user.',
	'One short sentence after it renders is the whole of it.'
].join('\n');

/**
 * Put the protocol where the model will read it: merged into the first system
 * message, or as a new one when the conversation has none.
 */
export function withAgentProtocol(
	messages: (DatabaseMessage | ApiChatMessageData)[],
	enabled: boolean
): (DatabaseMessage | ApiChatMessageData)[] {
	if (!enabled || messages.length === 0) return messages;

	const index = messages.findIndex((m) => (m as { role?: string }).role === 'system');
	if (index < 0) {
		return [{ role: 'system', content: AGENT_PROTOCOL } as ApiChatMessageData, ...messages];
	}

	const existing = messages[index] as { content?: unknown };
	const text = typeof existing.content === 'string' ? existing.content : '';
	if (text.includes('```agent-report')) return messages;

	const merged = { ...(messages[index] as object), content: `${text}\n\n${AGENT_PROTOCOL}`.trim() };
	const out = [...messages];
	out[index] = merged as ApiChatMessageData;
	return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// Persistence
// ─────────────────────────────────────────────────────────────────────────────

export function serializeAgentState(state: AgentRunState): string {
	return JSON.stringify(state);
}

export function parseAgentState(raw: string | undefined | null): AgentRunState | null {
	if (!raw) return null;
	try {
		const value = JSON.parse(raw);
		if (!value || typeof value !== 'object') return null;
		return value as AgentRunState;
	} catch {
		return null;
	}
}



