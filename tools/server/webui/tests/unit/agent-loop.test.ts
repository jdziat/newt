import { describe, expect, it } from 'vitest';
import {
	DEFAULT_AGENT_CEILING,
	decideNextStep,
	initAgentState,
	mergeChecklist,
	parseAgentCheckBlock,
	parseAgentGoalBlock,
	parseAgentState,
	serializeAgentState,
	stripAgentBlocks,
	stripHermesToolCallLeak,
	withCheck,
	withToolCalls,
	withToolResult,
	type AgentGoal,
	type AgentToolResult
} from '../../src/lib/services/agent-loop';

const GOAL: AgentGoal = {
	goal: 'a red fox in deep snow',
	criteria: [
		{ id: 'fox', text: 'a single red fox' },
		{ id: 'snow', text: 'deep snow, not a dusting' }
	]
};

const ok = (name = 'generate_image', url = 'data:image/png;base64,AA'): AgentToolResult => ({
	toolContent: JSON.stringify({ status: 'ok' }),
	artifactDataUrl: url,
	toolName: name
});
const failed = (name = 'generate_image'): AgentToolResult => ({
	toolContent: JSON.stringify({ status: 'error', error: 'nope' }),
	toolName: name
});

const fence = (name: string, body: unknown) =>
	'```' + name + '\n' + JSON.stringify(body) + '\n```';

describe('the blocks the judge speaks in', () => {
	it('reads a goal and its criteria', () => {
		const parsed = parseAgentGoalBlock('Sure.\n' + fence('agent-goal', GOAL));
		expect(parsed).toEqual(GOAL);
	});

	it('takes the LAST block when the model restates itself', () => {
		const first = fence('agent-goal', GOAL);
		const second = fence('agent-goal', { ...GOAL, goal: 'second thoughts' });
		expect(parseAgentGoalBlock(first + '\n' + second)?.goal).toBe('second thoughts');
	});

	it('returns null rather than throwing on anything malformed', () => {
		expect(parseAgentGoalBlock('')).toBeNull();
		expect(parseAgentGoalBlock('no fence here')).toBeNull();
		expect(parseAgentGoalBlock('```agent-goal\n{not json}\n```')).toBeNull();
		expect(parseAgentGoalBlock('```agent-goal\n[1,2,3]\n```')).toBeNull();
		// A goal with no criteria is not a judge: nothing could ever stop it.
		expect(parseAgentGoalBlock(fence('agent-goal', { goal: 'x', criteria: [] }))).toBeNull();
		expect(parseAgentCheckBlock(fence('agent-check', { criteria: [] }))).toBeNull();
		expect(parseAgentCheckBlock('```agent-check\n{oops\n```')).toBeNull();
	});

	it('reads a verdict, defaulting to revise', () => {
		const check = parseAgentCheckBlock(
			fence('agent-check', {
				criteria: [{ id: 'snow', met: false, note: 'bare ground' }],
				revision: 'deep drifts'
			})
		);
		expect(check).toEqual({
			criteria: [{ id: 'snow', met: false, note: 'bare ground' }],
			verdict: 'revise',
			revision: 'deep drifts'
		});
	});
});

describe('what the user reads', () => {
	it('strips the loop blocks and leaves real code alone', () => {
		const text =
			'Here you go.\n' +
			fence('agent-goal', GOAL) +
			'\n```python\nprint("keep me")\n```\n' +
			fence('agent-check', { criteria: [{ id: 'fox', met: true }], verdict: 'done' });
		const stripped = stripAgentBlocks(text);
		expect(stripped).toContain('Here you go.');
		expect(stripped).toContain('print("keep me")');
		expect(stripped).not.toContain('agent-goal');
		expect(stripped).not.toContain('agent-check');
	});

	it('strips the Hermes tool-call markup that leaks as text', () => {
		const leaked = 'Sure.\n<tool_call>\n{"name": "generate_image"}\n</tool_call>\nDone.';
		const clean = stripHermesToolCallLeak(leaked);
		expect(clean).not.toContain('tool_call');
		expect(clean).toContain('Sure.');
		expect(clean).toContain('Done.');
	});

	// A SECOND CALL IN ONE TURN ARRIVES UNTERMINATED. The grammar's trigger has
	// already fired once, so the closing tag never comes, and a stripper that
	// requires a matched pair leaves the whole opening fragment on screen.
	it('strips an unterminated tool call, and everything after it', () => {
		const leaked =
			"so I've re-issued the prompt to pin both orcs at opposite ends.\n\n" +
			'<tool_call>\n<function=generate_image>\n<parameter=prompt>two orcs';
		const clean = stripHermesToolCallLeak(leaked);
		expect(clean).not.toContain('tool_call');
		expect(clean).not.toContain('function=');
		expect(clean).toContain('opposite ends.');
	});

	it('strips the bare function markup some builds emit without a wrapper', () => {
		const clean = stripHermesToolCallLeak(
			'Rendering it now.\n<function=generate_image>\n<parameter=size>1024x1024</parameter>\n</function>'
		);
		expect(clean).toBe('Rendering it now.');
	});

	it('strips the gemma pipe form', () => {
		const clean = stripHermesToolCallLeak(
			'Okay.\n<|tool_call>call:generate_image{"prompt":"a fox"}<tool_call|>\nThere.'
		);
		expect(clean).not.toContain('tool_call');
		expect(clean).toContain('Okay.');
		expect(clean).toContain('There.');
	});

	it('leaves prose that merely mentions a tool call alone', () => {
		const prose = 'I will make a tool call to generate_image next.';
		expect(stripHermesToolCallLeak(prose)).toBe(prose);
	});

	it('leaves a fenced code block that contains the markup alone', () => {
		const doc = 'Here is the wire format:\n\n```\n<tool_call>\n{"name":"x"}\n</tool_call>\n```';
		expect(stripHermesToolCallLeak(doc)).toContain('<tool_call>');
	});
});

describe('decideNextStep', () => {
	it('runs a plain turn once and stops when there is no goal', () => {
		let s = initAgentState(null, '[{"id":"c1"}]');
		expect(decideNextStep(s)).toEqual({ kind: 'execute', toolCalls: '[{"id":"c1"}]' });
		s = withToolResult(s, ok());
		expect(decideNextStep(s).kind).toBe('reflect');
		s = withCheck(s, null);
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'no-goal' });
	});

	it('asks again when the model set a goal and then forgot to call the tool', () => {
		let s = initAgentState(GOAL, '');
		s = withToolResult(s, ok());
		s = withCheck(s, {
			criteria: [{ id: 'snow', met: false }],
			verdict: 'revise',
			revision: 'deeper snow'
		});
		const step = decideNextStep(s);
		expect(step.kind).toBe('act');
		if (step.kind === 'act') {
			expect(step.toolName).toBe('generate_image');
			expect(step.instruction).toContain('deeper snow');
		}
	});

	it('never proposes acting on a turn that carries a tool result', () => {
		// THE GEMMA GUARD. A request shown a role:'tool' message keeps
		// tool_choice:'none'; the only step allowed there is reflect.
		let s = initAgentState(GOAL, '');
		s = withToolResult(s, ok());
		expect(decideNextStep(s).kind).toBe('reflect');
	});

	it('stops when the judge says done, or every criterion is met', () => {
		let s = initAgentState(GOAL, '');
		s = withToolResult(s, ok());
		s = withCheck(s, { criteria: [{ id: 'fox', met: false }], verdict: 'done' });
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'satisfied' });

		let t = initAgentState(GOAL, '');
		t = withToolResult(t, ok());
		t = withCheck(t, {
			criteria: [
				{ id: 'fox', met: true },
				{ id: 'snow', met: true }
			],
			verdict: 'revise'
		});
		expect(decideNextStep(t)).toEqual({ kind: 'stop', reason: 'satisfied' });
	});

	it('stops when the same revision comes back twice', () => {
		let s = initAgentState(GOAL, '');
		const revise = {
			criteria: [{ id: 'snow', met: false }],
			verdict: 'revise' as const,
			revision: 'Deep   Snow'
		};
		s = withToolResult(s, ok());
		s = withCheck(s, revise);
		s = withToolResult(s, ok());
		s = withCheck(s, { ...revise, revision: 'deep snow' });
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'no-progress' });
	});

	it('stops when the tool fails twice', () => {
		let s = initAgentState(GOAL, '');
		s = withToolResult(s, failed());
		s = withCheck(s, { criteria: [{ id: 'fox', met: false }], verdict: 'revise', revision: 'a' });
		s = withToolResult(s, failed());
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'tool-failing' });
	});

	it('stops after one render when the judge cannot see', () => {
		let s = initAgentState(GOAL, '', { blind: true });
		s = withToolResult(s, ok());
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'blind' });
	});

	it('stops at the ceiling, which is a backstop and not the bound', () => {
		let s = initAgentState(GOAL, '', { ceiling: 2 });
		for (let i = 0; i < 2; i++) {
			s = withToolResult(s, ok());
			s = withCheck(s, {
				criteria: [{ id: 'snow', met: false }],
				verdict: 'revise',
				revision: `attempt ${i}`
			});
		}
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'ceiling' });
		expect(DEFAULT_AGENT_CEILING).toBeGreaterThan(1);
	});

	it('takes a render at face value when the model will not report back', () => {
		// Many models will not emit a fenced block on a turn where they are
		// acknowledging an image. The picture is on screen; stopping with a
		// scolding reason, and spending another GPU minute chasing the
		// protocol, both serve the user worse than saying it went unchecked.
		// ONE RETRY FIRST: a reflect turn is text, not a render, so asking a
		// second time is cheap, and giving up on the first silent verdict ended
		// a multi-frame sequence after picture one.
		let s = initAgentState(GOAL, '');
		s = withToolResult(s, ok());
		s = withCheck(s, null);
		expect(decideNextStep(s).kind).not.toBe('stop');
		s = withCheck(s, null);
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'unverified' });
	});

	it('says unparseable only when there is nothing to show for it', () => {
		let s = initAgentState(GOAL, '');
		s = withToolResult(s, failed());
		s = withCheck(s, null);
		s = withCheck(s, null);
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'unparseable' });
	});
});

describe('the checklist', () => {
	it('shows the latest verdict per criterion and leaves the rest pending', () => {
		let s = initAgentState(GOAL, '');
		s = withCheck(s, { criteria: [{ id: 'snow', met: true }], verdict: 'revise' });
		s = withCheck(s, {
			criteria: [{ id: 'snow', met: false, note: 'it melted' }],
			verdict: 'revise'
		});
		const rows = mergeChecklist(s);
		expect(rows).toHaveLength(2);
		expect(rows.find((r) => r.id === 'snow')).toMatchObject({ met: false, note: 'it melted' });
		expect(rows.find((r) => r.id === 'fox')?.met).toBeNull();
	});
});

describe('persistence', () => {
	it('round-trips, and refuses rubbish', () => {
		const s = withToolCalls(initAgentState(GOAL, ''), '[{"id":"c1"}]');
		expect(parseAgentState(serializeAgentState(s))).toEqual(s);
		expect(parseAgentState(undefined)).toBeNull();
		expect(parseAgentState('not json')).toBeNull();
	});
});

describe('the protocol the model is given', () => {
	it('merges into the first system message rather than adding a second', async () => {
		const { withAgentProtocol, AGENT_PROTOCOL } = await import(
			'../../src/lib/services/agent-loop'
		);
		const messages = [
			{ role: 'system', content: 'You are terse.' },
			{ role: 'user', content: 'draw a fox' }
		] as never[];
		const out = withAgentProtocol(messages, true);
		expect(out.filter((m) => (m as { role: string }).role === 'system')).toHaveLength(1);
		expect((out[0] as { content: string }).content).toContain('You are terse.');
		expect((out[0] as { content: string }).content).toContain('agent-report');
		expect(AGENT_PROTOCOL).toContain('criteria');
	});

	it('adds one when the conversation has none', async () => {
		const { withAgentProtocol } = await import('../../src/lib/services/agent-loop');
		const out = withAgentProtocol([{ role: 'user', content: 'hi' }] as never[], true);
		expect((out[0] as { role: string }).role).toBe('system');
		expect(out).toHaveLength(2);
	});

	it('says nothing when the host has no render tools', async () => {
		const { withAgentProtocol } = await import('../../src/lib/services/agent-loop');
		const messages = [{ role: 'user', content: 'hi' }] as never[];
		expect(withAgentProtocol(messages, false)).toBe(messages);
	});

	it('does not stack on a conversation that already carries it', async () => {
		const { withAgentProtocol } = await import('../../src/lib/services/agent-loop');
		const once = withAgentProtocol([{ role: 'user', content: 'hi' }] as never[], true);
		const twice = withAgentProtocol(once, true);
		const system = twice.find((m) => (m as { role: string }).role === 'system') as {
			content: string;
		};
		expect(system.content.match(/```agent-report/g)?.length).toBe(1);
	});
});

describe('the single report block', () => {
	it('reads the goal and the verdicts out of one block', async () => {
		const { parseAgentReport } = await import('../../src/lib/services/agent-loop');
		const text =
			'```agent-report\n' +
			JSON.stringify({
				goal: 'a cold poster',
				criteria: [
					{ id: 'fox', text: 'a lone red fox', met: true },
					{ id: 'cold', text: 'a cold palette', met: false, note: 'reads warm' }
				],
				verdict: 'revise',
				revision: 'colder, bluer light'
			}) +
			'\n```\nDone.';
		const { goal, check } = parseAgentReport(text);
		expect(goal?.criteria).toHaveLength(2);
		expect(check?.verdict).toBe('revise');
		expect(check?.criteria.find((c) => c.id === 'cold')).toMatchObject({
			met: false,
			note: 'reads warm'
		});
	});

	it('still reads the older two-block shape', async () => {
		const { parseAgentReport } = await import('../../src/lib/services/agent-loop');
		const text =
			'```agent-goal\n{"goal":"g","criteria":[{"id":"a","text":"t"}]}\n```\n' +
			'```agent-check\n{"criteria":[{"id":"a","met":true}],"verdict":"done"}\n```';
		const { goal, check } = parseAgentReport(text);
		expect(goal?.goal).toBe('g');
		expect(check?.verdict).toBe('done');
	});

	it('takes a later block with no goal as a verdict on the goal already set', async () => {
		const { parseAgentReport } = await import('../../src/lib/services/agent-loop');
		const { goal, check } = parseAgentReport(
			'```agent-report\n{"criteria":[{"id":"a","met":true}],"verdict":"done"}\n```'
		);
		expect(goal).toBeNull();
		expect(check?.verdict).toBe('done');
	});

	it('strips the report block from what the user reads', async () => {
		const { stripAgentBlocks } = await import('../../src/lib/services/agent-loop');
		const out = stripAgentBlocks('Here.\n```agent-report\n{"verdict":"done"}\n```\nAll set.');
		expect(out).not.toContain('agent-report');
		expect(out).toContain('All set.');
	});
});

describe('the shape of a run', () => {
	it('keeps every attempt, so a criterion that broke and came back is visible', async () => {
		const { attemptHistory } = await import('../../src/lib/services/agent-loop');
		let s = initAgentState(GOAL, '');
		s = withCheck(s, {
			criteria: [
				{ id: 'fox', met: true },
				{ id: 'snow', met: false, note: 'bare' }
			],
			verdict: 'revise'
		});
		s = withCheck(s, {
			criteria: [
				{ id: 'fox', met: false, note: 'two foxes now' },
				{ id: 'snow', met: true }
			],
			verdict: 'revise'
		});
		const rows = attemptHistory(s);
		expect(rows.find((r) => r.id === 'fox')?.attempts).toEqual([true, false]);
		expect(rows.find((r) => r.id === 'snow')?.attempts).toEqual([false, true]);
		// The note that still applies is the latest unmet one.
		expect(rows.find((r) => r.id === 'fox')?.note).toBe('two foxes now');
		expect(rows.find((r) => r.id === 'snow')?.note).toBeUndefined();
	});

	it('marks an attempt that judged nothing as null rather than failed', async () => {
		const { attemptHistory } = await import('../../src/lib/services/agent-loop');
		let s = initAgentState(GOAL, '');
		s = withCheck(s, { criteria: [{ id: 'fox', met: true }], verdict: 'revise' });
		expect(attemptHistory(s).find((r) => r.id === 'snow')?.attempts).toEqual([null]);
	});
});
