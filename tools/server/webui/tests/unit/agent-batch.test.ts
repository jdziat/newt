import { describe, expect, it } from 'vitest';
import { parseImageToolCalls } from '$lib/services/image-tool';
import { parseVideoToolCalls } from '$lib/services/video-tool';
import {
	decideNextStep,
	initAgentState,
	withBatch,
	withCheck,
	withToolResult,
	type AgentGoal,
	type AgentToolResult
} from '$lib/services/agent-loop';

const GOAL: AgentGoal = {
	goal: 'a six frame arc',
	criteria: [{ id: 'style', text: 'one palette across every frame' }]
};

const ok = (name = 'generate_image'): AgentToolResult => ({
	toolContent: JSON.stringify({ status: 'ok' }),
	artifactDataUrl: 'data:image/png;base64,AA',
	toolName: name
});
const bad = (name = 'generate_image'): AgentToolResult => ({
	toolContent: JSON.stringify({ status: 'error', error: 'boom' }),
	toolName: name
});

const sixCalls = JSON.stringify(
	Array.from({ length: 6 }, (_, i) => ({
		id: `c${i + 1}`,
		type: 'function',
		function: {
			name: 'generate_image',
			arguments: JSON.stringify({ prompt: `frame ${i + 1}`, label: `frame${i + 1}` })
		}
	}))
);

describe('every call in a turn gets rendered', () => {
	it('parses all six, not just the first', () => {
		const calls = parseImageToolCalls(sixCalls);
		expect(calls).toHaveLength(6);
		expect(calls.map((c) => c.label)).toEqual([
			'frame1',
			'frame2',
			'frame3',
			'frame4',
			'frame5',
			'frame6'
		]);
	});

	it('skips a malformed entry without losing the rest', () => {
		const mixed = JSON.stringify([
			{ id: 'a', function: { name: 'generate_image', arguments: '{"prompt":"one"}' } },
			{ id: 'b', function: { name: 'generate_image', arguments: 'not json' } },
			{ id: 'c', function: { name: 'generate_image', arguments: '{"prompt":""}' } },
			{ id: 'd', function: { name: 'generate_image', arguments: '{"prompt":"two"}' } }
		]);
		expect(parseImageToolCalls(mixed).map((c) => c.prompt)).toEqual(['one', 'two']);
	});

	it('does the same for clips', () => {
		const two = JSON.stringify([
			{ id: 'v1', function: { name: 'generate_video', arguments: '{"prompt":"shot one"}' } },
			{ id: 'v2', function: { name: 'generate_video', arguments: '{"prompt":"shot two"}' } }
		]);
		expect(parseVideoToolCalls(two).map((c) => c.prompt)).toEqual(['shot one', 'shot two']);
	});

	it('judges a batch of six once, not six times', () => {
		let s = initAgentState(GOAL, sixCalls);
		for (let i = 0; i < 6; i++) s = withToolResult(s, ok());
		s = withBatch(s);
		expect(decideNextStep(s).kind).toBe('reflect');
		s = withCheck(s, { criteria: [{ id: 'style', met: true }], verdict: 'done' });
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'satisfied' });
	});
});

describe('when the tool keeps failing', () => {
	it('stops on two failures in a row', () => {
		let s = initAgentState(GOAL, '[{"id":"c1"}]');
		s = withToolResult(s, bad());
		s = withToolResult(s, bad());
		s = withBatch(s);
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'tool-failing' });
	});

	it('does NOT stop when a success came between the failures', () => {
		let s = initAgentState(GOAL, '[{"id":"c1"}]');
		s = withToolResult(s, bad());
		s = withToolResult(s, ok());
		s = withToolResult(s, bad());
		s = withBatch(s);
		expect(decideNextStep(s).kind).not.toBe('stop');
	});
});

describe('when the model will not report back', () => {
	it('asks a second time before taking the render at face value', () => {
		let s = initAgentState(GOAL, '[{"id":"c1"}]');
		s = withToolResult(s, ok());
		s = withBatch(s);
		s = withCheck(s, null);
		expect(decideNextStep(s).kind).not.toBe('stop');

		s = withCheck(s, null);
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'unverified' });
	});
});

describe('a goal whose next step needs a different tool', () => {
	it('does not strand the run on the tool that already ran', () => {
		// "Draw two frames, then animate between them": the pictures land, the
		// judge says the goal is not met, and the next act turn must be able to
		// reach generate_video. Narrowing to the last tool used offered
		// generate_image forever, so the turn ran out of attempts instead.
		let s = initAgentState(GOAL, '[{"id":"c1"}]');
		s = withToolResult(s, ok('generate_image'));
		s = withBatch(s);
		s = withCheck(s, {
			criteria: [{ id: 'style', met: false, note: 'no clip yet' }],
			verdict: 'revise'
		});
		const step = decideNextStep(s);
		expect(step.kind).toBe('act');
		expect(step.kind === 'act' && step.toolName).toBe('');
	});

	it('still narrows when the judge asked for a re-render', () => {
		let s = initAgentState(GOAL, '[{"id":"c1"}]');
		s = withToolResult(s, ok('generate_image'));
		s = withBatch(s);
		s = withCheck(s, {
			criteria: [{ id: 'style', met: false }],
			verdict: 'revise',
			revision: 'warmer light'
		});
		const step = decideNextStep(s);
		expect(step.kind === 'act' && step.toolName).toBe('generate_image');
	});
});

describe('the goal still needs a tool the turn has not used', () => {
	const TOOLS = ['generate_image', 'generate_video'];

	it('names the unused tool instead of saying "call a tool"', () => {
		// Observed in testing: "draw frames, then link them into a clip" rendered
		// one picture and stopped, because the generic instruction reads as
		// "draw another one" to a model that has just drawn.
		let s = initAgentState(GOAL, '[{"id":"c1"}]', { tools: TOOLS });
		s = withToolResult(s, ok('generate_image'));
		s = withBatch(s);
		s = withCheck(s, { criteria: [{ id: 'style', met: false }], verdict: 'revise' });
		const step = decideNextStep(s);
		expect(step.kind).toBe('act');
		expect(step.kind === 'act' && step.toolName).toBe('generate_video');
		expect(step.kind === 'act' && step.instruction).toContain('generate_video');
	});

	it('stays generic when more than one tool is unused', () => {
		let s = initAgentState(GOAL, '[{"id":"c1"}]', {
			tools: ['generate_image', 'generate_video', 'generate_audio']
		});
		s = withToolResult(s, ok('generate_image'));
		s = withBatch(s);
		s = withCheck(s, { criteria: [{ id: 'style', met: false }], verdict: 'revise' });
		const step = decideNextStep(s);
		expect(step.kind === 'act' && step.toolName).toBe('');
	});

	it('the unused tool wins over a revision when one deliverable is still missing', () => {
		// "Draw two frames, then link them into a clip" makes the judge return
		// revise on every turn until the video exists. Honouring the revision
		// here narrowed to generate_image and redrew the picture forever; the
		// goal's next deliverable (generate_video) must take priority.
		let s = initAgentState(GOAL, '[{"id":"c1"}]', { tools: TOOLS });
		s = withToolResult(s, ok('generate_image'));
		s = withBatch(s);
		s = withCheck(s, {
			criteria: [{ id: 'style', met: false }],
			verdict: 'revise',
			revision: 'warmer light'
		});
		const step = decideNextStep(s);
		expect(step.kind === 'act' && step.toolName).toBe('generate_video');
	});

	it('a revision narrows to the last tool once every tool has been reached', () => {
		// Both tools have run, so there is no unused deliverable to advance to.
		// A revision is then a genuine re-run of the thing that just produced a
		// result, and narrowing to it is correct.
		let s = initAgentState(GOAL, '[{"id":"c1"}]', { tools: TOOLS });
		s = withToolResult(s, ok('generate_image'));
		s = withToolResult(s, ok('generate_video'));
		s = withBatch(s);
		s = withCheck(s, {
			criteria: [{ id: 'style', met: false }],
			verdict: 'revise',
			revision: 'warmer light'
		});
		const step = decideNextStep(s);
		expect(step.kind === 'act' && step.toolName).toBe('generate_video');
	});

	it('a failed last render still honours the revision rather than advancing', () => {
		// The advance-to-unused rule only fires when the last render succeeded;
		// a transient failure should be retried, not skipped past.
		let s = initAgentState(GOAL, '[{"id":"c1"}]', { tools: TOOLS });
		s = withToolResult(s, bad('generate_image'));
		s = withBatch(s);
		s = withCheck(s, {
			criteria: [{ id: 'style', met: false }],
			verdict: 'revise',
			revision: 'warmer light'
		});
		const step = decideNextStep(s);
		expect(step.kind === 'act' && step.toolName).toBe('generate_image');
	});
});

describe('no goal, but unused tools remain', () => {
	const TOOLS = ['generate_image', 'generate_video'];

	it('proceeds to the unused tool instead of stopping on no-goal', () => {
		// Qwen3 emits content:"" when it calls a tool, so the opening turn has
		// no agent-goal block and state.goal stays null. After the reflect the
		// loop must not strand generate_video just because no goal was parsed.
		let s = initAgentState(null, '', { tools: TOOLS });
		s = withToolResult(s, ok('generate_image'));
		s = withBatch(s);
		s = withCheck(s, null); // reflect produced no parseable block
		const step = decideNextStep(s);
		expect(step.kind).toBe('act');
		expect(step.kind === 'act' && step.toolName).toBe('generate_video');
	});

	it('stops no-goal when every offered tool has run', () => {
		let s = initAgentState(null, '', { tools: TOOLS });
		s = withToolResult(s, ok('generate_image'));
		s = withToolResult(s, ok('generate_video'));
		s = withBatch(s);
		s = withCheck(s, null);
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'no-goal' });
	});

	it('stops no-goal when no tools list was given', () => {
		let s = initAgentState(null, '');
		s = withToolResult(s, ok('generate_image'));
		s = withBatch(s);
		s = withCheck(s, null);
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'no-goal' });
	});

	it('stops no-goal when more than one tool is unused (ambiguous)', () => {
		let s = initAgentState(null, '', { tools: ['generate_image', 'generate_video', 'generate_audio'] });
		s = withToolResult(s, ok('generate_image'));
		s = withBatch(s);
		s = withCheck(s, null);
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'no-goal' });
	});

	it('respects the ceiling', () => {
		let s = initAgentState(null, '', { tools: TOOLS, ceiling: 1 });
		s = withToolResult(s, ok('generate_image'));
		s = withBatch(s);
		s = withCheck(s, null); // turn incremented to 1, ceiling = 1 → turn < ceiling is false
		expect(decideNextStep(s)).toEqual({ kind: 'stop', reason: 'no-goal' });
	});
});


