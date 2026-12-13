import { describe, expect, it } from 'vitest';
import { render } from 'vitest-browser-svelte';
import ChatMessageAgentChecklist from '../../src/lib/components/app/chat/ChatMessages/ChatMessageAgentChecklist.svelte';
import { serializeAgentState, initAgentState, withCheck, withToolResult } from '../../src/lib/services/agent-loop';

const GOAL = {
	goal: 'a red fox in deep snow',
	criteria: [
		{ id: 'fox', text: 'a single red fox' },
		{ id: 'snow', text: 'deep snow, not a dusting' },
		{ id: 'light', text: 'low warm sunrise light' }
	]
};

function stateWithOneVerdict() {
	let s = initAgentState(GOAL, '');
	s = withToolResult(s, { toolContent: '{"status":"ok"}', toolName: 'generate_image' });
	s = withCheck(s, {
		criteria: [
			{ id: 'fox', met: true },
			{ id: 'snow', met: false, note: 'the ground is bare' }
		],
		verdict: 'revise',
		revision: 'deep drifted snow'
	});
	return serializeAgentState(s);
}

function stoppedState(reason: string) {
	let s = initAgentState(GOAL, '');
	s = withToolResult(s, { toolContent: '{"status":"ok"}', toolName: 'generate_image' });
	s = withCheck(s, {
		criteria: [
			{ id: 'fox', met: true },
			{ id: 'snow', met: true },
			{ id: 'light', met: true }
		],
		verdict: 'done'
	});
	return serializeAgentState({ ...s, stopped: reason } as never);
}

describe('ChatMessageAgentChecklist', () => {
	it('shows the goal and one row per criterion', async () => {
		const screen = render(ChatMessageAgentChecklist, { agent: stateWithOneVerdict() });
		await expect.element(screen.getByTestId('agent-checklist')).toBeInTheDocument();
		expect(screen.container.querySelectorAll('[data-testid="agent-criterion"]')).toHaveLength(3);
		expect(screen.container.textContent).toContain('a red fox in deep snow');
	});

	it('shows the note on a criterion that is not met', async () => {
		const screen = render(ChatMessageAgentChecklist, { agent: stateWithOneVerdict() });
		expect(screen.container.textContent).toContain('the ground is bare');
	});

	// THE VERDICT IS THE HEADLINE. It used to sit in a 12px muted footer below
	// the criteria; it is now a pill in the card header, and the footer is kept
	// for the prose that explains an unhappy ending.
	it('counts the attempts in the header, not a footnote', async () => {
		const screen = render(ChatMessageAgentChecklist, { agent: stateWithOneVerdict() });
		await expect.element(screen.getByTestId('agent-verdict')).toBeInTheDocument();
		expect(screen.getByTestId('agent-verdict').element().textContent).toContain('1 attempt');
	});

	// THE VERDICT IS THE CARD'S FIRST LINE, as a sentence. A pill at the right
	// end of the goal row moved it from the footer to the gutter, not to the
	// headline.
	it('states the verdict as the headline once the run has stopped', async () => {
		const screen = render(ChatMessageAgentChecklist, { agent: stoppedState('satisfied') });
		const headline = screen.getByTestId('agent-verdict').element();
		expect(headline.textContent).toContain('Met on the first attempt');
		expect(headline.className).toContain('green');
		expect(headline.className).toContain('font-semibold');
	});

	it('keeps a prose footer only for an unhappy ending', async () => {
		const clean = render(ChatMessageAgentChecklist, { agent: stoppedState('satisfied') });
		expect(clean.container.querySelector('[data-testid="agent-footer"]')).toBeNull();

		const stuck = render(ChatMessageAgentChecklist, { agent: stoppedState('no-progress') });
		expect(stuck.container.querySelector('[data-testid="agent-footer"]')).not.toBeNull();
		expect(stuck.container.textContent).toContain('the same revision came back twice');
	});

	it('renders nothing for a message from before the loop existed', async () => {
		const screen = render(ChatMessageAgentChecklist, { agent: undefined });
		expect(screen.container.querySelector('[data-testid="agent-checklist"]')).toBeNull();
	});

	it('renders nothing when the state has no goal', async () => {
		const agent = serializeAgentState(initAgentState(null, ''));
		const screen = render(ChatMessageAgentChecklist, { agent });
		expect(screen.container.querySelector('[data-testid="agent-checklist"]')).toBeNull();
	});
});
