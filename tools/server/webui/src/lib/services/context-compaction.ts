/**
 * CONTEXT COMPACTION: doing what the planner decided.
 *
 * The stored conversation is never modified. Only the REQUEST is compacted, so
 * the user keeps every message in the transcript and can scroll back to what
 * the model no longer sees. See $lib/utils/context-compaction for why the
 * server's ctx_shift cannot do this job.
 */
import { ChatService } from '$lib/services/chat';
import {
	planCompaction,
	SUMMARY_BUDGET_CHARS,
	type CompactableMessage,
	type CompactionOptions,
	type CompactionPlan
} from '$lib/utils/context-compaction';

export interface CompactionResult {
	/** What to send. Equals the input when no compaction was needed. */
	messages: CompactableMessage[];
	/** The summary that replaced the old turns, or null when none was made. */
	summary: string | null;
	plan: CompactionPlan;
}

const SUMMARY_INSTRUCTION =
	'Summarize the conversation below so it can replace those turns in a longer ' +
	'chat. Keep: what the user asked for, decisions made, names, numbers, file ' +
	'paths, and anything the assistant produced (images, videos, code) with the ' +
	'details needed to refer back to it. Drop pleasantries. Write it as notes in ' +
	`under ${SUMMARY_BUDGET_CHARS} characters. Do not address the user.`;

function transcribe(messages: CompactableMessage[]): string {
	return messages
		.map((message) => {
			const role = (message as { role?: string }).role ?? 'user';
			const content = (message as { content?: unknown }).content;
			const text =
				typeof content === 'string'
					? content
					: Array.isArray(content)
						? content
								.map((p: { text?: string }) => (typeof p?.text === 'string' ? p.text : '[media]'))
								.join(' ')
						: '';
			const calls = (message as { tool_calls?: unknown }).tool_calls;
			const attachments = ((message as { extra?: { type: string; name?: string }[] }).extra ?? [])
				.map((e) => `[${e.type}: ${e.name ?? ''}]`)
				.join(' ');
			return `${role}: ${text}${calls ? ` [tool call: ${JSON.stringify(calls)}]` : ''}${
				attachments ? ` ${attachments}` : ''
			}`;
		})
		.join('\n');
}

/** Drop any think-tag wrapper a fallback reasoning trace still carries. */
function stripThinking(text: string): string {
	return text
		.replace(/<\/?(think|thinking|reasoning)>/gi, ' ')
		.replace(/\s+/g, ' ')
		.trim();
}

/**
 * Ask the model to summarize the turns the planner set aside. Returns null if
 * the summary cannot be produced, which is a REFUSAL to compact: the caller
 * sends the conversation uncompacted and lets the server answer, rather than
 * quietly dropping the oldest half of the chat.
 */
export async function summarizeForCompaction(
	messages: CompactableMessage[],
	options: { model?: string | null; signal?: AbortSignal } = {}
): Promise<string | null> {
	let summary = '';
	let reasoning = '';
	try {
		await ChatService.sendMessage(
			[
				{ role: 'system', content: SUMMARY_INSTRUCTION },
				{ role: 'user', content: transcribe(messages) }
			],
			{
				...(options.model ? { model: options.model } : {}),
				temperature: 0.2,
				max_tokens: Math.ceil(SUMMARY_BUDGET_CHARS / 3),
				onChunk: (chunk: string) => {
					summary += chunk;
				},
				// A THINKING MODEL PUTS THE ANSWER SOMEWHERE ELSE. Qwen3-1.7B
				// streamed the whole summary through the reasoning channel and
				// nothing through content, so this returned null and compaction
				// silently declined on every turn (measured 2026-09-16). Keep the
				// reasoning text as the fallback rather than asking the model not
				// to think.
				onReasoningChunk: (chunk: string) => {
					reasoning += chunk;
				},
				onComplete: async (final?: string, reasoningContent?: string) => {
					if (final) summary = final;
					if (reasoningContent) reasoning = reasoningContent;
				},
			},
			undefined,
			options.signal
		);
	} catch {
		return null;
	}
	const trimmed = summary.trim() || stripThinking(reasoning);
	return trimmed.length > 0 ? trimmed : null;
}

/**
 * Plan, then summarize if needed. `nCtx` of 0 or less disables compaction.
 */
export async function compactForRequest(
	messages: CompactableMessage[],
	options: CompactionOptions & { model?: string | null; signal?: AbortSignal }
): Promise<CompactionResult> {
	const plan = planCompaction(messages, options);
	if (!options.nCtx || options.nCtx <= 0 || !plan.needed) {
		return { messages, summary: null, plan };
	}

	const summary = await summarizeForCompaction(plan.summarize, {
		model: options.model,
		signal: options.signal
	});
	if (!summary) return { messages, summary: null, plan };

	const note: CompactableMessage = {
		role: 'system',
		content: `Earlier in this conversation (summarized, ${plan.summarize.length} messages):\n${summary}`
	} as unknown as CompactableMessage;

	// The note goes after any real system message and before the kept tail, so
	// the model reads the standing instructions first.
	const systems = plan.keep.filter((m) => (m as { role?: string }).role === 'system');
	const rest = plan.keep.filter((m) => (m as { role?: string }).role !== 'system');

	return { messages: [...systems, note, ...rest], summary, plan };
}
