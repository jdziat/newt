/**
 * CONTEXT COMPACTION: deciding what a long conversation sends.
 *
 * The server's own overflow handling is not usable for chat. `ctx_shift`
 * evicts a window out of the middle of the raw token stream, which cuts
 * messages in half and can orphan a tool result from the call it answers; and
 * it is force-disabled whenever an mmproj is loaded
 * (tools/server/server-context.cpp:813). Past that point the server stops the
 * turn with `truncated = true` and `finish_reason: length`, which is how a long
 * conversation dies today.
 *
 * So compaction happens here, on whole messages, before the request is built.
 * This module is the DECISION half and is deliberately pure: it says what to
 * summarize and what to keep verbatim, and never calls a model or a store.
 */
import type { ApiChatMessageData } from '$lib/types/api';
import type { DatabaseMessage, DatabaseMessageExtra } from '$lib/types/database';
import { AttachmentType } from '$lib/enums';

export type CompactableMessage = (DatabaseMessage | ApiChatMessageData) & {
	extra?: DatabaseMessageExtra[];
};

export interface CompactionOptions {
	/** The model's context window, in tokens. */
	nCtx: number;
	/** Tokens held back for the reply. */
	reserveTokens?: number;
	/** Recent turns that are never summarized. */
	keepTailMessages?: number;
	/** Fraction of nCtx that may be spent on the prompt before compacting. */
	headroom?: number;
}

export interface CompactionPlan {
	/** True when the prompt does not fit and messages must be summarized. */
	needed: boolean;
	/** Oldest messages, to be replaced by a summary. Empty when not needed. */
	summarize: CompactableMessage[];
	/** Messages that go to the model verbatim, in order. */
	keep: CompactableMessage[];
	/** Estimated prompt tokens before compaction. */
	estimatedTokens: number;
	/** Budget the prompt had to fit in. */
	budget: number;
	/**
	 * True when even the pinned tail does not fit. Nothing is summarized away
	 * silently in that case: the caller has to tell the user.
	 */
	overflow: boolean;
}

/**
 * Four characters per token is the usual English rule of thumb and is what the
 * webui already assumes elsewhere. It is an ESTIMATE: it decides when to
 * compact, never what the server accepts, so erring high costs a needless
 * summary and erring low costs a retry.
 */
export const CHARS_PER_TOKEN = 4;

/**
 * A 1024x1024 image is ~1600 tokens through a SigLIP-class tower after
 * merging. Charging a flat, deliberately generous cost keeps a transcript full
 * of generated pictures from sailing past the window while the text estimate
 * says it fits.
 */
export const IMAGE_TOKEN_COST = 1600;
export const AUDIO_TOKEN_COST = 800;

/** Upper bound on the summary text the summarizer is asked for. */
export const SUMMARY_BUDGET_CHARS = 3000;

function textOf(message: CompactableMessage): string {
	const content = (message as { content?: unknown }).content;
	if (typeof content === 'string') return content;
	if (Array.isArray(content)) {
		return content
			.map((part) => (typeof part?.text === 'string' ? part.text : ''))
			.join('');
	}
	return '';
}

/** Rough token cost of one message, attachments included. */
export function estimateMessageTokens(message: CompactableMessage): number {
	let tokens = Math.ceil(textOf(message).length / CHARS_PER_TOKEN);

	// The reasoning trace is not replayed to the model, so it is not charged.
	const calls = (message as { tool_calls?: unknown }).tool_calls;
	if (calls) tokens += Math.ceil(JSON.stringify(calls).length / CHARS_PER_TOKEN);

	for (const extra of (message as { extra?: DatabaseMessageExtra[] }).extra ?? []) {
		if (extra.type === AttachmentType.IMAGE) tokens += IMAGE_TOKEN_COST;
		else if (extra.type === AttachmentType.AUDIO) tokens += AUDIO_TOKEN_COST;
		else if (extra.type === AttachmentType.TEXT || extra.type === AttachmentType.LEGACY_CONTEXT)
			tokens += Math.ceil((extra.content?.length ?? 0) / CHARS_PER_TOKEN);
		else if (extra.type === AttachmentType.PDF)
			tokens += extra.processedAsImages && extra.images
				? extra.images.length * IMAGE_TOKEN_COST
				: Math.ceil((extra.content?.length ?? 0) / CHARS_PER_TOKEN);
	}

	// Per-message role and delimiter overhead the template adds.
	return tokens + 4;
}

export function estimateConversationTokens(messages: CompactableMessage[]): number {
	return messages.reduce((total, message) => total + estimateMessageTokens(message), 0);
}

function isSystem(message: CompactableMessage): boolean {
	return (message as { role?: string }).role === 'system';
}

/**
 * A tool result is only valid next to the assistant turn that asked for it;
 * dropping either half makes the server reject the whole request. So a cut may
 * not land between them: walk the boundary back past any tool message and past
 * the assistant turn carrying the tool_calls.
 */
function safeBoundary(messages: CompactableMessage[], index: number): number {
	let i = index;
	while (i > 0 && (messages[i] as { role?: string }).role === 'tool') i--;
	if (i > 0 && (messages[i - 1] as { tool_calls?: unknown }).tool_calls) i--;
	return i;
}

/**
 * Decide what to summarize. The system message and the tail always survive;
 * everything between them is offered to the summarizer, oldest first, until the
 * estimate fits the budget.
 */
export function planCompaction(
	messages: CompactableMessage[],
	options: CompactionOptions
): CompactionPlan {
	const {
		nCtx,
		reserveTokens = 2048,
		keepTailMessages = 6,
		headroom = 0.9
	} = options;

	const budget = Math.max(0, Math.floor(nCtx * headroom) - reserveTokens);
	const estimatedTokens = estimateConversationTokens(messages);

	if (estimatedTokens <= budget || messages.length === 0) {
		return { needed: false, summarize: [], keep: messages, estimatedTokens, budget, overflow: false };
	}

	const systemMessages = messages.filter(isSystem);
	const body = messages.filter((m) => !isSystem(m));

	// The tail is pinned, and the cut is moved back so no tool pair is split.
	let cut = Math.max(0, body.length - keepTailMessages);
	cut = safeBoundary(body, cut);

	const summarize = body.slice(0, cut);
	const keep = [...systemMessages, ...body.slice(cut)];

	// A summary costs tokens too; charge a ceiling for it up front.
	const pinned = estimateConversationTokens(keep) + Math.ceil(SUMMARY_BUDGET_CHARS / CHARS_PER_TOKEN);

	return {
		needed: summarize.length > 0,
		summarize,
		keep,
		estimatedTokens,
		budget,
		overflow: summarize.length === 0 || pinned > budget
	};
}
