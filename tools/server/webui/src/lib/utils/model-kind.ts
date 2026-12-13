/**
 * Which listed models can actually answer a chat request.
 *
 * P2-7: the chat model picker was 27 raw GGUF filenames including an embedder
 * and a diffusion model that cannot chat. Router mode used to emit `{id,
 * status}` and nothing else, so the UI had nothing to filter on and the only
 * available heuristic would have been the filename.
 *
 * IT IS NOT DONE HERE, AND MUST NOT BE. This repository's history punishes
 * filename heuristics -- the registry keys on bare filenames, `classify-
 * models.sh` still detects mmproj by naming convention, and the fallout is
 * written up in `the model registry configuration`. The server now
 * classifies each preset from the GGUF's own KV section (`general.architecture`,
 * `diffusion.*`, `clip.*`, `{arch}.pooling_type`, the presence of a tokenizer)
 * and from the operator's own preset flags (`--embeddings`, `--pooling`). This
 * module reads that answer and does no inference of its own.
 *
 * THE ONE JUDGEMENT CALL: absence is not evidence. A pre-Phase-5 server sends no
 * `kind` at all, and a GGUF whose header cannot be read is reported as `chat`
 * deliberately. Both must remain SELECTABLE, because hiding a working chat model
 * is a worse failure than showing one extra row.
 */

/** The kinds the server can report. Anything else is treated as unclassified. */
export const MODEL_KIND_CHAT = 'chat';
export const MODEL_KIND_EMBEDDING = 'embedding';
export const MODEL_KIND_PROJECTOR = 'projector';
export const MODEL_KIND_DIFFUSION = 'diffusion';

/** The minimum shape this module needs. Deliberately not the full API type. */
export interface ClassifiableModel {
	id: string;
	kind?: string;
	kind_reason?: string;
	capabilities?: string[];
	architecture?: string;
}

/**
 * The kinds that are positively NOT chat. Membership here is the only thing
 * that hides a row, so the list is closed and short: a kind the client has
 * never heard of falls through to selectable.
 */
const NON_CHAT_KINDS = new Set<string>([
	MODEL_KIND_EMBEDDING,
	MODEL_KIND_PROJECTOR,
	MODEL_KIND_DIFFUSION
]);

/**
 * True when this entry may be offered as a chat model.
 *
 * Excluded ONLY on positive server-side evidence that it is something else.
 */
export function isChatSelectable(model: ClassifiableModel): boolean {
	const kind = model.kind;
	if (!kind) {
		// A server that predates the classification, or one that did not answer.
		return true;
	}
	return !NON_CHAT_KINDS.has(kind);
}

/** A human label for a hidden kind, used in the "N hidden" disclosure. */
export function kindLabel(kind: string | undefined): string {
	switch (kind) {
		case MODEL_KIND_EMBEDDING:
			return 'Embedding';
		case MODEL_KIND_PROJECTOR:
			return 'Vision/audio projector';
		case MODEL_KIND_DIFFUSION:
			return 'Image/video model';
		case MODEL_KIND_CHAT:
			return 'Chat';
		default:
			return 'Unclassified';
	}
}

export interface TriagedModels<T extends ClassifiableModel> {
	/** Offerable as chat models, in the order given. */
	chat: T[];
	/** Positively classified as something else, with the server's own reason. */
	hidden: Array<{ model: T; kind: string; label: string; reason: string }>;
}

/**
 * Split a model list into what the picker offers and what it withholds.
 *
 * The hidden half is returned rather than discarded: an operator who cannot find
 * a model needs to see that it was hidden and why, or the picker has replaced
 * one confusing list with a silent omission.
 */
export function triageChatModels<T extends ClassifiableModel>(models: T[]): TriagedModels<T> {
	const chat: T[] = [];
	const hidden: TriagedModels<T>['hidden'] = [];

	for (const model of models) {
		if (isChatSelectable(model)) {
			chat.push(model);
		} else {
			hidden.push({
				model,
				kind: model.kind as string,
				label: kindLabel(model.kind),
				reason: model.kind_reason ?? `classified server-side as ${model.kind}`
			});
		}
	}

	return { chat, hidden };
}
