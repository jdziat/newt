import { describe, expect, it } from 'vitest';
import {
	isChatSelectable,
	kindLabel,
	triageChatModels,
	type ClassifiableModel
} from '../../src/lib/utils/model-kind';

/**
 * P2-7 — the 27-raw-GGUF-filenames picker.
 *
 * THE BITE: implement any of this from the filename and these fail, because
 * every fixture below is named to mislead a filename heuristic. `nomic-embed-
 * text.gguf` is spelled like an embedder AND classified as one; `chat-embed-
 * assistant.gguf` is spelled like an embedder and is a chat model; `mmproj-
 * qwen.gguf` is spelled like a projector and is a chat model. Only the server's
 * `kind` distinguishes them, so a client that guesses gets three wrong.
 */

const model = (id: string, kind?: string, reason?: string): ClassifiableModel => ({
	id,
	kind,
	kind_reason: reason
});

describe('isChatSelectable — the server decides, never the filename', () => {
	it('offers a model the server classified as chat', () => {
		expect(isChatSelectable(model('Qwen3-30B-A3B-Q8_0.gguf', 'chat'))).toBe(true);
	});

	it.each([
		['embedding', 'qwen3-embedding-0.6b-f16.gguf'],
		['projector', 'gemma-4-26B-A4B-it-mmproj-BF16.gguf'],
		['diffusion', 'sd3.5_large-Q8_0.gguf']
	])('withholds a %s artifact', (kind, id) => {
		expect(isChatSelectable(model(id, kind))).toBe(false);
	});

	it('offers a chat model whose FILENAME reads like an embedder', () => {
		// The whole point. A filename heuristic hides this one; the server does not.
		expect(isChatSelectable(model('chat-embed-assistant-Q4_K_M.gguf', 'chat'))).toBe(true);
	});

	it('offers a chat model whose FILENAME reads like a projector', () => {
		expect(isChatSelectable(model('mmproj-qwen-instruct.gguf', 'chat'))).toBe(true);
	});

	it('withholds an embedder whose filename says nothing at all', () => {
		expect(isChatSelectable(model('model-00001-of-00003.gguf', 'embedding'))).toBe(false);
	});

	it('offers a model on a server that sends no kind at all', () => {
		// A pre-Phase-5 server. Hiding everything would be far worse than showing
		// the list this feature exists to shorten.
		expect(isChatSelectable(model('anything.gguf', undefined))).toBe(true);
	});

	it('offers a model whose kind the client has never heard of', () => {
		// Forward compatibility, and the same conservatism: exclusion requires
		// POSITIVE evidence, and an unrecognised string is not evidence.
		expect(isChatSelectable(model('future.gguf', 'reranker-v2'))).toBe(true);
	});
});

describe('triageChatModels', () => {
	const list: ClassifiableModel[] = [
		model('Qwen3-30B-A3B-Q8_0.gguf', 'chat'),
		model('qwen3-embedding-0.6b-f16.gguf', 'embedding', 'it pools to a vector'),
		model('gemma-4-mmproj-BF16.gguf', 'projector', 'carries a CLIP encoder'),
		model('sd3.5_large-Q8_0.gguf', 'diffusion', 'an image/video generation artifact'),
		model('chat-embed-assistant.gguf', 'chat'),
		model('legacy-server-model.gguf', undefined)
	];

	it('offers only the chat-capable models', () => {
		expect(triageChatModels(list).chat.map((m) => m.id)).toEqual([
			'Qwen3-30B-A3B-Q8_0.gguf',
			'chat-embed-assistant.gguf',
			'legacy-server-model.gguf'
		]);
	});

	it('returns the withheld models rather than dropping them', () => {
		// A picker that silently omits a model has replaced one confusing list
		// with a confusing absence. The disclosure is part of the fix.
		const { hidden } = triageChatModels(list);
		expect(hidden).toHaveLength(3);
		expect(hidden.map((h) => h.model.id)).toEqual([
			'qwen3-embedding-0.6b-f16.gguf',
			'gemma-4-mmproj-BF16.gguf',
			'sd3.5_large-Q8_0.gguf'
		]);
	});

	it('repeats the server’s own reason, so the claim is disputable', () => {
		const { hidden } = triageChatModels(list);
		expect(hidden[0].reason).toBe('it pools to a vector');
		expect(hidden[0].label).toBe('Embedding');
	});

	it('falls back to a reason when the server sent none', () => {
		const { hidden } = triageChatModels([model('x.gguf', 'embedding')]);
		expect(hidden[0].reason).toContain('embedding');
	});

	it('preserves order within the chat half', () => {
		const { chat } = triageChatModels(list);
		expect(chat[0].id).toBe('Qwen3-30B-A3B-Q8_0.gguf');
	});

	it('handles an empty list', () => {
		expect(triageChatModels([])).toEqual({ chat: [], hidden: [] });
	});

	it('never withholds every model on an unclassified server', () => {
		// The catastrophic failure mode: a server that stops sending `kind` must
		// not produce an empty picker.
		const legacy = list.map((m) => ({ id: m.id }));
		expect(triageChatModels(legacy).chat).toHaveLength(list.length);
		expect(triageChatModels(legacy).hidden).toHaveLength(0);
	});
});

describe('kindLabel', () => {
	it('names each kind in words an operator uses', () => {
		expect(kindLabel('embedding')).toBe('Embedding');
		expect(kindLabel('projector')).toBe('Vision/audio projector');
		expect(kindLabel('diffusion')).toBe('Image/video model');
		expect(kindLabel('chat')).toBe('Chat');
	});

	it('does not invent a name for a kind it does not know', () => {
		expect(kindLabel('reranker')).toBe('Unclassified');
		expect(kindLabel(undefined)).toBe('Unclassified');
	});
});
