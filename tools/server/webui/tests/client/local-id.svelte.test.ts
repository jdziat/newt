import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

// PLAIN-HTTP LAN ORIGINS HAVE NO crypto.randomUUID. It is a secure-context API:
// present on localhost (where every test and every dev run happens) and absent
// on http://192.168.x.x, which is how every fleet host serves this UI. Reported
// 2026-09-15 from a keystroke in the chat box:
//
//   TypeError: crypto.randomUUID is not a function
//       at T6.begin ... at HTMLTextAreaElement.Y (keydown)
//
// so chat drafts threw on every keypress of the deployed UI while passing here.
//
// THE BITE: put crypto.randomUUID() back in any of the three call sites and the
// matching case throws instead of returning an id.

const { localId } = await import('$lib/utils/local-id');
const { ChatDraft } = await import('$lib/services/chat-draft.svelte');
const { presetsStore } = await import('$lib/stores/presets.svelte');
const { systemPromptsStore } = await import('$lib/stores/system-prompts.svelte');

/** A crypto object shaped like an insecure origin's: no randomUUID. */
function withoutRandomUUID<T>(run: () => T): T {
	const real = globalThis.crypto;
	const stub = {
		getRandomValues: (a: Uint8Array) => real.getRandomValues(a),
		subtle: real.subtle
	} as unknown as Crypto;
	vi.stubGlobal('crypto', stub);
	try {
		expect(typeof globalThis.crypto.randomUUID).not.toBe('function');
		return run();
	} finally {
		vi.unstubAllGlobals();
	}
}

describe('client-side ids work on an insecure origin', () => {
	beforeEach(() => {
		localStorage.clear();
	});
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it('localId returns distinct ids with and without crypto.randomUUID', () => {
		const secure = new Set([localId(), localId(), localId()]);
		expect(secure.size).toBe(3);
		const insecure = withoutRandomUUID(() => new Set([localId('x'), localId('x'), localId('x')]));
		expect(insecure.size, 'the fallback must not collide').toBe(3);
		for (const id of insecure) expect(id.startsWith('x-')).toBe(true);
	});

	it('a chat draft can begin on an insecure origin', () => {
		const draft = new ChatDraft(undefined);
		const id = withoutRandomUUID(() => draft.begin({ message: 'hello', files: [] }));
		expect(id, 'begin() threw on the deployed UI for exactly this reason').toBeTruthy();
	});

	it('saving a preset and a system prompt works on an insecure origin', () => {
		withoutRandomUUID(() => {
			presetsStore.saveCurrentAsPreset('a preset');
			systemPromptsStore.add('a prompt', 'be brief');
		});
		expect(presetsStore.presets[0]?.id).toBeTruthy();
		expect(systemPromptsStore.prompts[0]?.id).toBeTruthy();
	});
});
