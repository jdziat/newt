import Dexie, { type EntityTable } from 'dexie';
import { localId } from '$lib/utils/local-id';

export interface ChatDraftContent {
	message: string;
	files: ChatUploadedFile[];
}
interface SavedDraft extends ChatDraftContent {
	key: string;
	pending: (ChatDraftContent & { id: string }) | null;
}
class DraftDatabase extends Dexie {
	drafts!: EntityTable<SavedDraft, 'key'>;
	constructor() {
		super('LlamaChatDrafts');
		this.version(1).stores({ drafts: 'key' });
	}
}
export const chatDraftDB = new DraftDatabase();

// Copy Svelte proxies to ordinary records before IndexedDB structured cloning.
function content(value: ChatDraftContent): ChatDraftContent {
	return {
		message: value.message,
		files: value.files.map((f) => ({
			id: f.id,
			name: f.name,
			size: f.size,
			type: f.type,
			file: f.file,
			...(f.preview !== undefined ? { preview: f.preview } : {}),
			...(f.textContent !== undefined ? { textContent: f.textContent } : {})
		}))
	};
}
export class ChatDraft {
	message = $state('');
	files = $state<ChatUploadedFile[]>([]);
	pending = $state<(ChatDraftContent & { id: string }) | null>(null);
	ready = $state(false);
	recoveryVersion = $state(0);
	error = $state('');
	private queue: Promise<unknown> = Promise.resolve();
	readonly loaded: Promise<void>;
	revision = 0;
	private fileGeneration = 0;
	private fileDestinations = new Map<number, ChatDraft>();
	constructor(readonly key: string | undefined) {
		this.loaded = this.load();
	}
	private async load() {
		try {
			const saved = this.key ? await chatDraftDB.drafts.get(this.key) : undefined;
			if (saved) {
				this.message = saved.message;
				this.files = saved.files;
				// A pending record from a previous page lifetime was never acknowledged.
				if (saved.pending) {
					this.message = [saved.pending.message, this.message].filter(Boolean).join('\n\n');
					const ids = new Set(this.files.map((f) => f.id));
					this.files = [...saved.pending.files.filter((f) => !ids.has(f.id)), ...this.files];
				}
			}
		} catch {
			this.storageError();
		}
		this.ready = true;
	}
	private storageError() {
		this.error =
			'Your draft is available in this tab, but could not be saved for reload. Keep this tab open and try again.';
	}
	update(value: ChatDraftContent) {
		if (
			value.message === this.message &&
			value.files.length === this.files.length &&
			value.files.every((f, i) => f.id === this.files[i].id)
		)
			return this.queue;
		this.revision++;
		const copied = content(value);
		this.message = copied.message;
		this.files = copied.files;
		return this.save();
	}
	private save() {
		if (!this.key || !this.ready) return Promise.resolve();
		const snapshot: SavedDraft = {
			key: this.key,
			...content(this),
			pending: this.pending ? { ...content(this.pending), id: this.pending.id } : null
		};
		this.queue = this.queue.then(async () => {
			try {
				await chatDraftDB.drafts.put(snapshot);
				this.error = '';
			} catch {
				this.storageError();
			}
		});
		return this.queue;
	}
	begin(value: ChatDraftContent) {
		const id = localId('draft');
		this.pending = { ...content(value), id };
		this.message = '';
		this.files = [];
		void this.save();
		return id;
	}
	accept(id: string) {
		if (this.pending?.id !== id) return;
		this.pending = null;
		void this.save();
	}
	recover(id: string) {
		if (this.pending?.id !== id) return;
		const old = this.pending;
		this.pending = null;
		this.message = [old.message, this.message].filter(Boolean).join('\n\n');
		const ids = new Set(this.files.map((f) => f.id));
		this.files = [...old.files.filter((f) => !ids.has(f.id)), ...this.files];
		this.recoveryVersion++;
		void this.save();
	}
	captureFileAppender() {
		const generation = this.fileGeneration;
		return (files: ChatUploadedFile[]) =>
			(this.fileDestinations.get(generation) ?? this).appendFiles(files);
	}
	forwardPendingFiles(destination: ChatDraft) {
		this.fileDestinations.set(this.fileGeneration++, destination);
	}
	appendFiles(files: ChatUploadedFile[]) {
		void this.update({ message: this.message, files: [...this.files, ...files] });
		this.recoveryVersion++;
	}
	retry() {
		return this.save();
	}
	flush() {
		return this.queue;
	}
}
const drafts = new Map<string, ChatDraft>();
export function getChatDraft(key?: string): ChatDraft {
	if (!key) return new ChatDraft(undefined);
	let draft = drafts.get(key);
	if (!draft) {
		draft = new ChatDraft(key);
		drafts.set(key, draft);
	}
	return draft;
}

// First-send navigation assigns a conversation ID. Move only the remaining
// composer contents, never the acknowledged submitted snapshot.
export async function moveNewChatDraft(destinationKey: string) {
	const source = getChatDraft('new-chat'),
		destination = getChatDraft(destinationKey);
	await Promise.all([source.loaded, destination.loaded]);
	let previousSource = content(source);
	let base = content(destination);
	let contribution = content(source);
	while (true) {
		const sourceRevision = source.revision;
		const ids = new Set(base.files.map((f) => f.id));
		const saved = destination.update({
			message:
				contribution.message === base.message
					? base.message
					: [contribution.message, base.message].filter(Boolean).join('\n\n'),
			files: [...contribution.files.filter((f) => !ids.has(f.id)), ...base.files]
		});
		const destinationRevision = destination.revision;
		await saved;
		destination.recoveryVersion++;
		if (destination.error) return;
		if (source.revision === sourceRevision) {
			source.forwardPendingFiles(destination);
			await source.update({ message: '', files: [] });
			return;
		}
		const nextSource = content(source);
		if (destination.revision !== destinationRevision) {
			// Input in the destination takes ownership of the displayed draft. Keep it
			// intact and merge only source edits/uploads arriving since the last copy.
			base = content(destination);
			contribution = { message: '', files: [] };
		}
		if (nextSource.message !== previousSource.message) contribution.message = nextSource.message;
		const oldIds = new Set(previousSource.files.map((f) => f.id));
		const currentIds = new Set(nextSource.files.map((f) => f.id));
		contribution.files = [
			...contribution.files.filter((f) => currentIds.has(f.id)),
			...nextSource.files.filter((f) => !oldIds.has(f.id))
		];
		previousSource = nextSource;
	}
}
