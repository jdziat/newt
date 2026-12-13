import {
	emptyVideoDraft,
	isVideoDraft,
	videoDraftMetadata,
	VideoDraftDB,
	VIDEO_DRAFT_KEY,
	type VideoDraft
} from '$lib/services/video-draft';
export class VideoDraftStore {
	draft = $state<VideoDraft>(emptyVideoDraft());
	ready = $state(false);
	saved = $state(false);
	private revision = 0;
	warning = $state<string | null>(null);
	private loading: Promise<void> | null = null;
	private saving: Promise<void> = Promise.resolve();
	load(): Promise<void> {
		if (this.ready) return Promise.resolve();
		return (this.loading ??= this.hydrate());
	}
	private async hydrate() {
		let metadata: VideoDraft | null = null;
		try {
			const saved: unknown = JSON.parse(localStorage.getItem(VIDEO_DRAFT_KEY) ?? 'null');
			if (isVideoDraft(saved)) metadata = videoDraftMetadata(saved);
		} catch {
			/* Optional storage. */
		}
		try {
			this.draft = await VideoDraftDB.load(metadata);
		} catch {
			this.draft = metadata ?? emptyVideoDraft();
			this.warning =
				'Browser storage is unavailable. Attachments cannot be recovered after this page closes.';
		}
		this.ready = true;
	}
	update(draft: VideoDraft) {
		this.draft = draft;
		this.saved = false;
		const revision = ++this.revision;
		let metadataSaved = true;
		try {
			localStorage.setItem(VIDEO_DRAFT_KEY, JSON.stringify(videoDraftMetadata(draft)));
		} catch {
			metadataSaved = false;
			try {
				localStorage.removeItem(VIDEO_DRAFT_KEY);
			} catch {
				/* Optional storage. */
			}
		}
		// Serialize complete snapshots so a slow earlier save cannot resurrect a reset.
		this.saving = this.saving.then(async () => {
			try {
				await VideoDraftDB.save(draft);
				if (revision === this.revision) this.saved = true;
				this.warning = metadataSaved
					? null
					: 'Draft saved in browser database; browser settings storage is unavailable.';
			} catch {
				this.warning =
					'The draft could not be saved to browser storage. Keep this page open; attachments may need to be reattached after reload.';
			}
		});
	}
	async flush() {
		await this.saving;
	}
}
export const videoDraftStore = new VideoDraftStore();
