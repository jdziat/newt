import Dexie, { type EntityTable } from 'dexie';
export interface VideoDraftAsset {
	id: string;
	name: string;
	mime: string;
	data: string | null;
}
export interface VideoDraft {
	prompt: string;
	negativePrompt: string;
	frames: number | null;
	fps: number;
	steps: number;
	cfgScale: number;
	seed: number;
	showAdvanced: boolean;
	modelId: string | null;
	modelName: string | null;
	source: VideoDraftAsset | null;
	middle: VideoDraftAsset | null;
	end: VideoDraftAsset | null;
}
export const VIDEO_DRAFT_KEY = 'llama-video-draft-v1';
export function emptyVideoDraft(): VideoDraft {
	return {
		prompt: '',
		negativePrompt: '',
		frames: null,
		fps: 8,
		steps: 25,
		cfgScale: 7,
		seed: -1,
		showAdvanced: false,
		modelId: null,
		modelName: null,
		source: null,
		middle: null,
		end: null
	};
}
export function videoDraftMetadata(draft: VideoDraft): VideoDraft {
	const strip = (asset: VideoDraftAsset | null) => (asset ? { ...asset, data: null } : null);
	return {
		...draft,
		source: strip(draft.source),
		middle: strip(draft.middle),
		end: strip(draft.end)
	};
}
const record = (v: unknown): v is Record<string, unknown> =>
	typeof v === 'object' && v !== null && !Array.isArray(v);
const finite = (v: unknown) => typeof v === 'number' && Number.isFinite(v);
const asset = (v: unknown) =>
	v === null ||
	(record(v) &&
		typeof v.id === 'string' &&
		typeof v.name === 'string' &&
		['image/png', 'image/jpeg', 'image/webp', 'image/bmp'].includes(String(v.mime)) &&
		(v.data === null || typeof v.data === 'string'));
export function isVideoDraft(v: unknown): v is VideoDraft {
	return (
		record(v) &&
		typeof v.prompt === 'string' &&
		typeof v.negativePrompt === 'string' &&
		(v.frames === null || finite(v.frames)) &&
		finite(v.fps) &&
		finite(v.steps) &&
		finite(v.cfgScale) &&
		finite(v.seed) &&
		typeof v.showAdvanced === 'boolean' &&
		(v.modelId === null || typeof v.modelId === 'string') &&
		(v.modelName === null || typeof v.modelName === 'string') &&
		asset(v.source) &&
		asset(v.middle) &&
		asset(v.end)
	);
}
class VideoDraftDatabase extends Dexie {
	drafts!: EntityTable<{ id: string; draft: VideoDraft }, 'id'>;
	assets!: EntityTable<VideoDraftAsset, 'id'>;
	constructor() {
		super('LlamaVideoDrafts');
		this.version(1).stores({ drafts: 'id', assets: 'id' });
	}
}
const db = new VideoDraftDatabase();
export const VideoDraftDB = {
	async load(fallback: VideoDraft | null): Promise<VideoDraft> {
		const candidate: unknown = fallback ?? (await db.drafts.get('current'))?.draft;
		const draft = isVideoDraft(candidate) ? videoDraftMetadata(candidate) : emptyVideoDraft();
		for (const slot of ['source', 'middle', 'end'] as const) {
			const ref = draft[slot];
			if (ref) {
				const saved = await db.assets.get(ref.id);
				if (
					saved &&
					saved.mime === ref.mime &&
					saved.name === ref.name &&
					typeof saved.data === 'string'
				)
					draft[slot] = saved;
			}
		}
		return draft;
	},
	async save(draft: VideoDraft): Promise<void> {
		const assets = [draft.source, draft.middle, draft.end].filter(
			(a): a is VideoDraftAsset => a !== null
		);
		await db.transaction('rw', db.drafts, db.assets, async () => {
			for (const asset of assets)
				if (asset.data !== null && !(await db.assets.get(asset.id)))
					await db.assets.put({ ...asset });
			await db.drafts.put({ id: 'current', draft: videoDraftMetadata(draft) });
			const keep = new Set(assets.map((a) => a.id));
			await db.assets.filter((asset) => !keep.has(asset.id)).delete();
		});
	}
};
let sequence = 0;
export function videoDraftAsset(
	data: string | null,
	name: string,
	mime: string,
	previous: VideoDraftAsset | null
): VideoDraftAsset | null {
	if (!name && !data) return null;
	if (previous && previous.data === data && previous.name === name && previous.mime === mime)
		return previous;
	return {
		id: `video-asset-${Date.now().toString(36)}-${++sequence}-${Math.random().toString(36).slice(2)}`,
		data,
		name,
		mime
	};
}
