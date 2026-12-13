import Dexie, { type EntityTable } from 'dexie';
import type { StoredGeneration } from '$lib/types';

const MAX_IMAGE_GENERATIONS = 200;
const MAX_VIDEO_GENERATIONS = 50;

class GenerationsDatabase extends Dexie {
	generations!: EntityTable<StoredGeneration, 'id'>;

	constructor() {
		super('LlamaGenerations');
		this.version(1).stores({
			generations: 'id, type, created'
		});
	}
}

const db = new GenerationsDatabase();

export class GenerationsDB {
	static async getAll(): Promise<StoredGeneration[]> {
		return db.generations.orderBy('created').reverse().toArray();
	}

	static async getByType(type: 'image' | 'video'): Promise<StoredGeneration[]> {
		const rows = await db.generations.where('type').equals(type).sortBy('created');
		return rows.reverse();
	}

	static async add(generation: StoredGeneration): Promise<void> {
		await db.generations.add(generation);
		await this.pruneOld(generation.type);
	}

	static async remove(id: string): Promise<void> {
		await db.generations.delete(id);
	}

	static async clearAll(): Promise<void> {
		await db.generations.clear();
	}

	/**
	 * PINNED ROWS SURVIVE, and so does the count of what went.
	 *
	 * This deleted everything of a type, which made "Clear images" a one-click
	 * loss of work the user had no way to protect. A pin is how they say a
	 * render is not part of "all"; deleting it singly still works.
	 */
	static async clearByType(type: 'image' | 'video'): Promise<{ deleted: string[]; kept: number }> {
		const rows = await db.generations.where('type').equals(type).toArray();
		const doomed = rows.filter((r) => !r.pinned).map((r) => r.id);
		await db.generations.bulkDelete(doomed);
		return { deleted: doomed, kept: rows.length - doomed.length };
	}

	static async setPinned(id: string, pinned: boolean): Promise<void> {
		await db.generations.update(id, { pinned });
	}

	static async setLabels(id: string, labels: string[]): Promise<void> {
		await db.generations.update(id, { labels });
	}

	private static async pruneOld(type: 'image' | 'video'): Promise<void> {
		const limit = type === 'image' ? MAX_IMAGE_GENERATIONS : MAX_VIDEO_GENERATIONS;
		const all = (await db.generations.where('type').equals(type).sortBy('created')).reverse();

		// A PIN OUTRANKS THE CAP. Pruning by age alone would quietly evict the
		// one render the user marked as worth keeping, which is the opposite of
		// what pinning it meant.
		if (all.length > limit) {
			const toDelete = all
				.slice(limit)
				.filter((g) => !g.pinned)
				.map((g) => g.id);
			if (toDelete.length > 0) await db.generations.bulkDelete(toDelete);
		}
	}
}
