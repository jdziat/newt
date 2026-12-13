import Dexie, { type EntityTable } from 'dexie';
import type { ImageTrainingComparisonRecord } from './image-training-comparison';
class ComparisonDatabase extends Dexie {
	comparisons!: EntityTable<ImageTrainingComparisonRecord, 'id'>;
	constructor() {
		super('LlamaImageTrainingComparisons');
		this.version(1).stores({ comparisons: 'id,created,jobId' });
	}
}
const db = new ComparisonDatabase();
export const ImageTrainingComparisonDB = {
	async save(record: ImageTrainingComparisonRecord) {
		await db.comparisons.put(record);
	},
	async list(jobId: string) {
		const rows = await db.comparisons.where('jobId').equals(jobId).reverse().sortBy('created');
		return rows.map((row) =>
			['pending', 'rendering_base', 'rendering_adapter'].includes(row.status)
				? {
						...row,
						status: 'interrupted' as const,
						error:
							'This comparison was interrupted. Saved results are retained; start a new comparison to try again.'
					}
				: row
		);
	},
	async remove(id: string) {
		await db.comparisons.delete(id);
	}
};
