import { it, expect } from 'vitest';
import { ImageTrainingComparisonDB as db } from '$lib/services/image-training-comparison-db';
import { makeComparison } from '$lib/services/image-training-comparison';
it('persists exact requests and pixels in IndexedDB and marks abandoned work interrupted', async () => {
	const record = makeComparison({
		model: 'base',
		checkpoint: 'adapter',
		checkpointPath: '/adapter',
		jobId: `test-${Date.now()}`,
		prompt: 'subject character',
		seed: 42,
		strength: 0.6,
		size: '384x640',
		steps: 28,
		cfgScale: 5.5,
		negativePrompt: '',
		trainingConfig: { rank: 2 }
	});
	record.status = 'rendering_adapter';
	record.base.response = { created: 42, data: [{ b64_json: 'durable-pixels' }] };
	try {
		await db.save(record);
		const [loaded] = await db.list(record.jobId);
		expect(loaded.status).toBe('interrupted');
		expect(loaded.base.response).toEqual(record.base.response);
		expect(loaded.base.request.lora).toBeNull();
		expect(loaded.adapter.request).toEqual(record.adapter.request);
		expect(loaded.trainingConfig).toEqual({ rank: 2 });
	} finally {
		await db.remove(record.id);
	}
});
