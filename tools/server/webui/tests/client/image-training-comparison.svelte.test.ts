import { it, expect, vi, afterEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import ImageTrainingComparison from '$lib/components/app/training/ImageTrainingComparison.svelte';
import type { ImageTrainingJob } from '$lib/services/diffusion-training';
const fixture = vi.hoisted(() => ({
	rows: [] as any[],
	training: false,
	active: null as any,
	waitAt: '',
	listGate: null as Promise<void> | null,
	gate: null as Promise<void> | null,
	calls: [] as string[]
}));
vi.mock('$lib/utils', () => ({ getJsonHeaders: () => ({ 'Content-Type': 'application/json' }) }));
vi.mock('$lib/services/image-training-comparison-db', () => ({
	ImageTrainingComparisonDB: {
		list: async () => {
			const rows = structuredClone(fixture.rows);
			if (fixture.listGate) await fixture.listGate;
			return rows;
		},
		save: async (row: any) => {
			fixture.rows = [structuredClone(row), ...fixture.rows.filter((r) => r.id !== row.id)];
		},
		remove: async (id: string) => {
			fixture.rows = fixture.rows.filter((r) => r.id !== id);
		}
	}
}));
vi.mock('$lib/stores/diffusion-models.svelte', () => ({
	diffusionModelsStore: {
		imageModels: [{ id: 'base.gguf', path: '/models/base.gguf' }],
		loraModels: [{ id: 'epoch2.gguf', path: '/models/epoch2.gguf' }],
		fetchModels: async () => {
			fixture.calls.push('registry');
			if (fixture.waitAt === 'registry') await fixture.gate;
		},
		error: null
	}
}));
vi.mock('$lib/stores/generation-activity.svelte', () => ({
	activityStore: {
		get activeGeneration() {
			return fixture.active;
		},
		setActive(_kind: string, _title: string, details: { startedAt: number }) {
			fixture.active = { startedAt: details.startedAt };
		},
		updateImageProgress() {},
		clearActive() {
			fixture.active = null;
		}
	}
}));
vi.mock('$lib/services/image-generation', () => ({
	ImageGenerationService: {
		getStatus: async () => {
			fixture.calls.push('status');
			if (fixture.waitAt === 'status') await fixture.gate;
			return { is_generating: false };
		}
	}
}));
vi.mock('$lib/services/video-generation', () => ({
	VideoGenerationService: { getStatus: async () => ({ is_generating: false }) }
}));
vi.mock('$lib/services/generation-cancel', () => ({
	GenerationCancelService: { cancelImage: async () => {} }
}));
vi.mock('$lib/services/diffusion-training', () => ({
	diffusionTraining: {
		jobs: async () => {
			fixture.calls.push('jobs');
			if (fixture.waitAt === 'jobs') await fixture.gate;
			return { jobs: fixture.training ? [{ status: 'training' }] : [] };
		}
	},
	trainingTerminal: (status: string) => status === 'completed',
	resolveTrainingModel: (rows: any[], id: string) =>
		rows.find((row) => row.id === id || row.path === id)
}));
const job = {
	id: 'job2',
	base_model: '/models/base.gguf',
	status: 'completed',
	config: { rank: 2 },
	batch: 'batch',
	output_name: 'epoch2',
	step: 2,
	total_steps: 2,
	epoch: 2,
	total_epochs: 2,
	last_loss: 0.1,
	last_lr: 0.0001,
	eta_seconds: 0,
	checkpoints: []
} satisfies ImageTrainingJob;
const png =
	'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a6S8AAAAASUVORK5CYII=';
afterEach(() => {
	vi.unstubAllGlobals();
	fixture.rows = [];
	fixture.training = false;
	fixture.active = null;
	fixture.waitAt = '';
	fixture.listGate = null;
	fixture.gate = null;
	fixture.calls = [];
});
it('requires a click, sends matched requests sequentially and restores saved pixels/provenance on remount', async () => {
	const requests: any[] = [];
	vi.stubGlobal(
		'fetch',
		vi.fn(async (_url, init) => {
			requests.push(JSON.parse(init.body));
			return new Response(JSON.stringify({ created: 42, data: [{ b64_json: png }] }), {
				headers: { 'content-type': 'application/json' }
			});
		})
	);
	let screen = render(ImageTrainingComparison, {
		job,
		artifact: '/models/epoch2.gguf',
		prompt: 'subject character left of chair',
		seed: 42,
		strength: 0.6
	});
	expect(requests).toHaveLength(0);
	await page.getByRole('button', { name: 'Compare base and checkpoint', exact: true }).click();
	await expect.element(page.getByText(/Status: completed/)).toBeVisible();
	expect(requests).toHaveLength(2);
	expect(fixture.active).toBeNull();
	expect(requests[0].lora).toBeNull();
	expect(requests[1].lora).toEqual({ name: 'epoch2.gguf', scale: 0.6 });
	expect({ ...requests[0], lora: null }).toEqual({ ...requests[1], lora: null });
	await expect
		.element(page.getByRole('img', { name: 'Base model comparison result 1' }))
		.toBeVisible();
	await expect
		.element(page.getByRole('img', { name: 'Selected checkpoint comparison result 1' }))
		.toBeVisible();
	screen.unmount();
	screen = render(ImageTrainingComparison, {
		job,
		artifact: '/models/epoch2.gguf',
		prompt: 'different current form',
		seed: 99,
		strength: 1
	});
	await expect.element(page.getByText(/Status: completed/)).toBeVisible();
	expect(requests).toHaveLength(2);
	await expect.element(page.getByText('subject character left of chair', { exact: true })).toBeVisible();
	expect(fixture.rows[0].base.response.data[0].b64_json).toBe(png);
	screen.unmount();
});
it('does not generate while the server reports active training', async () => {
	fixture.training = true;
	const fetch = vi.fn();
	vi.stubGlobal('fetch', fetch);
	const screen = render(ImageTrainingComparison, {
		job,
		artifact: '/models/epoch2.gguf',
		prompt: 'subject character',
		seed: 42,
		strength: 0.6
	});
	await page.getByRole('button', { name: 'Compare base and checkpoint', exact: true }).click();
	await expect.element(page.getByRole('alert')).toHaveTextContent('Training is running');
	expect(fetch).not.toHaveBeenCalled();
	expect(fixture.calls).toEqual(['jobs']);
	screen.unmount();
});

for (const stage of ['jobs', 'status', 'registry']) {
	for (const action of ['stop', 'unmount']) {
		it(`releases comparison ownership after ${action} during deferred ${stage}`, async () => {
			let settle!: () => void;
			fixture.waitAt = stage;
			fixture.gate = new Promise<void>((resolve) => {
				settle = resolve;
			});
			const fetch = vi.fn();
			vi.stubGlobal('fetch', fetch);
			const props = { job, artifact: '/models/epoch2.gguf', prompt: 'dog', seed: 42, strength: 1 };
			let screen = render(ImageTrainingComparison, props);
			await page.getByRole('button', { name: 'Compare base and checkpoint', exact: true }).click();
			await expect.poll(() => fixture.calls.includes(stage)).toBe(true);
			if (action === 'stop') {
				await page.getByRole('button', { name: 'Stop comparison' }).click();
				await expect.element(page.getByRole('alert')).toHaveTextContent('Comparison stopped');
				await expect
					.element(page.getByRole('button', { name: 'Compare base and checkpoint', exact: true }))
					.toBeEnabled();
			}
			screen.unmount();
			fixture.waitAt = '';
			fixture.training = true;
			fixture.calls = [];
			screen = render(ImageTrainingComparison, props);
			await page.getByRole('button', { name: 'Compare base and checkpoint', exact: true }).click();
			await expect.element(page.getByRole('alert')).toHaveTextContent('Training is running');
			expect(fixture.calls).toEqual(['jobs']);
			expect(fetch).not.toHaveBeenCalled();
			settle();
			await new Promise((resolve) => setTimeout(resolve, 0));
			expect(fetch).not.toHaveBeenCalled();
			screen.unmount();
		});
	}
}

it('a delayed initial database read cannot replace newly completed visible results', async () => {
	let release!: () => void;
	fixture.listGate = new Promise<void>((resolve) => {
		release = resolve;
	});
	vi.stubGlobal(
		'fetch',
		vi.fn(
			async () =>
				new Response(JSON.stringify({ created: 42, data: [{ b64_json: png }] }), {
					headers: { 'content-type': 'application/json' }
				})
		)
	);
	const screen = render(ImageTrainingComparison, {
		job,
		artifact: '/models/epoch2.gguf',
		prompt: 'dog',
		seed: 42,
		strength: 0.6
	});
	await page.getByRole('button', { name: 'Compare base and checkpoint', exact: true }).click();
	await expect.element(page.getByText(/Status: completed/)).toBeVisible();
	release();
	await new Promise((resolve) => setTimeout(resolve, 0));
	await expect
		.element(page.getByRole('img', { name: 'Selected checkpoint comparison result 1' }))
		.toBeVisible();
	await expect.element(page.getByText(/Status: completed/)).toBeVisible();
	screen.unmount();
});

it('persists friendly Stop wording and restores it without changing saved errors', async () => {
	const fetch = vi.fn(
		(_url, init) =>
			new Promise<Response>((_resolve, reject) => {
				init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true });
			})
	);
	vi.stubGlobal('fetch', fetch);
	const props = { job, artifact: '/models/epoch2.gguf', prompt: 'dog', seed: 42, strength: 0.6 };
	let screen = render(ImageTrainingComparison, props);
	await page.getByRole('button', { name: 'Compare base and checkpoint', exact: true }).click();
	await expect.poll(() => fetch.mock.calls.length).toBe(1);
	await page.getByRole('button', { name: 'Stop comparison' }).click();
	await expect.element(page.getByText(/Status: interrupted/)).toBeVisible();
	await expect.element(page.getByRole('alert')).toHaveTextContent('Comparison stopped');
	await expect.poll(() => fixture.rows[0]?.error).toBe('Comparison stopped');
	expect(fixture.rows[0].base.error).toBe('Comparison stopped');
	screen.unmount();
	screen = render(ImageTrainingComparison, props);
	await expect.element(page.getByRole('alert')).toHaveTextContent('Comparison stopped');
	expect(fetch).toHaveBeenCalledTimes(1);
	screen.unmount();
});
