import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import ModelBrowserLocal from '$lib/components/app/models/ModelBrowser/ModelBrowserLocal.svelte';
import { ModelsService } from '$lib/services/models';
import { PropsService } from '$lib/services/props';
import { modelsStore } from '$lib/stores/models.svelte';
import { serverStore } from '$lib/stores/server.svelte';
import { ServerRole, ServerModelStatus } from '$lib/enums';
import type { ApiLlamaCppServerProps, ApiModelDataEntry } from '$lib/types';

const resident: ApiModelDataEntry = {
	id: 'resident.gguf',
	object: 'model',
	owned_by: 'llama',
	created: 0,
	in_cache: true,
	path: '/models/resident.gguf',
	status: { value: ServerModelStatus.LOADED }
};
const list = vi.spyOn(ModelsService, 'list');
const listRouter = vi.spyOn(ModelsService, 'listRouter');
const props = {
	role: 'model',
	modalities: { vision: false, audio: false }
} as ApiLlamaCppServerProps;
vi.spyOn(PropsService, 'fetchForModel').mockResolvedValue(props);

beforeEach(() => {
	list.mockReset().mockResolvedValue({ object: 'list', data: [resident] });
	listRouter.mockReset().mockResolvedValue({ object: 'list', data: [resident] });
	serverStore.props = props;
	serverStore.role = ServerRole.MODEL;
	modelsStore.models = [];
	modelsStore.routerModels = [];
	modelsStore.loading = false;
	modelsStore.error = null;
});

describe('local model inventory', () => {
	it('shows the resident single model without refetching on loading/inventory changes', async () => {
		render(ModelBrowserLocal);
		await expect.element(page.getByText('resident.gguf', { exact: true })).toBeVisible();
		await expect.element(page.getByText('Loaded', { exact: true })).toBeVisible();
		await expect.element(page.getByRole('button', { name: 'Refresh' })).toBeEnabled();
		await new Promise((resolve) => setTimeout(resolve, 150));
		expect(list).toHaveBeenCalledTimes(1);
		expect(listRouter).not.toHaveBeenCalled();
		await expect
			.element(page.getByRole('button', { name: 'Unload', exact: true }))
			.not.toBeInTheDocument();
	});

	it('preserves router status and controls with one inventory request', async () => {
		serverStore.role = ServerRole.ROUTER;
		render(ModelBrowserLocal);
		await expect.element(page.getByText('resident.gguf', { exact: true })).toBeVisible();
		await expect.element(page.getByRole('button', { name: 'Unload', exact: true })).toBeEnabled();
		await new Promise((resolve) => setTimeout(resolve, 150));
		expect(listRouter).toHaveBeenCalledTimes(1);
		expect(list).not.toHaveBeenCalled();
	});

	it.each([ServerRole.MODEL, ServerRole.ROUTER])(
		'shows an error and successful explicit retry in %s mode',
		async (role) => {
			serverStore.role = role;
			const request = role === ServerRole.MODEL ? list : listRouter;
			request.mockRejectedValueOnce(new Error('Inventory service unavailable'));
			render(ModelBrowserLocal);
			await expect
				.element(page.getByRole('alert'))
				.toHaveTextContent('Inventory service unavailable');
			await expect
				.element(page.getByText('No local models found', { exact: true }))
				.not.toBeInTheDocument();
			await new Promise((resolve) => setTimeout(resolve, 150));
			expect(request).toHaveBeenCalledTimes(1);
			await page.getByRole('button', { name: 'Retry', exact: true }).click();
			await expect.element(page.getByText('resident.gguf', { exact: true })).toBeVisible();
			await expect.element(page.getByRole('alert')).not.toBeInTheDocument();
			expect(request).toHaveBeenCalledTimes(2);
		}
	);

	it('renders load-operation failures instead of dropping rejected promises', async () => {
		serverStore.role = ServerRole.ROUTER;
		listRouter.mockResolvedValue({
			object: 'list',
			data: [{ ...resident, status: { value: ServerModelStatus.UNLOADED } }]
		});
		const load = vi
			.spyOn(ModelsService, 'load')
			.mockRejectedValue(new Error('Model cannot be loaded'));
		try {
			render(ModelBrowserLocal);
			await page.getByRole('button', { name: 'Load', exact: true }).click();
			await expect.element(page.getByRole('alert')).toHaveTextContent('Model cannot be loaded');
			await expect.element(page.getByRole('button', { name: 'Load', exact: true })).toBeEnabled();
		} finally {
			load.mockRestore();
		}
	});
});
