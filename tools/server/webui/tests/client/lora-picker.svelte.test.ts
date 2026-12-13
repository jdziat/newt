import { describe, expect, it } from 'vitest';
import { render } from 'vitest-browser-svelte';
import LoraPicker from '../../src/lib/components/app/chat/ChatConfigSidebar/LoraPicker.svelte';

const many = Array.from({ length: 14 }, (_, i) => ({
	id: `/opt/models/lora/adapter-${String(i).padStart(2, '0')}.gguf`
}));

describe('LoraPicker', () => {
	it('shows the whole list and scrolls it', async () => {
		const screen = render(LoraPicker, { options: many, value: '' });
		await screen.getByTestId('lora-browse').click();
		await expect.element(screen.getByTestId('lora-options')).toBeInTheDocument();
		// Every adapter is reachable: no pager to click through.
		expect(document.querySelectorAll('[data-testid="lora-options"] li')).toHaveLength(14);
		const list = document.querySelector('[data-testid="lora-options"]');
		expect(list?.className).toContain('overflow-y-auto');
		const count = document.querySelector('[data-testid="lora-count"]')?.textContent ?? '';
		expect(count.replace(/\s+/g, ' ')).toContain('14 on this host');
	});

	it('filters on the field you type the path into, not a second one', async () => {
		const screen = render(LoraPicker, { options: many, value: 'adapter-1' });
		await screen.getByTestId('lora-browse').click();
		// adapter-10 through adapter-13.
		expect(document.querySelectorAll('[data-testid="lora-options"] li')).toHaveLength(4);
		const count = document.querySelector('[data-testid="lora-count"]')?.textContent ?? '';
		expect(count.replace(/\s+/g, ' ')).toContain('4 of 14');
	});

	it('says so when nothing matches', async () => {
		const screen = render(LoraPicker, { options: many, value: 'nonesuch' });
		await screen.getByTestId('lora-browse').click();
		expect(document.body.textContent).toContain('Nothing matches');
	});

	it('says so when the host has none', async () => {
		const screen = render(LoraPicker, { options: [], value: '' });
		await screen.getByTestId('lora-browse').click();
		expect(document.body.textContent).toContain('No adapters on this host');
	});
});
