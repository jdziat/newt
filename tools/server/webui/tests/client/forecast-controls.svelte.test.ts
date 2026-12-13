import { describe, it, expect } from 'vitest';
import { render } from 'vitest-browser-svelte';
import ForecastControls from '$lib/components/app/forecast/ForecastControls.svelte';

describe('ForecastControls', () => {
	it('renders without throwing', () => {
		expect(() => render(ForecastControls)).not.toThrow();
	});

	it('renders the Run forecast button', async () => {
		const screen = render(ForecastControls);
		// The run button should be present (even if disabled)
		const btn = screen.getByText(/Run forecast/i);
		expect(btn).toBeTruthy();
	});

	it('shows no-model status chip when not loaded', async () => {
		const screen = render(ForecastControls);
		// Should show "No model loaded" somewhere
		const statusText = screen.getByText(/No model loaded/i);
		expect(statusText).toBeTruthy();
	});
});
