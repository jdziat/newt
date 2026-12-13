export class GenerationCancelService {
	static async cancelImage(): Promise<void> {
		const response = await fetch(
			new URL('./v1/images/cancel', window.location.href).toString(),
			{ method: 'POST', headers: { 'Content-Type': 'application/json' } }
		);
		if (!response.ok) {
			throw new Error(`Cancel failed: ${response.status}`);
		}
	}

	static async cancelVideo(): Promise<void> {
		const response = await fetch(
			new URL('./v1/videos/cancel', window.location.href).toString(),
			{ method: 'POST', headers: { 'Content-Type': 'application/json' } }
		);
		if (!response.ok) {
			throw new Error(`Cancel failed: ${response.status}`);
		}
	}
}
