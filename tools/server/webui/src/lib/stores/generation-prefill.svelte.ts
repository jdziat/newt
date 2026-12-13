import type { GenerationPrefill } from '$lib/utils/gallery';

/**
 * The hand-off between "a past generation" and "the form that will make the
 * next one".
 *
 * P2-11 / the additive half of result-as-stage. Before this, no store anywhere
 * set a form parameter: both generation forms hold their own `$state` and
 * accept no props, so there was no seam at all through which a past render's
 * settings could reach them. This is that seam.
 *
 * IT IS BACKED BY sessionStorage, AND THAT IS NOT BELT-AND-BRACES. Measured, in
 * a real browser against the built bundle: navigating from `#/gallery` to
 * `#/images` by setting `window.location.hash` LOADS A NEW DOCUMENT. A
 * `window.__flag` set before the navigation is gone afterwards, and so is every
 * module singleton with it. An in-memory hand-off is therefore destroyed by the
 * exact navigation the feature performs -- the same shape of defect as P0-5,
 * where a finished render was lost to a refresh. sessionStorage survives it,
 * survives a manual F5, and is scoped to this tab, so a prefill queued in one
 * tab does not ambush a form in another.
 *
 * CONSUMED ONCE, ON PURPOSE. `take()` clears as it reads. A prefill that stayed
 * pending would re-apply every time the form remounted, so a user who reused a
 * seed, typed a different prompt, and navigated away and back would silently
 * lose their edit. One shot, then the form owns its state again -- which is
 * what "pre-fills the form ready to modify" actually describes.
 */

const KEY = { image: 'llama:prefill:image', video: 'llama:prefill:video' } as const;

/** sessionStorage is absent in SSR and can throw in a locked-down browser. */
function storage(): Storage | null {
	try {
		return typeof sessionStorage === 'undefined' ? null : sessionStorage;
	} catch {
		return null;
	}
}

class GenerationPrefillStore {
	// A mirror, not the truth: it keeps `has()` reactive for anything that wants
	// to render off it inside one document. The truth is sessionStorage, because
	// only that survives the navigation.
	private pendingImage = $state<GenerationPrefill | null>(null);
	private pendingVideo = $state<GenerationPrefill | null>(null);

	private read(type: 'image' | 'video'): GenerationPrefill | null {
		const store = storage();
		if (!store) {
			return type === 'video' ? this.pendingVideo : this.pendingImage;
		}
		const raw = store.getItem(KEY[type]);
		if (!raw) return null;
		try {
			return JSON.parse(raw) as GenerationPrefill;
		} catch {
			// A corrupt entry is dropped rather than thrown: a broken prefill must
			// not make the generation form fail to mount.
			store.removeItem(KEY[type]);
			return null;
		}
	}

	private write(type: 'image' | 'video', value: GenerationPrefill | null): void {
		if (type === 'video') {
			this.pendingVideo = value;
		} else {
			this.pendingImage = value;
		}
		const store = storage();
		if (!store) return;
		try {
			if (value) {
				store.setItem(KEY[type], JSON.stringify(value));
			} else {
				store.removeItem(KEY[type]);
			}
		} catch {
			// Quota or a private-mode refusal. The in-memory mirror still works
			// within one document; the feature degrades rather than breaking.
		}
	}

	/** Queue a prefill for whichever form matches its type. */
	set(prefill: GenerationPrefill): void {
		this.write(prefill.type === 'video' ? 'video' : 'image', prefill);
	}

	/** True when a form of this type has something waiting. Does not consume. */
	has(type: 'image' | 'video'): boolean {
		return this.read(type) !== null;
	}

	/** Read and clear. Returns null when there is nothing pending. */
	take(type: 'image' | 'video'): GenerationPrefill | null {
		const pending = this.read(type);
		this.write(type, null);
		return pending;
	}

	/** Drop anything pending, for a test or a cancelled navigation. */
	clear(): void {
		this.write('image', null);
		this.write('video', null);
	}
}

export const generationPrefill = new GenerationPrefillStore();
