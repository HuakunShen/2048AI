import './game-2048.css';
import Game2048 from './Game2048.svelte';
import type { GameStorage } from '@2048/core';

export { Game2048 };
export * from './palette';

export function registerGame2048(): void {
	// Importing Game2048 with customElement: true registers <game-2048> automatically.
	void Game2048;
}

export function createBrowserStorage(prefix = '2048ai:'): GameStorage {
	return {
		getBest(shapeKey) {
			try {
				const raw = localStorage.getItem(`${prefix}best:${shapeKey}`);
				return raw ? Math.max(0, Number(raw) || 0) : 0;
			} catch {
				return 0;
			}
		},
		setBest(shapeKey, score) {
			try {
				localStorage.setItem(`${prefix}best:${shapeKey}`, String(score));
			} catch {
				// Ignore storage quota / privacy mode errors
			}
		},
		getLastShape() {
			try {
				const raw = localStorage.getItem(`${prefix}shape`);
				if (!raw) return null;
				const [h, w] = raw.split('x').map(Number);
				return h && w ? { H: h, W: w } : null;
			} catch {
				return null;
			}
		},
		setLastShape(H, W) {
			try {
				localStorage.setItem(`${prefix}shape`, `${H}x${W}`);
			} catch {
				// Ignore
			}
		}
	};
}
