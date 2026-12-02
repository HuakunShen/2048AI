/**
 * Host-injectable storage interface for best scores and last board shape.
 * Core never reaches for `localStorage` or `window` directly.
 */

export interface GameStorage {
	getBest(shapeKey: string): number;
	setBest(shapeKey: string, score: number): void;
	getLastShape?(): { H: number; W: number } | null;
	setLastShape?(H: number, W: number): void;
}

/** In-memory storage for tests and headless environments. */
export function memoryStorage(): GameStorage {
	const bests = new Map<string, number>();
	let lastShape: { H: number; W: number } | null = null;
	return {
		getBest(shapeKey) {
			return bests.get(shapeKey) ?? 0;
		},
		setBest(shapeKey, score) {
			bests.set(shapeKey, score);
		},
		getLastShape() {
			return lastShape;
		},
		setLastShape(H, W) {
			lastShape = { H, W };
		}
	};
}
