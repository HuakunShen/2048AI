/**
 * Stable-id sprite model for two-phase tile animations (slide then merge/spawn pop).
 */
import type { Board, Slide } from './engine';

export type PopKind = 'spawn' | 'merge' | null;

/** A rendered tile with a stable identity that persists across moves (for animation). */
export interface Sprite {
	id: number;
	exp: number;
	index: number; // board cell (row * W + col)
	pop: number;
	popKind: PopKind;
}

export class SpriteTracker {
	private nextId = 0;
	private popSeq = 0;

	reset(board: Board, nCells: number): Sprite[] {
		const arr: Sprite[] = [];
		for (let i = 0; i < nCells; i++) {
			const exp = board[i] ?? 0;
			if (exp !== 0) {
				arr.push({
					id: this.nextId++,
					exp,
					index: i,
					pop: ++this.popSeq,
					popKind: 'spawn'
				});
			}
		}
		return arr;
	}

	/**
	 * Phase 1: move existing sprites to their destination cells and return the set
	 * of cells that received two tiles (merges).
	 */
	applySlides(sprites: Sprite[], slides: Slide[]): { sprites: Sprite[]; mergedCells: Set<number> } {
		const next = sprites.map((s) => ({ ...s }));
		const byCell = new Map<number, Sprite>();
		for (const s of next) byCell.set(s.index, s);
		const toCount = new Map<number, number>();
		for (const sl of slides) {
			const s = byCell.get(sl.from);
			if (s) s.index = sl.to;
			toCount.set(sl.to, (toCount.get(sl.to) ?? 0) + 1);
		}
		const mergedCells = new Set<number>();
		for (const [cell, n] of toCount) {
			if (n >= 2) mergedCells.add(cell);
		}
		return { sprites: next, mergedCells };
	}

	/**
	 * Phase 2: collapse merged pairs, update exponents from the board, and add
	 * the newly spawned tile.
	 */
	finalizeStep(
		sprites: Sprite[],
		board: Board,
		mergedCells: Set<number>,
		spawned: number
	): Sprite[] {
		const seen = new Set<number>();
		const kept: Sprite[] = [];
		for (const s of sprites) {
			if (seen.has(s.index)) continue;
			seen.add(s.index);
			const copy = { ...s };
			copy.exp = board[copy.index] ?? copy.exp;
			if (mergedCells.has(copy.index)) {
				copy.popKind = 'merge';
				copy.pop = ++this.popSeq;
			}
			kept.push(copy);
		}
		if (spawned >= 0) {
			kept.push({
				id: this.nextId++,
				exp: board[spawned] ?? 1,
				index: spawned,
				pop: ++this.popSeq,
				popKind: 'spawn'
			});
		}
		return kept;
	}
}
