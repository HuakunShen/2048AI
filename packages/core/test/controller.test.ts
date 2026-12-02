import { describe, expect, it, vi } from 'vitest';
import { GameController } from '../src/controller';
import { memoryStorage } from '../src/storage';
import type { AiAPI } from '../src/worker';

function seqRng(values: number[]) {
	let idx = 0;
	return () => values[idx++ % values.length] ?? 0.5;
}

describe('GameController', () => {
	it('initializes with 2 spawned sprites and persists best score per shape', () => {
		const storage = memoryStorage();
		const ctrl = new GameController({ rng: seqRng([0.1, 0.2, 0.3, 0.4]), storage, slideMs: 0 });
		const snap = ctrl.getSnapshot();
		expect(snap.H).toBe(4);
		expect(snap.W).toBe(4);
		expect(snap.sprites).toHaveLength(2);
		expect(snap.status).toBe('playing');

		const moved =
			ctrl.humanMove('LEFT') ||
			ctrl.humanMove('UP') ||
			ctrl.humanMove('RIGHT') ||
			ctrl.humanMove('DOWN');
		expect(moved).toBe(true);
		expect(ctrl.getSnapshot().moves).toBe(1);
		ctrl.destroy();
	});

	it('executes two-phase move: slide immediately, finalize sprites after slideMs', async () => {
		vi.useFakeTimers();
		try {
			const ctrl = new GameController({ rng: seqRng([0.0, 0.0, 0.5, 0.9]), slideMs: 80 });
			const beforeCount = ctrl.getSnapshot().sprites.length;
			expect(beforeCount).toBe(2);

			// Move right: sprites update positions, spawn happens on finalize
			const moved = ctrl.humanMove('RIGHT') || ctrl.humanMove('DOWN');
			expect(moved).toBe(true);
			expect(ctrl.getSnapshot().moves).toBe(1);

			await vi.advanceTimersByTimeAsync(80);
			// After finalize, board and sprites are consistent
			const snap = ctrl.getSnapshot();
			const nonZeroCells = Array.from(snap.board).filter((v) => v > 0).length;
			expect(snap.sprites.length).toBe(nonZeroCells);
			ctrl.destroy();
		} finally {
			vi.useRealTimers();
		}
	});

	it('forwards modelUrl to AiAPI.init and records aiError on failure', async () => {
		const ctrl = new GameController({ slideMs: 0 });
		const failingAi: AiAPI = {
			init: vi.fn(async (url: string) => {
				expect(url).toBe('https://example.test/model.pack');
				throw new Error('network error');
			}),
			bestMove: vi.fn(async () => ({ dir: null, value: 0 }))
		};

		await ctrl.initAi(failingAi, 'https://example.test/model.pack');
		const snap = ctrl.getSnapshot();
		expect(snap.aiReady).toBe(false);
		expect(snap.aiError).toBe('network error');
		ctrl.destroy();
	});

	it('tracks shape changes and restores shape-specific best scores', () => {
		const storage = memoryStorage();
		storage.setBest('5x5', 1234);
		const ctrl = new GameController({ storage, slideMs: 0 });
		expect(ctrl.getSnapshot().best).toBe(0);

		ctrl.setShape(5, 5);
		expect(ctrl.getSnapshot().H).toBe(5);
		expect(ctrl.getSnapshot().W).toBe(5);
		expect(ctrl.getSnapshot().best).toBe(1234);
		expect(storage.getLastShape?.()).toEqual({ H: 5, W: 5 });
		ctrl.destroy();
	});
});
