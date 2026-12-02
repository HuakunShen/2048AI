import { describe, expect, it, vi } from 'vitest';
import { GameController, type AiAPI } from '@2048/core';
import { createAutoplaySync } from '../src/autoplay';

describe('autoplay prop sync', () => {
	it('does not abort internal toggleAuto when autoplay prop remains false', async () => {
		const ctrl = new GameController({ slideMs: 0 });
		const mockAi: AiAPI = {
			init: vi.fn(async () => {}),
			bestMove: vi.fn(async () => ({ dir: null, value: 0 }))
		};
		await ctrl.initAi(mockAi, 'https://example.test/model.pack');

		const sync = createAutoplaySync();
		// Initial sync with default autoplay=false
		sync(ctrl, false);

		// Simulate clicking the Auto-play button directly inside Controls
		ctrl.toggleAuto();
		expect(ctrl.getSnapshot().auto).toBe(true);

		// Re-running sync with unchanged autoplay=false must NOT call stopAuto()
		sync(ctrl, false);
		expect(ctrl.getSnapshot().auto).toBe(true);

		// Explicit prop transition true -> false does stop auto-play
		sync(ctrl, true);
		sync(ctrl, false);
		expect(ctrl.getSnapshot().auto).toBe(false);

		ctrl.destroy();
	});
});
