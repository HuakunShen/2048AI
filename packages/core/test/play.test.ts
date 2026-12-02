import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { buildValueFromPacked } from '../src/model';
import { Expectimax, type DepthCfg } from '../src/expectimax';
import { Engine, expToTile, type Board } from '../src/engine';
import type { UniversalValue } from '../src/universal';

const packPath = fileURLToPath(new URL('../../../assets/model.pack', import.meta.url));

function playGame(eng: Engine, value: UniversalValue, cfg: DepthCfg) {
	const ai = new Expectimax(eng, (b: Board) => value.value(b, eng.H, eng.W));
	let board = eng.initBoard();
	let moves = 0;
	for (;;) {
		const { dir } = ai.getMove(board, cfg);
		if (!dir) break;
		const { after, changed } = eng.move(board, dir);
		if (!changed) break;
		eng.spawn(after);
		board = after;
		if (++moves > 20000) break;
	}
	return { maxTile: expToTile(eng.maxExp(board)), moves };
}

describe('variable-grid AI integration — one packed model plays multiple shapes', () => {
	const value = buildValueFromPacked(readFileSync(packPath));
	const cfg: DepthCfg = { depth: 2 };

	it('reaches 2048 on 4x4 (depth-2)', () => {
		const eng = new Engine(4, 4);
		let best = 0;
		const log: string[] = [];
		for (let g = 0; g < 3 && best < 2048; g++) {
			const { maxTile, moves } = playGame(eng, value, cfg);
			log.push(`tile=${maxTile} moves=${moves}`);
			best = Math.max(best, maxTile);
		}
		expect(best, log.join(', ')).toBeGreaterThanOrEqual(2048);
	}, 120_000);

	it('plays a full 5x5 game and reaches 2048', () => {
		const eng = new Engine(5, 5);
		const { maxTile, moves } = playGame(eng, value, cfg);
		expect(moves).toBeGreaterThan(50);
		expect(maxTile).toBeGreaterThanOrEqual(2048);
	}, 120_000);

	it('plays a non-square 3x4 game to completion', () => {
		const eng = new Engine(3, 4);
		const { maxTile, moves } = playGame(eng, value, cfg);
		expect(moves).toBeGreaterThan(10);
		expect(maxTile).toBeGreaterThanOrEqual(256);
	}, 120_000);
});
