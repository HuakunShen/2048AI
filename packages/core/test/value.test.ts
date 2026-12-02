import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { buildValueFromPacked, readPackedManifest } from '../src/model';
import { compilePattern, coreLibrary } from '../src/patterns';
import { tilesToBoard } from '../src/engine';

const packPath = fileURLToPath(new URL('../../../assets/model.pack', import.meta.url));
const goldenPath = fileURLToPath(new URL('./fixtures/golden.json', import.meta.url));
const placementsPath = fileURLToPath(new URL('./fixtures/placements.json', import.meta.url));

interface Golden {
	shape: [number, number];
	tiles: number[];
	value: number;
}

describe('universal value() parity vs Python (packed model)', () => {
	it('reproduces base V(board) within int16 quantisation bound for every golden board', () => {
		const bytes = readFileSync(packPath);
		const { manifest } = readPackedManifest(bytes);
		const value = buildValueFromPacked(bytes);
		const golden = JSON.parse(readFileSync(goldenPath, 'utf8')) as Golden[];

		// Each pattern table is quantised to int16 with step `scale`, so worst-case
		// rounding error per table is 0.5 * scale.
		const maxQuantErr = manifest.tables.reduce((sum, t) => sum + 0.5 * t.scale, 0);

		let maxDiff = 0;
		for (const rec of golden) {
			const [H, W] = rec.shape;
			const v = value.value(tilesToBoard(rec.tiles), H, W);
			maxDiff = Math.max(maxDiff, Math.abs(v - rec.value));
		}
		expect(maxDiff).toBeLessThanOrEqual(maxQuantErr);
	});
});

describe('pattern compiler matches Python placements', () => {
	it('produces the identical instance set per shape/pattern', () => {
		const placements = JSON.parse(readFileSync(placementsPath, 'utf8')) as Record<
			string,
			Record<string, number[][]>
		>;
		const core = coreLibrary(16);
		for (const [shape, byPat] of Object.entries(placements)) {
			const [H, W] = shape.split('x').map(Number);
			if (H === undefined || W === undefined) throw new Error(`bad shape: ${shape}`);
			for (const p of core) {
				const cp = compilePattern(p, H, W);
				const got: string[] = [];
				for (let i = 0; i < cp.nInstances; i++) {
					const row: number[] = [];
					for (let j = 0; j < cp.L; j++) row.push(cp.cells[i * cp.L + j]!);
					got.push(row.join(','));
				}
				const want = (byPat[p.id] ?? []).map((r) => r.join(','));
				expect(got.slice().sort(), `${shape} ${p.id}`).toEqual(want.slice().sort());
			}
		}
	});
});
