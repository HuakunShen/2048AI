import { describe, expect, it } from 'vitest';
import { tileBg, tileFg, tileFontSize } from '../src/palette';

describe('tile palette', () => {
	it('returns distinct colours for standard powers and fallback for high tiles', () => {
		expect(tileBg(2)).toBe('#eee4da');
		expect(tileBg(2048)).toBe('#edc22e');
		expect(tileBg(65536)).toBe('#0f4c81');
	});

	it('switches foreground contrast above tile 4', () => {
		expect(tileFg(2)).toBe('#776e65');
		expect(tileFg(4)).toBe('#776e65');
		expect(tileFg(8)).toBe('#f9f6f2');
	});

	it('shrinks font size as digit count grows', () => {
		expect(tileFontSize(16)).not.toBe(tileFontSize(1024));
		expect(tileFontSize(1024)).not.toBe(tileFontSize(16384));
	});
});
