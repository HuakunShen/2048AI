/**
 * Packed model loader (`2048NTP1` format) for {@link UniversalValue}.
 *
 * Each table is stored as delta-varint indices followed by signed int16 values;
 * multiplying by the table scale recovers the float32 lookup table.
 */
import type { Pattern } from './patterns';
import { UniversalValue } from './universal';

export interface PackedTableMeta {
	size: number;
	nnz: number;
	scale: number;
	idxBytes: number;
}

export interface PackedManifest {
	alphabet: number;
	patterns: { id: string; cells: [number, number][] }[];
	tables: PackedTableMeta[];
}

const PACK_MAGIC = '2048NTP1';
const textDecoder = new TextDecoder();

export function readPackedManifest(bytes: Uint8Array): {
	manifest: PackedManifest;
	dataOffset: number;
} {
	if (bytes.byteLength < 12) throw new Error('packed model is truncated');
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const magic = textDecoder.decode(bytes.subarray(0, 8));
	if (magic !== PACK_MAGIC) throw new Error(`unsupported packed model magic: ${magic}`);
	const jsonLength = view.getUint32(8, true);
	const jsonStart = 12;
	const jsonEnd = jsonStart + jsonLength;
	if (jsonEnd > bytes.byteLength) throw new Error('packed model manifest is truncated');
	const manifest = JSON.parse(
		textDecoder.decode(bytes.subarray(jsonStart, jsonEnd))
	) as PackedManifest;
	if (!Array.isArray(manifest.patterns) || !Array.isArray(manifest.tables)) {
		throw new Error('packed model manifest is invalid');
	}
	if (manifest.patterns.length !== manifest.tables.length) {
		throw new Error('packed model pattern/table count mismatch');
	}
	return { manifest, dataOffset: jsonEnd };
}

/**
 * Decode the compact `2048NTP1` packed model format into a {@link UniversalValue}.
 */
export function buildValueFromPacked(bytes: Uint8Array): UniversalValue {
	const { manifest, dataOffset } = readPackedManifest(bytes);
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const luts: Float32Array[] = [];
	let offset = dataOffset;

	for (const table of manifest.tables) {
		if (
			!Number.isSafeInteger(table.size) ||
			table.size <= 0 ||
			!Number.isSafeInteger(table.nnz) ||
			table.nnz < 0 ||
			!Number.isSafeInteger(table.idxBytes) ||
			table.idxBytes < 0 ||
			!Number.isFinite(table.scale)
		) {
			throw new Error('packed model table metadata is invalid');
		}
		const indexEnd = offset + table.idxBytes;
		const valueEnd = indexEnd + table.nnz * 2;
		if (valueEnd > bytes.byteLength) throw new Error('packed model table is truncated');

		const lut = new Float32Array(table.size);
		let indexOffset = offset;
		let index = 0;
		for (let i = 0; i < table.nnz; i += 1) {
			let delta = 0;
			let shift = 0;
			for (;;) {
				if (indexOffset >= indexEnd || shift > 28) {
					throw new Error('packed model index stream is invalid');
				}
				const byte = bytes[indexOffset++]!;
				delta += (byte & 0x7f) * 2 ** shift;
				if ((byte & 0x80) === 0) break;
				shift += 7;
			}
			index += delta;
			if (index < 0 || index >= table.size) throw new Error('packed model index is out of range');
			lut[index] = view.getInt16(indexEnd + i * 2, true) * table.scale;
		}
		if (indexOffset !== indexEnd) throw new Error('packed model index stream has trailing bytes');
		luts.push(lut);
		offset = valueEnd;
	}

	if (offset !== bytes.byteLength) throw new Error('packed model has trailing bytes');
	const patterns: Pattern[] = manifest.patterns.map((p) => ({
		id: p.id,
		cells: p.cells,
		alphabet: manifest.alphabet
	}));
	return new UniversalValue(patterns, luts);
}
