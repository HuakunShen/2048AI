import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const packPath = resolve(rootDir, '../assets/model.pack');
const outDir = resolve(rootDir, 'static/model');
const manifestPath = resolve(outDir, 'parts.json');
const CHUNK_SIZE = 20 * 1024 * 1024; // 20 MiB (< Cloudflare 25 MiB limit)

if (!existsSync(packPath)) {
	console.warn(`[sync-model] skipping: ${packPath} not found`);
	process.exit(0);
}

const packStat = statSync(packPath);
if (existsSync(manifestPath)) {
	try {
		const existing = JSON.parse(readFileSync(manifestPath, 'utf8'));
		if (
			existing.totalBytes === packStat.size &&
			Array.isArray(existing.parts) &&
			existing.parts.every((p) => existsSync(resolve(outDir, p)))
		) {
			process.exit(0);
		}
	} catch {
		// Regenerate
	}
}

mkdirSync(outDir, { recursive: true });
const bytes = readFileSync(packPath);
const parts = [];
for (let offset = 0, idx = 0; offset < bytes.byteLength; offset += CHUNK_SIZE, idx += 1) {
	const name = `part-${idx}.bin`;
	writeFileSync(resolve(outDir, name), bytes.subarray(offset, offset + CHUNK_SIZE));
	parts.push(name);
}
writeFileSync(manifestPath, JSON.stringify({ totalBytes: bytes.byteLength, parts }, null, 2));
console.log(`[sync-model] wrote ${parts.length} parts (${bytes.byteLength} bytes) to static/model/`);
