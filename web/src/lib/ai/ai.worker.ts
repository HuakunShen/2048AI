/// <reference lib="webworker" />
import { startAiWorker } from '@2048/core/worker';

interface SplitManifest {
	totalBytes: number;
	parts: string[];
}

async function fetchSplitModel(
	manifestUrl: string,
	onProgress?: (fraction: number) => void
): Promise<Uint8Array> {
	const res = await fetch(manifestUrl);
	if (!res.ok) throw new Error(`failed to fetch model manifest (${res.status})`);
	const manifest = (await res.json()) as SplitManifest;
	const out = new Uint8Array(manifest.totalBytes);
	let offset = 0;
	for (let i = 0; i < manifest.parts.length; i++) {
		const partUrl = new URL(manifest.parts[i]!, manifestUrl).href;
		const partRes = await fetch(partUrl);
		if (!partRes.ok) throw new Error(`failed to fetch ${manifest.parts[i]} (${partRes.status})`);
		const buf = new Uint8Array(await partRes.arrayBuffer());
		out.set(buf, offset);
		offset += buf.byteLength;
		onProgress?.((i + 1) / manifest.parts.length);
	}
	return out;
}

startAiWorker(fetchSplitModel);
