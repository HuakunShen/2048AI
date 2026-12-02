/**
 * Shared AI Web Worker protocol and runner over kkrpc.
 * Hosts call `startAiWorker()` (or pass a custom `fetchModel` for chunked assets).
 */
import { expose } from 'kkrpc';
import { workerSelfTransport } from 'kkrpc/worker';
import { Engine, type Board, type Dir } from './engine';
import { Expectimax, type DepthCfg } from './expectimax';
import { buildValueFromPacked } from './model';
import type { UniversalValue } from './universal';

export type FetchModelFn = (
	modelUrl: string,
	onProgress?: (fraction: number) => void
) => Promise<Uint8Array>;

export interface AiAPI {
	init(modelUrl: string, onProgress?: (fraction: number) => void): Promise<void>;
	bestMove(
		board: number[],
		H: number,
		W: number,
		cfg: DepthCfg
	): Promise<{ dir: Dir | null; value: number }>;
}

async function defaultFetchModel(
	modelUrl: string,
	onProgress?: (fraction: number) => void
): Promise<Uint8Array> {
	const res = await fetch(modelUrl);
	if (!res.ok) throw new Error(`failed to fetch model (${res.status})`);
	const contentLength = Number(res.headers.get('content-length') ?? 0);
	if (!res.body || contentLength <= 0) {
		const buf = await res.arrayBuffer();
		onProgress?.(1);
		return new Uint8Array(buf);
	}
	const reader = res.body.getReader();
	const out = new Uint8Array(contentLength);
	let received = 0;
	for (;;) {
		const { done, value } = await reader.read();
		if (done) break;
		if (value) {
			if (received + value.byteLength <= out.byteLength) {
				out.set(value, received);
			}
			received += value.byteLength;
			onProgress?.(Math.min(1, received / contentLength));
		}
	}
	return received === out.byteLength ? out : out.subarray(0, received);
}

export function startAiWorker(fetchModel: FetchModelFn = defaultFetchModel): AiAPI {
	let value: UniversalValue | null = null;
	const searchers = new Map<string, Expectimax>();

	function searcherFor(H: number, W: number): Expectimax {
		const key = `${H}x${W}`;
		let s = searchers.get(key);
		if (!s) {
			const eng = new Engine(H, W);
			s = new Expectimax(eng, (b: Board) => value!.value(b, H, W));
			searchers.set(key, s);
		}
		return s;
	}

	const aiApi: AiAPI = {
		async init(modelUrl: string, onProgress?: (fraction: number) => void): Promise<void> {
			if (value) {
				onProgress?.(1);
				return;
			}
			const bytes = await fetchModel(modelUrl, onProgress);
			value = buildValueFromPacked(bytes);
			onProgress?.(1);
		},

		async bestMove(
			board: number[],
			H: number,
			W: number,
			cfg: DepthCfg
		): Promise<{ dir: Dir | null; value: number }> {
			if (!value) throw new Error('AI not initialized — call init() first');
			return searcherFor(H, W).getMove(Uint8Array.from(board) as Board, cfg);
		}
	};

	expose(aiApi, workerSelfTransport());
	return aiApi;
}
