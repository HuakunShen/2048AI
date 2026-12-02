import { wrap } from 'kkrpc';
import { workerTransport } from 'kkrpc/worker';
import type { AiAPI, DepthCfg } from '@2048/core';
import AiWorker from './ai.worker?worker';

export type { AiAPI, DepthCfg };

export function createAi(): AiAPI {
	const worker = new AiWorker();
	return wrap<AiAPI>(workerTransport(worker));
}
