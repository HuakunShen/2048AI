import { createBrowserStorage, registerGame2048 } from '@2048/ui';
import type { AiAPI, Dir, GameStorage } from '@2048/core';
import { wrap } from 'kkrpc';
import { workerTransport } from 'kkrpc/worker';
import AiWorker from './ai.worker?worker';

registerGame2048();

interface Game2048Element extends HTMLElement {
	showScores: boolean;
	constrainHeight: boolean;
	storage: GameStorage;
	depth: number;
	speed: number;
	autoplay: boolean;
	newGame(): void;
	move(dir: Dir): boolean;
	hint(): Promise<Dir | null>;
	setShape(H: number, W: number): void;
	setAi(ai: AiAPI, modelUrl: string): Promise<void>;
}

declare global {
	interface Window {
		__game2048?: Game2048Element;
	}
}

async function mount() {
	await customElements.whenDefined('game-2048');
	const root = document.getElementById('app');
	if (!root) return;

	const el = document.createElement('game-2048') as Game2048Element;
	el.showScores = true;
	el.constrainHeight = true;
	el.storage = createBrowserStorage('2048ai:plugin:');
	root.appendChild(el);

	window.__game2048 = el;

	const worker = new AiWorker();
	const ai = wrap<AiAPI>(workerTransport(worker));
	const modelUrl = new URL('./model.pack', window.location.href).href;
	void el.setAi(ai, modelUrl);
}

void mount();
