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
	ai: AiAPI;
	modelUrl: string;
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

async function attachAi(el: Game2048Element, ai: AiAPI, modelUrl: string): Promise<void> {
	// Svelte 5 custom elements mount asynchronously on connectedCallback (await Promise.resolve()).
	// Set reactive props immediately and also wait for exported methods if needed.
	el.ai = ai;
	el.modelUrl = modelUrl;
	for (let i = 0; i < 10 && typeof el.setAi !== 'function'; i++) {
		await Promise.resolve();
	}
	if (typeof el.setAi === 'function') {
		await el.setAi(ai, modelUrl);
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
	void attachAi(el, ai, modelUrl);
}

void mount();
