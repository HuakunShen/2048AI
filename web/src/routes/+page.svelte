<script lang="ts">
	import { onMount } from 'svelte';
	import { toast } from 'svelte-sonner';
	import { Button } from '@kksh/svelte5';
	import { Moon, Sun } from 'lucide-svelte';
	import { toggleMode } from 'mode-watcher';
	import { createBrowserStorage, registerGame2048 } from '@2048/ui';
	import type { AiAPI, GameStorage } from '@2048/core';
	import { createAi } from '$lib/ai/client';

	registerGame2048();

	interface Game2048Element extends HTMLElement {
		storage: GameStorage;
		ai: AiAPI;
		modelUrl: string;
		setAi(ai: AiAPI, modelUrl: string): Promise<void>;
		setOnWin(fn: (() => void) | null): void;
	}

	let gameEl: Game2048Element | undefined = $state();
	let score = $state(0);
	let best = $state(0);

	onMount(async () => {
		await customElements.whenDefined('game-2048');
		if (!gameEl) return;
		gameEl.storage = createBrowserStorage('2048ai:web:');
		const ai = createAi();
		const modelUrl = new URL('model/parts.json', document.baseURI).href;
		gameEl.ai = ai;
		gameEl.modelUrl = modelUrl;
		for (let i = 0; i < 10 && typeof gameEl.setOnWin !== 'function'; i++) {
			await Promise.resolve();
		}
		if (typeof gameEl.setOnWin === 'function') {
			gameEl.setOnWin(() =>
				toast.success('Reached 2048! 🎉', { description: 'Keep going — the AI can hit 4096+.' })
			);
		}
		if (typeof gameEl.setAi === 'function') {
			void gameEl.setAi(ai, modelUrl);
		}
	});

	function onScore(e: Event) {
		const detail = (e as CustomEvent<{ score: number; best: number }>).detail;
		if (!detail) return;
		score = detail.score;
		best = detail.best;
	}
</script>

<svelte:head>
	<title>2048 AI — n-tuple + expectimax in your browser</title>
	<meta
		name="description"
		content="Play 2048 or watch a strong n-tuple + expectimax AI solve it — running entirely client-side, no server."
	/>
</svelte:head>

<main class="mx-auto flex min-h-svh max-w-md flex-col gap-5 px-4 py-6">
	<header class="flex items-center justify-between">
		<div>
			<h1 class="text-2xl font-bold tracking-tight">2048 <span class="text-primary">AI</span></h1>
			<p class="text-xs text-muted-foreground">n-tuple + expectimax, 100% in your browser</p>
		</div>
		<Button variant="ghost" size="icon" onclick={toggleMode} aria-label="Toggle theme">
			<Sun class="h-5 w-5 dark:hidden" />
			<Moon class="hidden h-5 w-5 dark:block" />
		</Button>
	</header>

	<div class="grid grid-cols-2 gap-2">
		<div class="rounded-md bg-muted px-3 py-2">
			<div class="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">Score</div>
			<div class="text-xl font-bold tabular-nums">{score}</div>
		</div>
		<div class="rounded-md bg-muted px-3 py-2">
			<div class="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">Best</div>
			<div class="text-xl font-bold tabular-nums">{best}</div>
		</div>
	</div>

	<game-2048 bind:this={gameEl} onscore={onScore}></game-2048>

	<footer class="mt-auto pt-2 text-center text-[11px] text-muted-foreground">
		Arrow keys or swipe to play · press <kbd class="rounded border px-1">r</kbd> to restart
	</footer>
</main>
