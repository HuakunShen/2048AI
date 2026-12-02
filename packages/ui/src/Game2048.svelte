<svelte:options customElement={{ tag: 'game-2048', shadow: 'none' }} />

<script lang="ts">
	import {
		DEFAULT_SPEED_MS,
		GameController,
		SHAPES,
		type AiAPI,
		type Dir,
		type GameSnapshot,
		type GameStorage
	} from '@2048/core';
	import Board from './Board.svelte';
	import Controls from './Controls.svelte';

	let {
		depth = 2,
		speed = DEFAULT_SPEED_MS,
		autoplay = false,
		showScores = false,
		constrainHeight = false,
		storage = undefined
	}: {
		depth?: number;
		speed?: number;
		autoplay?: boolean;
		showScores?: boolean;
		constrainHeight?: boolean;
		storage?: GameStorage;
	} = $props();

	// svelte-ignore state_referenced_locally
	const controller = new GameController({ storage });
	const initialSnap = controller.getSnapshot();
	let snap = $state<GameSnapshot>(initialSnap);

	function dispatchHostEvent(name: string, detail: unknown) {
		try {
			const host = $host();
			host?.dispatchEvent(new CustomEvent(name, { detail, bubbles: true, composed: true }));
		} catch {
			// Outside custom element context (e.g. SSR or direct Svelte mount)
		}
	}

	let prevScore = initialSnap.score;
	let prevBest = initialSnap.best;
	let prevMoves = initialSnap.moves;
	let prevStatus = initialSnap.status;
	let prevAiKey = `${initialSnap.aiReady}:${initialSnap.aiError}:${initialSnap.progress}:${initialSnap.thinking}:${initialSnap.auto}:${initialSnap.level}:${initialSnap.speedMs}`;

	$effect(() => {
		const unsub = controller.subscribe((next) => {
			snap = next;
			if (next.score !== prevScore || next.best !== prevBest || next.moves !== prevMoves) {
				prevScore = next.score;
				prevBest = next.best;
				prevMoves = next.moves;
				dispatchHostEvent('score', {
					score: next.score,
					best: next.best,
					moves: next.moves,
					maxTile: next.maxTile,
					H: next.H,
					W: next.W
				});
			}
			if (next.status !== prevStatus) {
				prevStatus = next.status;
				if (next.status === 'over') {
					dispatchHostEvent('game-over', {
						score: next.score,
						best: next.best,
						moves: next.moves,
						maxTile: next.maxTile,
						won: next.won
					});
				}
			}
			const aiKey = `${next.aiReady}:${next.aiError}:${next.progress}:${next.thinking}:${next.auto}:${next.level}:${next.speedMs}`;
			if (aiKey !== prevAiKey) {
				prevAiKey = aiKey;
				dispatchHostEvent('ai-state', {
					aiReady: next.aiReady,
					aiError: next.aiError,
					progress: next.progress,
					thinking: next.thinking,
					auto: next.auto,
					level: next.level,
					speedMs: next.speedMs
				});
			}
		});
		return () => {
			unsub();
			controller.destroy();
		};
	});

	$effect(() => {
		controller.setLevel(depth);
	});

	$effect(() => {
		controller.setSpeedMs(speed);
	});

	$effect(() => {
		if (autoplay && !snap.auto && snap.aiReady && snap.status === 'playing') {
			controller.toggleAuto();
		} else if (!autoplay && snap.auto) {
			controller.stopAuto();
		}
	});

	export function newGame(): void {
		controller.newGame();
	}

	export function move(dir: Dir): boolean {
		return controller.humanMove(dir);
	}

	export function hint(): Promise<Dir | null> {
		return controller.hint();
	}

	export function setShape(H: number, W: number): void {
		controller.setShape(H, W);
	}

	export function setAi(ai: AiAPI, modelUrl: string): Promise<void> {
		return controller.initAi(ai, modelUrl);
	}

	export function setOnWin(fn: (() => void) | null): void {
		controller.onWin = fn;
	}

	const KEYS: Record<string, Dir> = {
		ArrowUp: 'UP',
		ArrowDown: 'DOWN',
		ArrowLeft: 'LEFT',
		ArrowRight: 'RIGHT'
	};

	function onKey(e: KeyboardEvent) {
		if (e.key in KEYS) {
			e.preventDefault();
			controller.humanMove(KEYS[e.key]!);
		} else if (e.key === 'r' || e.key === 'R') {
			controller.newGame();
		}
	}

	let sx = 0;
	let sy = 0;
	function onTouchStart(e: TouchEvent) {
		const t = e.touches[0];
		if (!t) return;
		sx = t.clientX;
		sy = t.clientY;
	}
	function onTouchEnd(e: TouchEvent) {
		const t = e.changedTouches[0];
		if (!t) return;
		const dx = t.clientX - sx;
		const dy = t.clientY - sy;
		if (Math.max(Math.abs(dx), Math.abs(dy)) < 24) return;
		if (Math.abs(dx) > Math.abs(dy)) controller.humanMove(dx > 0 ? 'RIGHT' : 'LEFT');
		else controller.humanMove(dy > 0 ? 'DOWN' : 'UP');
	}
</script>

<svelte:window onkeydown={onKey} />

<div class="t2048-root" class:t2048-root-fit={constrainHeight}>
	{#if showScores}
		<div class="t2048-scores">
			<div class="t2048-score-card">
				<div class="t2048-score-label">Score</div>
				<div class="t2048-score-val">{snap.score}</div>
			</div>
			<div class="t2048-score-card">
				<div class="t2048-score-label">Best</div>
				<div class="t2048-score-val">{snap.best}</div>
			</div>
		</div>
	{/if}

	<div class="t2048-shapes">
		<span class="t2048-shapes-label">Board size · one AI plays them all</span>
		<div class="t2048-shape-row">
			{#each SHAPES as s (s.label)}
				<button
					type="button"
					class="t2048-shape-btn {snap.H === s.H && snap.W === s.W ? 't2048-shape-active' : ''}"
					onclick={() => controller.setShape(s.H, s.W)}
				>
					{s.label}
				</button>
			{/each}
		</div>
	</div>

	<div
		class="t2048-board-wrap"
		class:t2048-board-wrap-fit={constrainHeight}
		role="application"
		aria-label="2048 board"
		ontouchstart={onTouchStart}
		ontouchend={onTouchEnd}
	>
		<Board
			sprites={snap.sprites}
			H={snap.H}
			W={snap.W}
			hint={snap.hintDir}
			slideMs={snap.slideMs}
			{constrainHeight}
		/>
	</div>

	<div class="t2048-meta">
		<span class="t2048-badge">Max&nbsp;{snap.maxTile}</span>
		<span class="t2048-tabular">
			{snap.moves} moves{#if snap.thinking}&nbsp;· thinking…{/if}
		</span>
		{#if snap.status === 'over'}
			<span class="t2048-badge t2048-badge-over">Game over</span>
		{/if}
	</div>

	<Controls
		aiReady={snap.aiReady}
		aiError={snap.aiError}
		progress={snap.progress}
		status={snap.status}
		auto={snap.auto}
		level={snap.level}
		speedMs={snap.speedMs}
		onNewGame={() => controller.newGame()}
		onToggleAuto={() => controller.toggleAuto()}
		onStep={() => void controller.aiStep()}
		onHint={() => void controller.hint()}
		onLevelChange={(lvl) => controller.setLevel(lvl)}
		onSpeedChange={(ms) => controller.setSpeedMs(ms)}
	/>

	{#if snap.status === 'over'}
		<div class="t2048-gameover">
			<p class="t2048-gameover-title">Game over</p>
			<p class="t2048-gameover-sub">
				Max tile {snap.maxTile} · Score {snap.score} · {snap.moves} moves
			</p>
			<button type="button" class="t2048-gameover-btn" onclick={() => controller.newGame()}>
				New game
			</button>
		</div>
	{/if}
</div>

<style>
	.t2048-root {
		display: flex;
		flex-direction: column;
		gap: 0.9rem;
		width: 100%;
		font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
		color: hsl(var(--foreground, 240 10% 3.9%));
	}
	.t2048-root-fit {
		flex: 1 1 0;
		min-height: 0;
	}
	.t2048-scores {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.5rem;
	}
	.t2048-score-card {
		border-radius: calc(var(--radius, 0.5rem) - 2px);
		background: hsl(var(--muted, 240 4.8% 95.9%));
		padding: 0.5rem 0.75rem;
	}
	.t2048-score-label {
		font-size: 10px;
		font-weight: 500;
		text-transform: uppercase;
		letter-spacing: 0.05em;
		color: hsl(var(--muted-foreground, 240 3.8% 46.1%));
	}
	.t2048-score-val {
		font-size: 1.25rem;
		font-weight: 700;
		font-variant-numeric: tabular-nums;
	}
	.t2048-shapes {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
	}
	.t2048-shapes-label {
		font-size: 0.75rem;
		color: hsl(var(--muted-foreground, 240 3.8% 46.1%));
	}
	.t2048-shape-row {
		display: flex;
		flex-wrap: wrap;
		gap: 0.375rem;
	}
	.t2048-shape-btn {
		height: 2rem;
		padding: 0 0.625rem;
		font-size: 0.75rem;
		font-weight: 500;
		border-radius: calc(var(--radius, 0.5rem) - 2px);
		border: 1px solid hsl(var(--border, 240 5.9% 90%));
		background: transparent;
		color: hsl(var(--foreground, 240 10% 3.9%));
		cursor: pointer;
		font-family: inherit;
	}
	.t2048-shape-active {
		background: hsl(var(--primary, 240 5.9% 10%));
		color: hsl(var(--primary-foreground, 0 0% 98%));
		border-color: transparent;
	}
	.t2048-board-wrap {
		width: 100%;
		display: flex;
	}
	.t2048-board-wrap-fit {
		flex: 1 1 0;
		min-height: 10rem;
		min-width: 0;
	}
	.t2048-meta {
		display: flex;
		align-items: center;
		justify-content: space-between;
		font-size: 0.75rem;
		color: hsl(var(--muted-foreground, 240 3.8% 46.1%));
	}
	.t2048-tabular {
		font-variant-numeric: tabular-nums;
	}
	.t2048-badge {
		display: inline-flex;
		align-items: center;
		padding: 0.15rem 0.5rem;
		border-radius: 9999px;
		font-size: 0.75rem;
		font-weight: 600;
		background: hsl(var(--secondary, 240 4.8% 95.9%));
		color: hsl(var(--secondary-foreground, 240 5.9% 10%));
	}
	.t2048-badge-over {
		background: hsl(var(--destructive, 0 84.2% 60.2%));
		color: hsl(var(--destructive-foreground, 0 0% 98%));
	}
	.t2048-gameover {
		border-radius: var(--radius, 0.5rem);
		border: 1px solid hsl(var(--border, 240 5.9% 90%));
		background: hsl(var(--card, 0 0% 100%));
		color: hsl(var(--card-foreground, 240 10% 3.9%));
		padding: 1rem;
		text-align: center;
	}
	.t2048-gameover-title {
		font-weight: 600;
		margin: 0;
	}
	.t2048-gameover-sub {
		font-size: 0.875rem;
		color: hsl(var(--muted-foreground, 240 3.8% 46.1%));
		margin: 0.25rem 0 0;
	}
	.t2048-gameover-btn {
		margin-top: 0.75rem;
		height: 2.25rem;
		padding: 0 1rem;
		border-radius: calc(var(--radius, 0.5rem) - 2px);
		border: none;
		background: hsl(var(--primary, 240 5.9% 10%));
		color: hsl(var(--primary-foreground, 0 0% 98%));
		font-size: 0.875rem;
		font-weight: 500;
		cursor: pointer;
		font-family: inherit;
	}
</style>
