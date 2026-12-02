<script lang="ts">
	import type { Dir, Sprite } from '@2048/core';
	import Tile from './Tile.svelte';

	let {
		sprites,
		H = 4,
		W = 4,
		hint = null,
		slideMs = 100,
		constrainHeight = false
	}: {
		sprites: Sprite[];
		H?: number;
		W?: number;
		hint?: Dir | null;
		slideMs?: number;
		constrainHeight?: boolean;
	} = $props();

	let areaEl: HTMLDivElement | undefined = $state();
	let boardWidth = $state<number | null>(null);
	let boardHeight = $state<number | null>(null);

	const GAP_PX = 8;
	const PAD_PX = 16; // 8px * 2

	$effect(() => {
		if (!constrainHeight || !areaEl || typeof ResizeObserver === 'undefined') {
			boardWidth = null;
			boardHeight = null;
			return;
		}
		const update = () => {
			if (!areaEl) return;
			const aw = areaEl.clientWidth;
			const ah = areaEl.clientHeight;
			if (aw <= 0 || ah <= 0) return;
			const cellW = (aw - PAD_PX - GAP_PX * (W - 1)) / W;
			const cellH = (ah - PAD_PX - GAP_PX * (H - 1)) / H;
			const cell = Math.max(20, Math.floor(Math.min(cellW, cellH)));
			boardWidth = cell * W + GAP_PX * (W - 1) + PAD_PX;
			boardHeight = cell * H + GAP_PX * (H - 1) + PAD_PX;
		};
		update();
		const ro = new ResizeObserver(update);
		ro.observe(areaEl);
		return () => ro.disconnect();
	});

	const ARROW_ROT: Record<Dir, number> = {
		UP: 0,
		RIGHT: 90,
		DOWN: 180,
		LEFT: 270
	};
</script>

<div class="t2048-board-area" class:t2048-board-fit={constrainHeight} bind:this={areaEl}>
	<div
		class="t2048-board"
		style:--g="{GAP_PX}px"
		style:--slide="{slideMs}ms"
		style:--cols={W}
		style:--rows={H}
		style:aspect-ratio="{W} / {H}"
		style:width={boardWidth ? `${boardWidth}px` : '100%'}
		style:height={boardHeight ? `${boardHeight}px` : undefined}
	>
		<div
			class="t2048-grid"
			style:grid-template-columns="repeat({W}, minmax(0, 1fr))"
			style:grid-template-rows="repeat({H}, minmax(0, 1fr))"
		>
			{#each Array.from({ length: H * W }) as _, i (i)}
				<div class="t2048-cell"></div>
			{/each}
		</div>

		<div class="t2048-layer">
			{#each sprites as s (s.id)}
				<Tile sprite={s} cols={W} />
			{/each}
		</div>

		{#if hint}
			<div class="t2048-hint">
				<div class="t2048-hint-badge" style:transform="rotate({ARROW_ROT[hint]}deg)">
					<svg viewBox="0 0 24 24" width="44" height="44" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
						<path d="M12 19V5" />
						<path d="m5 12 7-7 7 7" />
					</svg>
				</div>
			</div>
		{/if}
	</div>
</div>

<style>
	.t2048-board-area {
		width: 100%;
		display: flex;
		align-items: center;
		justify-content: center;
	}
	.t2048-board-fit {
		flex: 1 1 0;
		min-height: 10rem;
		min-width: 0;
	}
	.t2048-board {
		position: relative;
		user-select: none;
		box-sizing: border-box;
	}
	.t2048-grid {
		display: grid;
		width: 100%;
		height: 100%;
		gap: 8px;
		padding: 8px;
		border-radius: 0.75rem;
		background: #bbada0;
		box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.12);
		box-sizing: border-box;
	}
	.t2048-cell {
		border-radius: 0.375rem;
		background: #cdc1b4;
	}
	.t2048-layer {
		pointer-events: none;
		position: absolute;
		inset: 8px;
	}
	.t2048-hint {
		pointer-events: none;
		position: absolute;
		inset: 0;
		display: flex;
		align-items: center;
		justify-content: center;
	}
	.t2048-hint-badge {
		border-radius: 9999px;
		background: rgb(0 0 0 / 0.45);
		padding: 0.9rem;
		color: #fff;
		display: flex;
		align-items: center;
		justify-content: center;
		box-shadow: 0 20px 25px -5px rgb(0 0 0 / 0.2);
	}
</style>
