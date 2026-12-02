<script lang="ts">
	import { expToTile, type Sprite } from '@2048/core';
	import { tileBg, tileFg, tileFontSize } from './palette';

	let { sprite, cols = 4 }: { sprite: Sprite; cols?: number } = $props();

	const value = $derived(expToTile(sprite.exp));
	const row = $derived(Math.floor(sprite.index / cols));
	const col = $derived(sprite.index % cols);
	const anim = $derived(
		sprite.popKind === 'merge' ? 't2048-merge' : sprite.popKind === 'spawn' ? 't2048-spawn' : ''
	);
</script>

<div class="t2048-tile" style="--r:{row}; --c:{col};">
	{#key sprite.pop}
		<div
			class="t2048-inner {anim}"
			style="background-color: {tileBg(value)}; color: {tileFg(value)}; font-size: {tileFontSize(value)};"
		>
			{value}
		</div>
	{/key}
</div>
