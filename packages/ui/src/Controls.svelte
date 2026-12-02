<script lang="ts">
	import { DELAY_MAX, DELAY_MIN, STRENGTHS } from '@2048/core';

	let {
		aiReady,
		aiError,
		progress,
		status,
		auto,
		level,
		speedMs,
		onNewGame,
		onToggleAuto,
		onStep,
		onHint,
		onLevelChange,
		onSpeedChange
	}: {
		aiReady: boolean;
		aiError: string | null;
		progress: number;
		status: 'playing' | 'over';
		auto: boolean;
		level: number;
		speedMs: number;
		onNewGame: () => void;
		onToggleAuto: () => void;
		onStep: () => void;
		onHint: () => void;
		onLevelChange: (level: number) => void;
		onSpeedChange: (speedMs: number) => void;
	} = $props();

	const playable = $derived(aiReady && status === 'playing');
	const toDelay = (s: number) => DELAY_MIN + DELAY_MAX - s;
	const sliderValue = $derived(toDelay(speedMs));
</script>

<div class="t2048-controls">
	{#if aiError}
		<div class="t2048-ai-error" role="status">
			AI unavailable ({aiError}) — human play remains active.
		</div>
	{:else if !aiReady}
		<div class="t2048-progress-wrap">
			<div class="t2048-progress-label">
				<span>Downloading AI model…</span>
				<span class="t2048-tabular">{Math.round(progress * 100)}%</span>
			</div>
			<div class="t2048-progress-track">
				<div class="t2048-progress-fill" style:width="{Math.round(progress * 100)}%"></div>
			</div>
		</div>
	{/if}

	<div class="t2048-btn-grid">
		<button type="button" class="t2048-btn t2048-btn-secondary" onclick={onNewGame}>
			New
		</button>
		<button
			type="button"
			class="t2048-btn t2048-btn-primary"
			onclick={onToggleAuto}
			disabled={!playable}
		>
			{auto ? 'Pause' : 'Auto-play'}
		</button>
		<button
			type="button"
			class="t2048-btn t2048-btn-outline"
			onclick={onStep}
			disabled={!playable || auto}
		>
			Step
		</button>
		<button
			type="button"
			class="t2048-btn t2048-btn-outline"
			onclick={onHint}
			disabled={!playable || auto}
		>
			Hint
		</button>
	</div>

	<div class="t2048-section">
		<span class="t2048-muted-label">AI strength</span>
		<div class="t2048-strength-grid">
			{#each STRENGTHS as s (s.level)}
				<button
					type="button"
					class="t2048-btn t2048-btn-sm {level === s.level ? 't2048-btn-primary' : 't2048-btn-outline'}"
					title={s.hint}
					onclick={() => onLevelChange(s.level)}
				>
					{s.label}
				</button>
			{/each}
		</div>
		<span class="t2048-hint-text">
			{STRENGTHS.find((s) => s.level === level)?.hint}
		</span>
	</div>

	<div class="t2048-section">
		<div class="t2048-progress-label">
			<span>Auto-play speed</span>
			<span class="t2048-tabular">{speedMs} ms/move</span>
		</div>
		<input
			class="t2048-slider"
			type="range"
			min={DELAY_MIN}
			max={DELAY_MAX}
			step={20}
			value={sliderValue}
			aria-label="Auto-play speed"
			oninput={(e) => onSpeedChange(toDelay(Number((e.currentTarget as HTMLInputElement).value)))}
		/>
	</div>
</div>

<style>
	.t2048-controls {
		display: flex;
		flex-direction: column;
		gap: 0.75rem;
		width: 100%;
	}
	.t2048-ai-error {
		font-size: 0.75rem;
		color: var(--t2048-muted-fg, var(--muted-foreground, GrayText));
		padding: 0.35rem 0.5rem;
		border-radius: calc(var(--radius, 0.5rem) - 2px);
		border: 1px solid var(--t2048-border, var(--border, GrayText));
	}
	.t2048-progress-wrap {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
	}
	.t2048-progress-label {
		display: flex;
		justify-content: space-between;
		font-size: 0.75rem;
		color: var(--t2048-muted-fg, var(--muted-foreground, GrayText));
	}
	.t2048-progress-track {
		height: 0.45rem;
		width: 100%;
		border-radius: 9999px;
		background: var(--t2048-muted, var(--muted, #f4f4f5));
		overflow: hidden;
	}
	.t2048-progress-fill {
		height: 100%;
		background: var(--t2048-primary, var(--primary, CanvasText));
		transition: width 150ms ease;
	}
	.t2048-btn-grid {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.5rem;
	}
	.t2048-strength-grid {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.5rem;
	}
	.t2048-section {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
	}
	.t2048-muted-label {
		font-size: 0.75rem;
		color: var(--t2048-muted-fg, var(--muted-foreground, GrayText));
	}
	.t2048-hint-text {
		font-size: 11px;
		color: var(--t2048-muted-fg, var(--muted-foreground, GrayText));
	}
	.t2048-tabular {
		font-variant-numeric: tabular-nums;
	}
	.t2048-btn {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		height: 2.5rem;
		padding: 0 0.75rem;
		border-radius: calc(var(--radius, 0.5rem) - 2px);
		font-size: 0.875rem;
		font-weight: 500;
		cursor: pointer;
		border: 1px solid transparent;
		transition: opacity 120ms ease, background-color 120ms ease;
		font-family: inherit;
	}
	.t2048-btn-sm {
		height: 2.25rem;
		font-size: 0.8125rem;
	}
	.t2048-btn:disabled {
		opacity: 0.45;
		cursor: not-allowed;
	}
	.t2048-btn-primary {
		background: var(--t2048-primary, var(--primary, CanvasText));
		color: var(--t2048-primary-fg, var(--primary-foreground, Canvas));
	}
	.t2048-btn-secondary {
		background: var(--t2048-secondary, var(--secondary, #f4f4f5));
		color: var(--t2048-secondary-fg, var(--secondary-foreground, CanvasText));
	}
	.t2048-btn-outline {
		background: transparent;
		color: var(--t2048-fg, var(--foreground, CanvasText));
		border-color: var(--t2048-border, var(--border, GrayText));
	}
	.t2048-btn:not(:disabled):hover {
		opacity: 0.9;
	}
	.t2048-slider {
		width: 100%;
		accent-color: var(--t2048-primary, var(--primary, CanvasText));
		cursor: pointer;
	}
</style>
