/**
 * Framework-free game controller for a variable H×W 2048 board.
 * Owns board/score state, two-phase sprite transitions, and optional AI worker handle.
 */
import { DIRS, Engine, expToTile, type Board, type Dir, type Rng } from './engine';
import type { DepthCfg } from './expectimax';
import { SpriteTracker, type Sprite } from './sprites';
import { memoryStorage, type GameStorage } from './storage';
import type { AiAPI } from './worker';

export type Status = 'playing' | 'over';

/** Selectable board shapes (min dimension ≥ 4 plays best; 3×N is intentionally hard). */
export const SHAPES = [
	{ H: 4, W: 4, label: '4×4' },
	{ H: 5, W: 5, label: '5×5' },
	{ H: 4, W: 5, label: '4×5' },
	{ H: 5, W: 4, label: '5×4' },
	{ H: 6, W: 6, label: '6×6' },
	{ H: 3, W: 4, label: '3×4' }
] as const;

/** Search strength: 1 = greedy, 2 = depth-2, 3 = depth-3 adaptive endgame. */
export const STRENGTHS = [
	{ level: 1, label: 'Fast', hint: 'greedy (depth 1)' },
	{ level: 2, label: 'Strong', hint: 'expectimax depth 2' },
	{ level: 3, label: 'Max', hint: 'depth 3, adaptive' }
] as const;

const ADAPTIVE: [number, number][] = [
	[0.15, 4],
	[0.35, 3]
];

export function depthCfgFor(level: number): DepthCfg {
	if (level <= 1) return { depth: 1 };
	if (level === 2) return { depth: 2 };
	return { depth: 3, adaptive: ADAPTIVE, elseDepth: 2, maxChanceCells: 8 };
}

const SLIDE_MS = 100;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export const DELAY_MIN = 20;
export const DELAY_MAX = 600;
export const DEFAULT_SPEED_MS = 140;

export interface GameSnapshot {
	H: number;
	W: number;
	board: Board;
	sprites: Sprite[];
	score: number;
	best: number;
	moves: number;
	status: Status;
	won: boolean;
	aiReady: boolean;
	aiError: string | null;
	progress: number;
	thinking: boolean;
	auto: boolean;
	level: number;
	speedMs: number;
	hintDir: Dir | null;
	maxTile: number;
	slideMs: number;
	hasMoves: boolean;
}

export type GameListener = (snapshot: GameSnapshot) => void;

export interface ControllerOptions {
	H?: number;
	W?: number;
	rng?: Rng;
	storage?: GameStorage;
	slideMs?: number;
}

export class GameController {
	private H: number;
	private W: number;
	private engine: Engine;
	private rng: Rng;
	private storage: GameStorage;
	private tracker = new SpriteTracker();
	private baseSlideMs: number;

	private board: Board;
	private sprites: Sprite[] = [];
	private score = 0;
	private best = 0;
	private moves = 0;
	private status: Status = 'playing';
	private won = false;

	private aiReady = false;
	private aiError: string | null = null;
	private progress = 0;
	private thinking = false;

	private auto = false;
	private level = 2;
	private speedMs = DEFAULT_SPEED_MS;
	private hintDir: Dir | null = null;

	private ai: AiAPI | null = null;
	private pendingTimer: ReturnType<typeof setTimeout> | null = null;
	private pendingFinalize: (() => void) | null = null;
	private listeners = new Set<GameListener>();

	onWin: (() => void) | null = null;

	constructor(opts: ControllerOptions = {}) {
		const savedShape = opts.storage?.getLastShape?.();
		this.H = opts.H ?? savedShape?.H ?? 4;
		this.W = opts.W ?? savedShape?.W ?? 4;
		this.rng = opts.rng ?? Math.random;
		this.storage = opts.storage ?? memoryStorage();
		this.baseSlideMs = opts.slideMs ?? SLIDE_MS;
		this.engine = new Engine(this.H, this.W);
		this.best = this.storage.getBest(this.shapeKey());
		this.board = this.engine.initBoard(this.rng);
		this.sprites = this.tracker.reset(this.board, this.engine.nCells);
	}

	private shapeKey(): string {
		return `${this.H}x${this.W}`;
	}

	private currentSlideMs(): number {
		return this.auto ? Math.min(this.baseSlideMs, Math.max(45, this.speedMs)) : this.baseSlideMs;
	}

	getSnapshot(): GameSnapshot {
		return {
			H: this.H,
			W: this.W,
			board: this.board,
			sprites: this.sprites,
			score: this.score,
			best: this.best,
			moves: this.moves,
			status: this.status,
			won: this.won,
			aiReady: this.aiReady,
			aiError: this.aiError,
			progress: this.progress,
			thinking: this.thinking,
			auto: this.auto,
			level: this.level,
			speedMs: this.speedMs,
			hintDir: this.hintDir,
			maxTile: expToTile(this.engine.maxExp(this.board)),
			slideMs: this.currentSlideMs(),
			hasMoves: DIRS.some((d) => this.engine.move(this.board, d).changed)
		};
	}

	subscribe(listener: GameListener): () => void {
		this.listeners.add(listener);
		listener(this.getSnapshot());
		return () => {
			this.listeners.delete(listener);
		};
	}

	private emit(): void {
		const snap = this.getSnapshot();
		for (const l of this.listeners) l(snap);
	}

	async initAi(ai: AiAPI, modelUrl: string): Promise<void> {
		if (this.ai) return;
		this.ai = ai;
		this.aiError = null;
		this.progress = 0;
		this.emit();
		try {
			await ai.init(modelUrl, (p) => {
				this.progress = p;
				this.emit();
			});
			this.aiReady = true;
			this.progress = 1;
			this.emit();
		} catch (err) {
			this.aiReady = false;
			this.aiError = err instanceof Error ? err.message : String(err);
			this.emit();
		}
	}

	setLevel(level: number): void {
		this.level = level;
		this.emit();
	}

	setSpeedMs(speedMs: number): void {
		this.speedMs = speedMs;
		this.emit();
	}

	setShape(H: number, W: number): void {
		if (H === this.H && W === this.W) {
			this.newGame();
			return;
		}
		this.stopAuto();
		this.cancelPending();
		this.H = H;
		this.W = W;
		this.engine = new Engine(H, W);
		this.storage.setLastShape?.(H, W);
		this.best = this.storage.getBest(this.shapeKey());
		this.resetGameInternal();
	}

	newGame(): void {
		this.stopAuto();
		this.cancelPending();
		this.resetGameInternal();
	}

	private resetGameInternal(): void {
		this.board = this.engine.initBoard(this.rng);
		this.score = 0;
		this.moves = 0;
		this.won = false;
		this.hintDir = null;
		this.status = 'playing';
		this.sprites = this.tracker.reset(this.board, this.engine.nCells);
		this.emit();
	}

	private applyDir(dir: Dir): boolean {
		if (this.status !== 'playing') return false;
		this.flushPending();

		const plan = this.engine.planMove(this.board, dir);
		if (!plan.changed) return false;

		const { sprites: slid, mergedCells } = this.tracker.applySlides(this.sprites, plan.slides);
		this.sprites = slid;

		const after = plan.after;
		const spawned = this.engine.spawnCell(after, this.rng);
		this.board = after;
		this.score += plan.reward;
		if (this.score > this.best) {
			this.best = this.score;
			this.storage.setBest(this.shapeKey(), this.best);
		}
		this.moves++;
		this.hintDir = null;
		if (!this.won && this.engine.hasWon(after)) {
			this.won = true;
			this.onWin?.();
		}
		if (this.engine.isDone(after)) this.status = 'over';

		this.pendingFinalize = () => {
			this.sprites = this.tracker.finalizeStep(this.sprites, this.board, mergedCells, spawned);
			this.pendingFinalize = null;
			this.pendingTimer = null;
			this.emit();
		};
		const delay = this.currentSlideMs();
		if (delay <= 0) {
			this.pendingFinalize();
		} else {
			this.emit();
			this.pendingTimer = setTimeout(this.pendingFinalize, delay);
		}
		return true;
	}

	flushPending(): void {
		if (this.pendingTimer) {
			clearTimeout(this.pendingTimer);
			this.pendingTimer = null;
		}
		const f = this.pendingFinalize;
		if (f) {
			this.pendingFinalize = null;
			f();
		}
	}

	private cancelPending(): void {
		if (this.pendingTimer) {
			clearTimeout(this.pendingTimer);
			this.pendingTimer = null;
		}
		this.pendingFinalize = null;
	}

	humanMove(dir: Dir): boolean {
		if (this.auto) return false;
		return this.applyDir(dir);
	}

	async aiStep(): Promise<boolean> {
		if (!this.ai || !this.aiReady || this.status !== 'playing') return false;
		this.thinking = true;
		this.emit();
		try {
			const { dir } = await this.ai.bestMove(
				Array.from(this.board),
				this.H,
				this.W,
				depthCfgFor(this.level)
			);
			if (!dir) {
				this.status = 'over';
				this.emit();
				return false;
			}
			return this.applyDir(dir);
		} finally {
			this.thinking = false;
			this.emit();
		}
	}

	toggleAuto(): void {
		if (this.auto) {
			this.stopAuto();
			this.emit();
		} else if (this.aiReady && this.status === 'playing') {
			this.auto = true;
			this.emit();
			void this.autoLoop();
		}
	}

	stopAuto(): void {
		this.auto = false;
	}

	private async autoLoop(): Promise<void> {
		while (this.auto && this.status === 'playing') {
			const moved = await this.aiStep();
			if (!moved) break;
			await sleep(this.speedMs);
		}
		this.auto = false;
		this.emit();
	}

	async hint(): Promise<Dir | null> {
		if (!this.ai || !this.aiReady || this.status !== 'playing') return null;
		this.thinking = true;
		this.emit();
		try {
			const { dir } = await this.ai.bestMove(
				Array.from(this.board),
				this.H,
				this.W,
				depthCfgFor(this.level)
			);
			this.hintDir = dir;
			return dir;
		} finally {
			this.thinking = false;
			this.emit();
		}
	}

	destroy(): void {
		this.stopAuto();
		this.cancelPending();
		this.listeners.clear();
	}
}
