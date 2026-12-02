import type { GameController } from '@2048/core';

/**
 * Synchronises external `autoplay` prop changes onto a {@link GameController}
 * without interfering with internal UI button toggles when the prop hasn't changed.
 */
export function createAutoplaySync() {
	let prevAutoplay = false;

	return (controller: GameController, autoplay: boolean): void => {
		if (autoplay === prevAutoplay) return;
		prevAutoplay = autoplay;
		const current = controller.getSnapshot();
		if (autoplay && !current.auto && current.aiReady && current.status === 'playing') {
			controller.toggleAuto();
		} else if (!autoplay && current.auto) {
			controller.stopAuto();
		}
	};
}
