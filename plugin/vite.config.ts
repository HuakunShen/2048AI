import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig, type Plugin } from 'vite';

const rootDir = dirname(fileURLToPath(import.meta.url));
const packSrc = resolve(rootDir, '../assets/model.pack');

function copyModelPack(): Plugin {
	return {
		name: 'copy-model-pack',
		closeBundle() {
			if (!existsSync(packSrc)) return;
			const outDir = resolve(rootDir, 'dist');
			mkdirSync(outDir, { recursive: true });
			copyFileSync(packSrc, resolve(outDir, 'model.pack'));
		}
	};
}

export default defineConfig({
	base: './',
	plugins: [
		svelte({
			compilerOptions: {
				customElement: true
			}
		}),
		copyModelPack()
	],
	worker: {
		format: 'es'
	},
	build: {
		outDir: 'dist',
		emptyOutDir: true
	}
});
