import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const manifestPath = resolve(rootDir, 'wasm-codec/Cargo.toml');
const targetWasm = resolve(
  rootDir,
  'wasm-codec/target/wasm32-unknown-unknown/release/gif_codec.wasm',
);
const outWasm = resolve(rootDir, 'public/codec.wasm');

const onlyIfMissing = process.argv.includes('--if-missing');
if (onlyIfMissing && existsSync(outWasm)) {
  process.exit(0);
}

execFileSync(
  'cargo',
  ['build', '--manifest-path', manifestPath, '--target', 'wasm32-unknown-unknown', '--release'],
  { stdio: 'inherit' },
);

mkdirSync(dirname(outWasm), { recursive: true });
copyFileSync(targetWasm, outWasm);
