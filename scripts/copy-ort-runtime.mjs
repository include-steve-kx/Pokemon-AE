import fs from 'node:fs';
import path from 'node:path';

const projectRoot = process.cwd();
const srcDir = path.join(projectRoot, 'node_modules', 'onnxruntime-web', 'dist');
const outDir = path.join(projectRoot, 'src', 'ort');

const files = [
  'ort.wasm.mjs',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
  'ort-wasm-simd-threaded.asyncify.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm'
];

function exists(p) {
  try {
    fs.accessSync(p, fs.constants.F_OK);
    return true;
  } catch {
    return false;
  }
}

if (!exists(srcDir)) {
  console.error(`[copy-ort-runtime] Missing ${srcDir}. Did you run npm install?`);
  process.exit(1);
}

fs.mkdirSync(outDir, { recursive: true });

let copied = 0;
for (const name of files) {
  const src = path.join(srcDir, name);
  const dst = path.join(outDir, name);
  if (!exists(src)) {
    console.error(`[copy-ort-runtime] Missing ${src}`);
    process.exit(1);
  }
  fs.copyFileSync(src, dst);
  copied++;
}

console.log(`[copy-ort-runtime] Copied ${copied} ORT runtime files to src/ort/`);


