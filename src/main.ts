import * as ort from 'onnxruntime-web';

// Even in WebGPU-only mode, onnxruntime-web loads a small WASM "core" runtime.
// We provide explicit URLs for these artifacts via Vite's `?url` so they are served
// with the correct MIME types and don't accidentally resolve to index.html (404 fallback).
//
// NOTE: We *cannot* deep-import from `onnxruntime-web/dist/...` in Vite because the package's
// `exports` map blocks those specifiers. Instead we copy the needed runtime files into `src/ort/`
// in postinstall (see scripts/copy-ort-runtime.mjs) and import from there.
import ortWasmSimdThreadedJsepMjsUrl from './ort/ort-wasm-simd-threaded.jsep.mjs?url';
import ortWasmSimdThreadedJsepWasmUrl from './ort/ort-wasm-simd-threaded.jsep.wasm?url';

// Public paths (served by Vite from /public)
// Keep filenames consistent with the training/export notebook (`Jabrils_Pokemon_Autoencoder.ipynb`).
const ENCODER_URL = '/models/pokemon_encoder_fp16.onnx';
const DECODER_URL = '/models/pokemon_decoder_fp16.onnx';

const W = 64;
const H = 64;
const LATENT_DIMS: [number, number, number, number] = [1, 512, 4, 4];

type EP = 'webgpu';

// Set true only when debugging dtype/IO issues.
const DEBUG_F16 = false;

const elIn = document.getElementById('in') as HTMLCanvasElement;
const elOut = document.getElementById('out') as HTMLCanvasElement;
const elFile = document.getElementById('file') as HTMLInputElement;
const elRoundTrip = document.getElementById('roundTrip') as HTMLButtonElement;
const elDecodeRandom = document.getElementById('decodeRandom') as HTMLButtonElement;
const elDecodeZeros = document.getElementById('decodeZeros') as HTMLButtonElement;
const elDecodePokemonLatent = document.getElementById('decodePokemonLatent') as HTMLButtonElement;
const elClearLog = document.getElementById('clearLog') as HTMLButtonElement;
const elLog = document.getElementById('log') as HTMLPreElement;

const inCtx = must2d(elIn);
const outCtx = must2d(elOut);

let encoderSession: ort.InferenceSession | null = null;
let decoderSession: ort.InferenceSession | null = null;
let encoderEP: EP | null = null;
let decoderEP: EP | null = null;
let encoderInputType: ort.Tensor.Type = 'float32';
let decoderInputType: ort.Tensor.Type = 'float32';

type LatentsMeta = {
  count: number;
  shapePerItem: [number, number, number];
  dtype: 'float16' | string;
  layout: 'NCHW' | string;
  strideFloatsPerItem: number;
};

type LatentPool = {
  meta: LatentsMeta;
  buffer: ArrayBuffer;
  poolIndices: number[];
  stride: number; // float16 elements per item
};

let latentPool: LatentPool | null = null;

main().catch((e) => {
  logLine(`Fatal: ${formatErr(e)}`);
});

async function main() {
  disableButtons(true);
  elClearLog.addEventListener('click', () => (elLog.textContent = ''));

  // Reduce ORT console noise (eg. CPUID vendor warnings in browser/WASM environments).
  // ort.env.logLevel = 'error';

  // Configure WASM runtime artifacts (required even for WebGPU EP).
  // ORT expects either a string prefix or { mjs, wasm } (not a filename->URL map).
  // WebGPU EP requires the JSEP-enabled runtime.
  ort.env.wasm.wasmPaths = {
    mjs: ortWasmSimdThreadedJsepMjsUrl,
    wasm: ortWasmSimdThreadedJsepWasmUrl
  };
  // Keep it simple: single-threaded runtime avoids COOP/COEP issues.
  ort.env.wasm.numThreads = 1;

  // WebGPU-only: hard fail early if not supported.
  if (!('gpu' in navigator) || !(navigator as any).gpu) {
    logLine('ERROR: WebGPU is not available in this browser.');
    logLine('This smoke test is WebGPU-only (WASM fallback is not used).');
    logLine('Try Chrome/Edge/Canary with WebGPU enabled, or a recent Chromium-based browser.');
    return;
  }

  clearCanvas(inCtx, W, H);
  clearCanvas(outCtx, W, H);
  drawTestPattern(inCtx, W, H);

  logLine('Loading models...');
  const { session: enc, ep: encEp } = await createWebGpuSession(ENCODER_URL, {
    externalDataPath: 'pokemon_encoder_fp16.onnx.data',
    externalDataUrl: '/models/pokemon_encoder_fp16.onnx.data'
  });
  const { session: dec, ep: decEp } = await createWebGpuSession(DECODER_URL, {
    externalDataPath: 'pokemon_decoder_fp16.onnx.data',
    externalDataUrl: '/models/pokemon_decoder_fp16.onnx.data'
  });
  encoderSession = enc;
  decoderSession = dec;
  encoderEP = encEp;
  decoderEP = decEp;

  // ORT typings have differed across versions (sometimes metadata is indexed by name, sometimes by index),
  // so we read it defensively.
  const encMeta = (encoderSession as any).inputMetadata?.[encoderSession.inputNames[0]] ?? (encoderSession as any).inputMetadata?.[0];
  const decMeta = (decoderSession as any).inputMetadata?.[decoderSession.inputNames[0]] ?? (decoderSession as any).inputMetadata?.[0];
  encoderInputType = normalizeTensorType(encMeta?.type);
  decoderInputType = normalizeTensorType(decMeta?.type);

  logLine(`Encoder EP: ${encoderEP}`);
  logLine(`Decoder EP: ${decoderEP}`);
  logLine(`Encoder input: name=${encoderSession.inputNames[0]} type=${encoderInputType}`);
  logLine(`Encoder output: name=${encoderSession.outputNames[0]}`);
  logLine(`Decoder input: name=${decoderSession.inputNames[0]} type=${decoderInputType}`);
  logLine(`Decoder output: name=${decoderSession.outputNames[0]}`);

  // Warmup to avoid first-run skew.
  logLine('Warming up (1 pass each)...');
  await warmup();
  logLine('Ready.');

  // Optional: preload a small pool of dataset latents for quick "decode a real Pokémon latent" tests.
  elDecodePokemonLatent.disabled = true;
  preloadPokemonLatentPool(100).catch((e) => {
    logLine(`Latents preload error: ${formatErr(e)}`);
  });

  elFile.addEventListener('change', async () => {
    try {
      const file = elFile.files?.[0];
      if (!file) return;
      await loadImageToInputCanvas(file);
      logLine(`Loaded: ${file.name}`);
    } catch (e) {
      logLine(`Image load error: ${formatErr(e)}`);
    }
  });

  elRoundTrip.addEventListener('click', async () => {
    await guarded('Round-trip', async () => {
      const enc = mustSession(encoderSession, 'encoderSession');
      const dec = mustSession(decoderSession, 'decoderSession');

      const x = canvasToCHW(elIn);
      const xTensor = makeTensor(encoderInputType, x, [1, 3, H, W]);

      const t0 = performance.now();
      const tEnc0 = performance.now();
      const encFeeds = { [enc.inputNames[0]]: xTensor };
      const encOut = await enc.run(encFeeds);
      const tEnc1 = performance.now();

      const z = encOut[enc.outputNames[0]];
      if (!z) throw new Error('Encoder returned no output tensor.');

      const tDec0 = performance.now();
      const decFeeds = { [dec.inputNames[0]]: z };
      const decOut = await dec.run(decFeeds);
      const tDec1 = performance.now();

      const y = decOut[dec.outputNames[0]];
      if (!y) throw new Error('Decoder returned no output tensor.');

      const t1 = performance.now();

      const yF32 = await tensorToFloat32Async(y);
      renderCHWToCanvas(outCtx, yF32, W, H);

      const stats = tensorStats(yF32);
      logLine('');
      logLine('[Round-trip]');
      logLine(`latent shape: [${z.dims.join(',')}] type=${z.type}`);
      logLine(`output shape: [${y.dims.join(',')}] type=${y.type}`);
      logLine(`output stats: min=${stats.min.toFixed(4)} max=${stats.max.toFixed(4)} mean=${stats.mean.toFixed(4)}`);
      if (DEBUG_F16) {
        const xStats = tensorStats(x);
        const zStats = tensorStats(await tensorToFloat32Async(z));
        logLine(`debug input stats:  min=${xStats.min.toFixed(4)} max=${xStats.max.toFixed(4)} mean=${xStats.mean.toFixed(4)}`);
        logLine(`debug latent stats: min=${zStats.min.toFixed(4)} max=${zStats.max.toFixed(4)} mean=${zStats.mean.toFixed(4)}`);
      }
      logLine(
        `timing (ms): encoder=${(tEnc1 - tEnc0).toFixed(2)} decoder=${(tDec1 - tDec0).toFixed(2)} total=${(t1 - t0).toFixed(2)}`
      );
    });
  });

  elDecodeRandom.addEventListener('click', async () => {
    await guarded('Decode random latent', async () => {
      const dec = mustSession(decoderSession, 'decoderSession');
      const zData = sampleLatentRandn(LATENT_DIMS);
      const zTensor = makeTensor(decoderInputType, zData, LATENT_DIMS);

      const t0 = performance.now();
      const decOut = await dec.run({ [dec.inputNames[0]]: zTensor });
      const t1 = performance.now();

      const y = decOut[dec.outputNames[0]];
      if (!y) throw new Error('Decoder returned no output tensor.');

      const yF32 = await tensorToFloat32Async(y);
      renderCHWToCanvas(outCtx, yF32, W, H);

      const stats = tensorStats(yF32);
      logLine('');
      logLine('[Decode random latent]');
      logLine(`latent shape: [${LATENT_DIMS.join(',')}] type=${decoderInputType}`);
      logLine(`output shape: [${y.dims.join(',')}] type=${y.type}`);
      logLine(`output stats: min=${stats.min.toFixed(4)} max=${stats.max.toFixed(4)} mean=${stats.mean.toFixed(4)}`);
      if (DEBUG_F16) {
        const zStats = tensorStats(zData);
        logLine(`debug latent stats: min=${zStats.min.toFixed(4)} max=${zStats.max.toFixed(4)} mean=${zStats.mean.toFixed(4)}`);
      }
      logLine(`timing (ms): decoder=${(t1 - t0).toFixed(2)}`);
    });
  });

  elDecodeZeros.addEventListener('click', async () => {
    await guarded('Decode zeros latent', async () => {
      const dec = mustSession(decoderSession, 'decoderSession');
      const zData = new Float32Array(sizeOf(LATENT_DIMS));
      const zTensor = makeTensor(decoderInputType, zData, LATENT_DIMS);

      const t0 = performance.now();
      const decOut = await dec.run({ [dec.inputNames[0]]: zTensor });
      const t1 = performance.now();

      const y = decOut[dec.outputNames[0]];
      if (!y) throw new Error('Decoder returned no output tensor.');

      const yF32 = await tensorToFloat32Async(y);
      renderCHWToCanvas(outCtx, yF32, W, H);

      const stats = tensorStats(yF32);
      logLine('');
      logLine('[Decode zeros latent]');
      logLine(`latent shape: [${LATENT_DIMS.join(',')}] type=${decoderInputType}`);
      logLine(`output shape: [${y.dims.join(',')}] type=${y.type}`);
      logLine(`output stats: min=${stats.min.toFixed(4)} max=${stats.max.toFixed(4)} mean=${stats.mean.toFixed(4)}`);
      logLine(`timing (ms): decoder=${(t1 - t0).toFixed(2)}`);
    });
  });

  elDecodePokemonLatent.addEventListener('click', async () => {
    await guarded('Decode random Pokémon latent', async () => {
      const dec = mustSession(decoderSession, 'decoderSession');
      if (!latentPool || latentPool.poolIndices.length === 0) {
        throw new Error(
          'Latent pool is not loaded. Ensure public/latents/latents.f16 and public/latents/latents_meta.json exist, then reload.'
        );
      }

      const pick = latentPool.poolIndices[(Math.random() * latentPool.poolIndices.length) | 0];
      const zView = getLatentView(latentPool.buffer, pick, latentPool.stride);
      const zTensor = makeTensorFromFloat16Cpu(decoderInputType, zView, LATENT_DIMS);

      const t0 = performance.now();
      const decOut = await dec.run({ [dec.inputNames[0]]: zTensor });
      const t1 = performance.now();

      const y = decOut[dec.outputNames[0]];
      if (!y) throw new Error('Decoder returned no output tensor.');

      const yF32 = await tensorToFloat32Async(y);
      renderCHWToCanvas(outCtx, yF32, W, H);

      const stats = tensorStats(yF32);
      logLine('');
      logLine('[Decode random Pokémon latent]');
      logLine(`latent index: ${pick} / ${latentPool.meta.count - 1}`);
      logLine(`latent shape: [${LATENT_DIMS.join(',')}] type=${decoderInputType}`);
      logLine(`output shape: [${y.dims.join(',')}] type=${y.type}`);
      logLine(`output stats: min=${stats.min.toFixed(4)} max=${stats.max.toFixed(4)} mean=${stats.mean.toFixed(4)}`);
      logLine(`timing (ms): decoder=${(t1 - t0).toFixed(2)}`);
    });
  });

  disableButtons(false);
}

async function warmup() {
  const enc = mustSession(encoderSession, 'encoderSession');
  const dec = mustSession(decoderSession, 'decoderSession');

  const x0 = new Float32Array(1 * 3 * H * W);
  const xTensor = makeTensor(encoderInputType, x0, [1, 3, H, W]);
  const encOut = await enc.run({ [enc.inputNames[0]]: xTensor });
  const z = encOut[enc.outputNames[0]];
  if (!z) throw new Error('Warmup: encoder returned no output tensor.');

  const zForDec = z.type === decoderInputType ? z : makeTensor(decoderInputType, tensorToFloat32(z), z.dims as number[]);
  await dec.run({ [dec.inputNames[0]]: zForDec });
}

async function createWebGpuSession(
  modelUrl: string,
  external?: { externalDataPath: string; externalDataUrl: string }
): Promise<{ session: ort.InferenceSession; ep: EP }> {
  const opts: any = { executionProviders: ['webgpu'] };
  if (external) {
    // This is required for models saved with external data (*.onnx.data) in the browser.
    // `path` must exactly match the location stored inside the ONNX file.
    opts.externalData = [{ path: external.externalDataPath, data: external.externalDataUrl }];
  }
  const session = await ort.InferenceSession.create(modelUrl, opts);
  return { session, ep: 'webgpu' };
}

async function preloadPokemonLatentPool(poolSize: number) {
  const t0 = performance.now();
  logLine(`Loading precomputed latents (pool=${poolSize})...`);

  const metaRes = await fetch('/latents/latents_meta.json');
  if (!metaRes.ok) throw new Error(`Failed to fetch latents_meta.json (${metaRes.status})`);
  const meta = (await metaRes.json()) as LatentsMeta;

  if (meta.dtype !== 'float16') throw new Error(`Expected latents dtype float16, got ${meta.dtype}`);
  if (meta.layout !== 'NCHW') throw new Error(`Expected latents layout NCHW, got ${meta.layout}`);

  const stride = meta.strideFloatsPerItem;
  const expectedStride = meta.shapePerItem[0] * meta.shapePerItem[1] * meta.shapePerItem[2];
  if (stride !== expectedStride) {
    logLine(`Warning: meta.strideFloatsPerItem=${stride}, expected ${expectedStride}.`);
  }

  const binRes = await fetch('/latents/latents.f16');
  if (!binRes.ok) throw new Error(`Failed to fetch latents.f16 (${binRes.status})`);
  const buffer = await binRes.arrayBuffer();

  const expectedBytes = meta.count * stride * 2;
  if (buffer.byteLength < expectedBytes) {
    throw new Error(`latents.f16 is too small (${buffer.byteLength} bytes), expected at least ${expectedBytes} bytes.`);
  }

  const poolN = Math.min(poolSize, meta.count);
  const poolIndices = sampleUniqueIndices(meta.count, poolN);

  latentPool = { meta, buffer, poolIndices, stride };
  elDecodePokemonLatent.disabled = false;

  const t1 = performance.now();
  logLine(`Latents ready: count=${meta.count} pool=${poolN} (loaded ${(t1 - t0).toFixed(2)} ms)`);
}

function sampleUniqueIndices(count: number, k: number): number[] {
  // Partial Fisher–Yates shuffle for uniqueness.
  const arr = new Uint32Array(count);
  for (let i = 0; i < count; i++) arr[i] = i;
  for (let i = 0; i < k; i++) {
    const j = i + ((Math.random() * (count - i)) | 0);
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return Array.from(arr.slice(0, k));
}

function getLatentView(buffer: ArrayBuffer, index: number, stride: number): Uint16Array | any {
  const byteOffset = index * stride * 2;
  const F16 = (globalThis as any).Float16Array;
  if (typeof F16 !== 'undefined') {
    return new F16(buffer, byteOffset, stride);
  }
  return new Uint16Array(buffer, byteOffset, stride);
}

function makeTensor(type: ort.Tensor.Type, dataF32: Float32Array, dims: readonly number[]) {
  // One shared function for tensor creation; converts Float32Array to float16 when needed.
  if (type === 'float16') {
    const F16 = (globalThis as any).Float16Array as
      | (new (length: number) => { length: number; [n: number]: number })
      | undefined;
    if (F16) {
      // Prefer native Float16Array when available; let ORT infer the type from the TypedArray.
      const f16 = new F16(dataF32.length);
      for (let i = 0; i < dataF32.length; i++) f16[i] = dataF32[i];
      return new ort.Tensor(f16 as any, dims as number[]);
    }
    // Fallback: pack float16 bits into Uint16Array.
    const u16 = float32ToFloat16Bits(dataF32);
    return new ort.Tensor('float16', u16, dims as number[]);
  }
  if (type === 'float32') {
    return new ort.Tensor('float32', dataF32, dims as number[]);
  }
  throw new Error(`Unsupported tensor type: ${type}`);
}

function makeTensorFromFloat16Cpu(type: ort.Tensor.Type, data: Uint16Array | any, dims: readonly number[]) {
  // Use when you *already have* float16 data (from a .f16 file or Float16Array).
  if (type === 'float16') {
    if (isFloat16Array(data)) {
      // Let ORT infer float16 from typed array.
      return new ort.Tensor(data as any, dims as number[]);
    }
    if (data instanceof Uint16Array) {
      // ORT accepts float16 backed by Uint16Array bit patterns.
      return new ort.Tensor('float16', data, dims as number[]);
    }
    throw new Error('Unsupported float16 data container.');
  }
  if (type === 'float32') {
    const f32 = float16CpuToFloat32(data);
    return new ort.Tensor('float32', f32, dims as number[]);
  }
  throw new Error(`Unsupported tensor type: ${type}`);
}

function normalizeTensorType(t?: string): ort.Tensor.Type {
  // onnxruntime-web reports metadata types like 'tensor(float16)'
  if (!t) return 'float32';
  if (t.includes('float16')) return 'float16';
  if (t.includes('float')) return 'float32';
  return 'float32';
}

function canvasToCHW(canvas: HTMLCanvasElement): Float32Array {
  const ctx = must2d(canvas);
  const img = ctx.getImageData(0, 0, W, H);
  const rgba = img.data;
  const chw = new Float32Array(3 * W * H);
  const plane = W * H;
  for (let i = 0; i < plane; i++) {
    chw[i] = rgba[i * 4 + 0] / 255;
    chw[i + plane] = rgba[i * 4 + 1] / 255;
    chw[i + 2 * plane] = rgba[i * 4 + 2] / 255;
  }
  return chw;
}

function renderCHWToCanvas(ctx: CanvasRenderingContext2D, chw: Float32Array, w: number, h: number) {
  const plane = w * h;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < plane; i++) {
    const r = clamp01(chw[i]);
    const g = clamp01(chw[i + plane]);
    const b = clamp01(chw[i + 2 * plane]);
    out[i * 4 + 0] = Math.round(r * 255);
    out[i * 4 + 1] = Math.round(g * 255);
    out[i * 4 + 2] = Math.round(b * 255);
    out[i * 4 + 3] = 255;
  }
  ctx.putImageData(new ImageData(out, w, h), 0, 0);
}

async function loadImageToInputCanvas(file: File) {
  const bmp = await createImageBitmap(file);

  // Center-crop to square then resize to 64x64.
  const side = Math.min(bmp.width, bmp.height);
  const sx = Math.floor((bmp.width - side) / 2);
  const sy = Math.floor((bmp.height - side) / 2);

  const off = document.createElement('canvas');
  off.width = W;
  off.height = H;
  const offCtx = must2d(off);
  offCtx.clearRect(0, 0, W, H);
  offCtx.imageSmoothingEnabled = true;
  offCtx.imageSmoothingQuality = 'high';
  offCtx.drawImage(bmp, sx, sy, side, side, 0, 0, W, H);

  // draw to #in
  inCtx.putImageData(offCtx.getImageData(0, 0, W, H), 0, 0);
}

function sampleLatentRandn(dims: readonly number[]): Float32Array {
  const n = sizeOf(dims);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = randn();
  return out;
}

// Box-Muller
let _spare: number | null = null;
function randn(): number {
  if (_spare !== null) {
    const v = _spare;
    _spare = null;
    return v;
  }
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  const mag = Math.sqrt(-2.0 * Math.log(u));
  const z0 = mag * Math.cos(2.0 * Math.PI * v);
  const z1 = mag * Math.sin(2.0 * Math.PI * v);
  _spare = z1;
  return z0;
}

function tensorToFloat32(t: ort.Tensor): Float32Array {
  if (t.type === 'float32') return t.data as Float32Array;
  if (t.type === 'float16') return float16CpuToFloat32(t.data as any);
  throw new Error(`Unsupported output tensor type: ${t.type}`);
}

async function tensorToFloat32Async(t: ort.Tensor): Promise<Float32Array> {
  // With WebGPU EP, tensors may reside on GPU. `getData()` downloads to CPU.
  const anyT = t as any;
  if (typeof anyT.getData === 'function') {
    const cpuData = (await anyT.getData()) as unknown;
    if (t.type === 'float32') return cpuData as Float32Array;
    if (t.type === 'float16') return float16CpuToFloat32(cpuData as any);
    throw new Error(`Unsupported output tensor type: ${t.type}`);
  }
  // Fallback: if no getData() exists, assume data is already on CPU.
  return tensorToFloat32(t);
}

function isFloat16Array(x: unknown): boolean {
  const F16 = (globalThis as any).Float16Array;
  return typeof F16 !== 'undefined' && x instanceof F16;
}

function float16CpuToFloat32(cpu: any): Float32Array {
  // ORT may expose float16 CPU data as Uint16Array (bit patterns) OR Float16Array (values).
  if (cpu instanceof Float32Array) return cpu;
  if (isFloat16Array(cpu)) {
    const out = new Float32Array(cpu.length);
    for (let i = 0; i < cpu.length; i++) out[i] = cpu[i];
    return out;
  }
  if (cpu instanceof Uint16Array) return float16BitsToFloat32(cpu);
  // Last resort: try to coerce array-like to Float32Array.
  const out = new Float32Array((cpu?.length ?? 0) as number);
  for (let i = 0; i < out.length; i++) out[i] = Number(cpu[i]);
  return out;
}

function tensorStats(x: Float32Array) {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  return { min, max, mean: sum / x.length };
}

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

function float32ToFloat16Bits(src: Float32Array): Uint16Array {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = f32ToF16Bits(src[i]);
  return out;
}

function float16BitsToFloat32(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = f16BitsToF32(src[i]);
  return out;
}

// IEEE754 float16 conversions (well-tested bit conversion with rounding)
function f32ToF16Bits(val: number): number {
  _f32[0] = val;
  const x = _u32[0];

  const sign = (x >>> 16) & 0x8000;
  let exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;

  // NaN/Inf
  if (exp === 0xff) {
    if (mant === 0) return sign | 0x7c00; // inf
    return sign | 0x7c00 | (mant >>> 13) | 1; // nan
  }

  // rebias exponent from float32 (127) to float16 (15)
  exp = exp - 127 + 15;

  // overflow -> inf
  if (exp >= 0x1f) return sign | 0x7c00;

  // underflow -> subnormal/zero
  if (exp <= 0) {
    if (exp < -10) return sign; // too small -> 0
    // subnormal: implicit leading 1
    mant = (mant | 0x800000) >>> (1 - exp);
    // round to nearest
    return sign | ((mant + 0x1000) >>> 13);
  }

  // normal
  let halfMant = (mant + 0x1000) >>> 13; // rounded mantissa (10 bits) with potential carry
  if (halfMant === 0x400) {
    // mantissa overflow => increment exponent
    halfMant = 0;
    exp++;
    if (exp >= 0x1f) return sign | 0x7c00;
  }

  return sign | (exp << 10) | (halfMant & 0x3ff);
}

function f16BitsToF32(h: number): number {
  const sign = (h & 0x8000) << 16;
  let exp = (h >>> 10) & 0x1f;
  let mant = h & 0x03ff;

  let u = 0;
  if (exp === 0) {
    if (mant === 0) {
      u = sign; // zero
    } else {
      // subnormal -> normalize
      exp = 1;
      while ((mant & 0x0400) === 0) {
        mant <<= 1;
        exp--;
      }
      mant &= 0x03ff;
      const exp32 = exp + (127 - 15);
      u = sign | (exp32 << 23) | (mant << 13);
    }
  } else if (exp === 0x1f) {
    // inf/nan
    u = sign | 0x7f800000 | (mant << 13);
  } else {
    const exp32 = exp + (127 - 15);
    u = sign | (exp32 << 23) | (mant << 13);
  }

  _u32[0] = u >>> 0;
  return _f32[0];
}

function clamp01(x: number) {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function sizeOf(dims: readonly number[]) {
  return dims.reduce((a, b) => a * b, 1);
}

function must2d(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Could not get 2D canvas context.');
  return ctx;
}

function mustSession<T>(s: T | null, name: string): T {
  if (!s) throw new Error(`${name} is not ready yet.`);
  return s;
}

function clearCanvas(ctx: CanvasRenderingContext2D, w: number, h: number) {
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, w, h);
}

function drawTestPattern(ctx: CanvasRenderingContext2D, w: number, h: number) {
  // Simple visible pattern so "Round-trip" works immediately even before upload.
  const img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const r = x / (w - 1);
      const g = y / (h - 1);
      const b = ((x ^ y) & 7) / 7;
      img.data[i + 0] = Math.round(r * 255);
      img.data[i + 1] = Math.round(g * 255);
      img.data[i + 2] = Math.round(b * 255);
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function disableButtons(disabled: boolean) {
  elRoundTrip.disabled = disabled;
  elDecodeRandom.disabled = disabled;
  elDecodeZeros.disabled = disabled;
  // This button is also controlled by whether the latent pool is loaded.
  if (disabled) {
    elDecodePokemonLatent.disabled = true;
  } else {
    elDecodePokemonLatent.disabled = !latentPool;
  }
}

async function guarded(label: string, fn: () => Promise<void>) {
  disableButtons(true);
  try {
    await fn();
  } catch (e) {
    logLine('');
    logLine(`[${label} error] ${formatErr(e)}`);
  } finally {
    disableButtons(false);
  }
}

function logLine(s: string) {
  elLog.textContent += s + '\n';
}

function formatErr(e: unknown) {
  if (e instanceof Error) return e.message;
  return String(e);
}


