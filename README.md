## Pokemon-AE (ONNX Autoencoder) — Browser Smoke Test (WebGPU)

This repo contains a **minimal browser smoke test** for a 64×64 Pokémon autoencoder exported to ONNX (encoder + decoder), using `onnxruntime-web` + **WebGPU**.

- **Training / export notebook**: `Jabrils_Pokemon_Autoencoder.ipynb`
- **Browser test UI**: `index.html` + `src/main.ts`

### What this app does

- Lets you upload a PNG/JPG, center-crop + resize to 64×64, and run:
  - **Round-trip**: encode → decode
  - **Decode random latent**: \(z \sim \mathcal{N}(0,1)\)
  - **Decode zeros latent**
- Renders input/output to two `<canvas>` elements.
- Logs timing + shapes + output stats (min/max/mean).

---

## Setup

### Prereqs

- **Node.js** (18+ recommended)
- A **WebGPU-capable browser** (recent Chrome / Edge / Chromium)
  - If WebGPU is unavailable, the page will show an error in the log.

### Install

From repo root:

```bash
npm install
```

This also runs a `postinstall` step that prepares `onnxruntime-web`’s **WebGPU/JSEP runtime assets**:

- `scripts/copy-ort-runtime.mjs` copies required files from `node_modules/onnxruntime-web/dist/`
  into `src/ort/`
- `src/main.ts` references them via `?url` and sets `ort.env.wasm.wasmPaths` appropriately

If you ever change `onnxruntime-web` versions, re-run:

```bash
npm install
```

---

## Models

### Place the ONNX models here

Put your exported files under:

```
public/models/
  pokemon_encoder_fp16.onnx
  pokemon_decoder_fp16.onnx
  pokemon_encoder_fp16.onnx.data
  pokemon_decoder_fp16.onnx.data
```

Why the `pokemon_` prefix?

- The ONNX export embeds the external-data filename (eg. `pokemon_encoder_fp16.onnx.data`) inside the model.
- In the browser, we mount external weights by passing `externalData` when creating sessions.
- **The `path` must exactly match the filename stored in the ONNX**, so keeping the ONNX and `.onnx.data` filenames consistent avoids any mismatch.

---

## Run the smoke test

```bash
npm run dev
```

Open the printed URL (usually `http://localhost:5173`).

Quick test:

- Upload a PNG/JPG
- Click **Round-trip (encode→decode)**
- Try **Decode random latent** and **Decode zeros latent**
- Watch the `<pre id="log">` output for shapes/stats/timing

---

## Notes about the training notebook

`Jabrils_Pokemon_Autoencoder.ipynb` is the notebook used to:

- Train the autoencoder
- Test reconstructions
- Export the encoder/decoder to ONNX (FP16 in your setup)

This repo’s browser smoke test is intended to validate **in-browser inference** before building any visualization (eg. Three.js).


