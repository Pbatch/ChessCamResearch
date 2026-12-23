# LiteRT Per-Op Profile (v5)

Where the CPU time goes in the shipped ChessCam model, `chesscam-mobilenetv4-320-v5-cal-fp16.tflite` (the file in `ChessCam/public/models`, 21.8 MB, 438 compute ops). Each op is profiled on two runtimes:

- **WebAssembly:** LiteRT.js 2.6.0 in headless Chrome 154, the runtime the app uses in the browser. It is loaded the way the app's worker loads it: the threaded build with 4 threads when the page is cross-origin isolated, otherwise the single-threaded JSPI build.
- **Native:** `ai-edge-litert` 2.4.1 in Python (x86 AVX2 XNNPACK), where per-op times are more precise.

## Summary

- **The full model runs 2.5× slower in the browser than natively:** 141 ms on 1 thread and 41 ms on 4 threads, against 57 ms and 16 ms natively.
- **About 84–91% of the time is in `CONV_2D`, `FULLY_CONNECTED` and `DEPTHWISE_CONV_2D`, on either runtime.** XNNPACK already runs these with optimised kernels, so no op stands out as a candidate for a custom kernel.
- **The encoder (with the stem) takes 73–78% in wasm, and three layers inside its UIB blocks take 55–61%:** the 1×1 expand convs (24–26%), the 1×1 project convs (20–22%) and the mid depthwise convs (11–12%). They are the target for channel pruning or a narrower encoder.
- **Depthwise convs are about 5× slower in wasm than natively, against 2.5–2.7× for 1×1 convs and matmuls.** Their share of the frame nearly doubles in the browser, from 8.5% to 15%.
- **The single most expensive op is stage 0's EdgeResidual 3×3 expand conv** (32→128 channels at 80×80), at 7–10% of the frame on either runtime.
- **The decoder takes 18–22% in wasm, about 4–6% per layer.** The K/V projections over the 400 memory tokens are 8–9%. Attention itself (`BATCH_MATMUL` + `SOFTMAX`) is about 3%.
- **Input handling is the only overhead that can be removed without retraining.** RGBA slice, normalize and the stem `PAD` take 3–5% (see [Input handling](#input-handling)).
- **Small glue ops** (reshapes, LayerNorm pieces, adds) take 3–5% on 1 thread but 9% on 4, as they barely speed up with more threads.

## Method

Each compute op is cut out of the flatbuffer into a one-op model, together with the `DEQUANTIZE` of its FP16 weights. The runtime folds that `DEQUANTIZE` at load time, as it does in the full model. Each one-op model is then timed with random inputs on the XNNPACK CPU backend. Both runs used an AMD Ryzen 7 5800H with nothing else using the CPU, at 1 and then 4 threads.

- **Native.** 5 warm-up runs, then the median of 30. Taken whole, the model is timed as the median of 100 runs:

  ```
  uv run --no-project scripts/profile_litert_ops.py MODEL --threads 1 4 --json-dir outputs/profiling
  ```

- **WebAssembly.** 5 warm-up runs, then the median of 5 batches of 10 runs, each batch timed together because the page's clock ticks only every ~5 µs. Taken whole, the model is timed as the median of 5 batches of 20 runs, both before and after the ops (143.7 / 141.4 ms on 1 thread, 42.6 / 40.6 ms on 4); the later figure is reported. The tables are built with `--subtract-floor` (see the check below):

  ```
  uv run --no-project scripts/profile_litert_ops.py MODEL --export-ops outputs/profiling/ops-v5
  node scripts/profile_litert_wasm.mjs MODEL outputs/profiling/ops-v5 --out-dir outputs/profiling
  uv run --no-project scripts/profile_litert_ops.py --subtract-floor \
      --from-json outputs/profiling/chesscam-mobilenetv4-320-v5-cal-fp16-wasm-t{1,4}.json
  ```

  `profile_litert_wasm.mjs` takes LiteRT.js and Playwright from `../ChessCam/node_modules` and uses the system Chrome.

**Sanity check: do the per-op times add up to the full model?**

| Runtime | Full model | Sum of ops | Gap |
| :--- | ---: | ---: | ---: |
| Native, 1 thread | 57.3 ms | 58.8 ms | +3% |
| Native, 4 threads | 16.1 ms | 16.6 ms | +3% |
| wasm, 1 thread | 141.4 ms | 166.6 ms (158.7 ms less the per-call floor) | +12% |
| wasm, 4 threads | 40.6 ms | 56.1 ms (48.0 ms less the per-call floor) | +18% |

- **Native times are close to exact.**
- **In wasm, a lone op pays a fixed cost for each `run()` call** that ops inside the full model don't: the JS call into LiteRT.js, its checks, and creating the output tensor. Even an `ADD` on 64 values takes 18 µs there, against 2–4 µs natively. Each profile's cheapest op time, 18.0 µs on 1 thread and 18.5 µs on 4, is taken off every op, as an upper bound on that cost.
- **The gap that remains is larger for big tensors and with threads,** consistent with each call allocating a new output buffer and waking the thread pool. So wasm shares are approximate, and the absolute per-op times in the wasm tables run high, especially on 4 threads.

**Caveat on hardware:** this is a desktop x86 CPU. The same model takes about 100 ms a frame on a Pixel 7a in the browser (natively, see [Native on the Pixel 7a](#native-on-the-pixel-7a)). The ARM wasm build runs the same kernels, so the wasm shares should carry over roughly, but the absolute times won't.

## WebAssembly (LiteRT.js, as in the browser)

Per-call floor subtracted, as above.

### By Section

| Section | Ops | wasm, 1 thread (ms) | Share | wasm, 4 threads (ms) | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Input normalize (cast, RGBA slice, sub, mul) | 4 | 2.47 | 1.6% | 1.43 | 3.0% |
| Stem conv (pad + 3×3 s2) | 2 | 4.34 | 2.7% | 1.24 | 2.6% |
| Encoder stage 0 (EdgeResidual, 80×80) | 3 | 16.35 | 10.3% | 4.22 | 8.8% |
| Encoder stage 1 (80×80 → 40×40) | 10 | 13.09 | 8.2% | 3.79 | 7.9% |
| Encoder stage 2 (40×40 → 20×20) | 36 | 45.24 | 28.5% | 12.93 | 26.9% |
| Encoder stage 3 (20×20 → 10×10) | 47 | 44.13 | 27.8% | 12.40 | 25.8% |
| Encoder stage 4 (1×1 conv to 960) | 1 | 1.45 | 0.9% | 0.39 | 0.8% |
| Projections + FPN + pos | 7 | 2.49 | 1.6% | 0.86 | 1.8% |
| Decoder layer 0 (self-attention precomputed) | 48 | 6.89 | 4.3% | 2.27 | 4.7% |
| Decoder layer 1 | 83 | 7.46 | 4.7% | 2.77 | 5.8% |
| Decoder layer 2 | 83 | 7.06 | 4.4% | 2.72 | 5.7% |
| Decoder layer 3 | 84 | 7.32 | 4.6% | 2.75 | 5.7% |
| Final norm + heads | 30 | 0.44 | 0.3% | 0.27 | 0.6% |

### By Op Type

| Op type | Ops | wasm, 1 thread (ms) | Share | wasm, 4 threads (ms) | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CONV_2D` | 48 | 98.58 | 62.1% | 26.74 | 55.7% |
| `DEPTHWISE_CONV_2D` | 30 | 24.08 | 15.2% | 7.15 | 14.9% |
| `FULLY_CONNECTED` | 39 | 22.13 | 13.9% | 6.75 | 14.0% |
| `PAD` | 5 | 3.89 | 2.4% | 1.29 | 2.7% |
| `BATCH_MATMUL` | 13 | 3.71 | 2.3% | 1.34 | 2.8% |
| `MUL` | 37 | 1.07 | 0.7% | 0.73 | 1.5% |
| `SOFTMAX` | 8 | 0.98 | 0.6% | 0.41 | 0.8% |
| `ADD` | 67 | 0.88 | 0.6% | 1.00 | 2.1% |
| `SUB` | 13 | 0.81 | 0.5% | 0.37 | 0.8% |
| `SLICE` | 3 | 0.71 | 0.4% | 0.50 | 1.0% |
| `RESHAPE` | 90 | 0.67 | 0.4% | 0.63 | 1.3% |
| `TRANSPOSE` | 27 | 0.60 | 0.4% | 0.49 | 1.0% |
| `CAST` | 1 | 0.19 | 0.1% | 0.18 | 0.4% |
| `MEAN` | 24 | 0.14 | 0.1% | 0.18 | 0.4% |
| `SQUARED_DIFFERENCE` | 12 | 0.12 | 0.1% | 0.16 | 0.3% |

### Encoder by Layer Role

| Role | Ops | wasm, 1 thread (ms) | Share | wasm, 4 threads (ms) | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| UIB expand 1×1 | 21 | 41.93 | 26.4% | 11.47 | 23.9% |
| UIB project 1×1 | 21 | 35.50 | 22.4% | 9.71 | 20.2% |
| UIB mid depthwise | 13 | 19.60 | 12.3% | 5.38 | 11.2% |
| EdgeResidual 3×3 expand (stage 0) | 1 | 13.40 | 8.4% | 3.29 | 6.8% |
| UIB start depthwise | 17 | 4.48 | 2.8% | 1.78 | 3.7% |
| `PAD` (before stride-2 convs) | 5 | 3.89 | 2.4% | 1.29 | 2.7% |
| EdgeResidual project 1×1 | 1 | 2.26 | 1.4% | 0.66 | 1.4% |
| Stem 3×3 conv | 1 | 1.68 | 1.1% | 0.49 | 1.0% |
| Final 1×1 conv (stage 4) | 1 | 1.45 | 0.9% | 0.39 | 0.8% |
| Other (residual adds) | 18 | 0.43 | 0.3% | 0.52 | 1.1% |

### Decoder by Role

| Role | Ops | wasm, 1 thread (ms) | Share | wasm, 4 threads (ms) | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `FULLY_CONNECTED` on the 400 memory tokens (K/V projections) | 8 | 13.47 | 8.5% | 3.69 | 7.7% |
| `FULLY_CONNECTED` on the 64 queries (Q, out-proj, FFN) | 27 | 8.39 | 5.3% | 2.93 | 6.1% |
| Attention (`BATCH_MATMUL` + `SOFTMAX`) | 20 | 4.69 | 3.0% | 1.74 | 3.6% |
| LayerNorm (decomposed into mean, sub, rsqrt, …) | 175 | 1.06 | 0.7% | 1.12 | 2.3% |
| `RESHAPE` / `TRANSPOSE` | 55 | 0.96 | 0.6% | 0.85 | 1.8% |
| Other | 13 | 0.18 | 0.1% | 0.20 | 0.4% |

### Most Expensive Single Ops

| Op index | Op | Section | Role | Output | wasm, 1 thread (ms) | wasm, 4 threads (ms) |
| ---: | :--- | :--- | :--- | :--- | ---: | ---: |
| 9 | `CONV_2D` | Encoder stage 0 | EdgeResidual 3×3 expand | 80×80×128 | 13.40 | 3.29 |
| 97 | `CONV_2D` | Encoder stage 3 | UIB expand 1×1 | 20×20×960 | 3.73 | 0.93 |
| 15 | `CONV_2D` | Encoder stage 1 | UIB expand 1×1 | 80×80×192 | 3.60 | 0.96 |
| 33 | `CONV_2D` | Encoder stage 2 | UIB expand 1×1 | 40×40×480 | 3.55 | 0.97 |
| 18 | `DEPTHWISE_CONV_2D` | Encoder stage 1 | UIB mid depthwise | 40×40×192 | 3.36 | 0.85 |
| 191 | `FULLY_CONNECTED` | Decoder layer 0 | K/V over memory tokens | 400×512 | 3.03 | 0.78 |
| 62 | `DEPTHWISE_CONV_2D` | Encoder stage 2 | UIB mid depthwise | 20×20×640 | 2.88 | 0.73 |
| 4 | `PAD` | Stem conv | Pad input before stem | 322×322×3 | 2.66 | 0.75 |
| 42, 51, 60, 69, 78, 90 | `CONV_2D` | Encoder stage 2 | UIB expand 1×1 (each) | 20×20×640 | 2.36–2.54 | 0.65–0.75 |
| 92 | `CONV_2D` | Encoder stage 2 | UIB project 1×1 | 20×20×160 | 2.48 | 0.65 |

## WebAssembly vs Native

Time per op type summed over the graph, wasm with the per-call floor subtracted.

| Op type | Native 1 thread (ms) | wasm 1 thread (ms) | Slowdown | Native 4 threads (ms) | wasm 4 threads (ms) | Slowdown |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CONV_2D` | 38.27 | 98.58 | 2.6× | 10.06 | 26.74 | 2.7× |
| `DEPTHWISE_CONV_2D` | 4.98 | 24.08 | **4.8×** | 1.36 | 7.15 | **5.3×** |
| `FULLY_CONNECTED` | 8.82 | 22.13 | 2.5× | 2.51 | 6.75 | 2.7× |
| `BATCH_MATMUL` | 1.43 | 3.71 | 2.6× | 0.43 | 1.34 | 3.1× |
| `SOFTMAX` | 0.45 | 0.98 | 2.2× | 0.15 | 0.41 | 2.7× |
| `PAD` | 2.06 | 3.89 | 1.9× | 0.60 | 1.29 | 2.1× |
| All other ops | 2.79 | 5.37 | 1.9× | 1.49 | 4.36 | 2.9× |
| **Full model** | 57.3 | 141.4 | **2.5×** | 16.1 | 40.6 | **2.5×** |

Depthwise convs fall furthest behind in wasm, and both kinds slow down by about the same amount: the mid depthwise convs 4.7–5.0×, the start depthwise convs 5.6–6.2×. Being memory-bound rather than compute-bound, they presumably gain the least from native code's wider SIMD and better memory handling.

## Native (ai-edge-litert)

### By Section

| Section | Ops | 1 thread (ms) | Share | 4 threads (ms) | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Input normalize (cast, RGBA slice, sub, mul) | 4 | 1.37 | 2.3% | 0.37 | 2.2% |
| Stem conv (pad + 3×3 s2) | 2 | 1.89 | 3.2% | 0.52 | 3.1% |
| Encoder stage 0 (EdgeResidual, 80×80) | 3 | 6.92 | 11.8% | 1.73 | 10.4% |
| Encoder stage 1 (80×80 → 40×40) | 10 | 4.10 | 7.0% | 1.05 | 6.3% |
| Encoder stage 2 (40×40 → 20×20) | 36 | 16.12 | 27.4% | 4.28 | 25.8% |
| Encoder stage 3 (20×20 → 10×10) | 47 | 14.95 | 25.4% | 4.14 | 25.0% |
| Encoder stage 4 (1×1 conv to 960) | 1 | 0.57 | 1.0% | 0.15 | 0.9% |
| Projections + FPN + pos | 7 | 1.02 | 1.7% | 0.28 | 1.7% |
| Decoder layer 0 (self-attention precomputed) | 48 | 2.75 | 4.7% | 0.84 | 5.1% |
| Decoder layer 1 | 83 | 2.95 | 5.0% | 1.03 | 6.2% |
| Decoder layer 2 | 83 | 2.96 | 5.0% | 1.01 | 6.1% |
| Decoder layer 3 | 84 | 3.00 | 5.1% | 1.04 | 6.3% |
| Final norm + heads | 30 | 0.20 | 0.3% | 0.13 | 0.8% |

### By Op Type

Op types under 0.1% of the time at both thread counts are left out.

| Op type | Ops | 1 thread (ms) | Share | 4 threads (ms) | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CONV_2D` | 48 | 38.27 | 65.1% | 10.06 | 60.6% |
| `FULLY_CONNECTED` | 39 | 8.82 | 15.0% | 2.51 | 15.1% |
| `DEPTHWISE_CONV_2D` | 30 | 4.98 | 8.5% | 1.36 | 8.2% |
| `PAD` | 5 | 2.06 | 3.5% | 0.60 | 3.6% |
| `BATCH_MATMUL` | 13 | 1.43 | 2.4% | 0.43 | 2.6% |
| `MUL` | 37 | 0.60 | 1.0% | 0.25 | 1.5% |
| `SOFTMAX` | 8 | 0.45 | 0.8% | 0.15 | 0.9% |
| `SUB` | 13 | 0.44 | 0.8% | 0.14 | 0.8% |
| `SLICE` | 3 | 0.44 | 0.8% | 0.11 | 0.6% |
| `RESHAPE` | 90 | 0.39 | 0.7% | 0.32 | 1.9% |
| `ADD` | 67 | 0.38 | 0.7% | 0.27 | 1.6% |
| `TRANSPOSE` | 27 | 0.28 | 0.5% | 0.17 | 1.0% |
| `MEAN` | 24 | 0.08 | 0.1% | 0.09 | 0.5% |
| `SQUARED_DIFFERENCE` | 12 | 0.05 | 0.1% | 0.04 | 0.3% |
| `CAST` | 1 | 0.04 | 0.1% | 0.04 | 0.2% |
| `RSQRT` | 12 | 0.03 | 0.0% | 0.03 | 0.2% |
| `SUM` | 2 | 0.02 | 0.0% | 0.01 | 0.1% |
| `RESIZE_NEAREST_NEIGHBOR` | 1 | 0.01 | 0.0% | 0.01 | 0.1% |

### Encoder by Layer Role

| Role | Ops | 1 thread (ms) | Share | 4 threads (ms) | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| UIB expand 1×1 | 21 | 15.93 | 27.1% | 4.17 | 25.1% |
| UIB project 1×1 | 21 | 13.71 | 23.3% | 3.72 | 22.4% |
| EdgeResidual 3×3 expand (stage 0) | 1 | 5.63 | 9.6% | 1.40 | 8.4% |
| UIB mid depthwise | 13 | 4.18 | 7.1% | 1.08 | 6.5% |
| `PAD` (before stride-2 convs) | 5 | 2.06 | 3.5% | 0.60 | 3.6% |
| EdgeResidual project 1×1 | 1 | 0.91 | 1.5% | 0.23 | 1.4% |
| UIB start depthwise | 17 | 0.81 | 1.4% | 0.29 | 1.7% |
| Stem 3×3 conv | 1 | 0.59 | 1.0% | 0.16 | 0.9% |
| Final 1×1 conv (stage 4) | 1 | 0.57 | 1.0% | 0.15 | 0.9% |
| Other (residual adds) | 18 | 0.18 | 0.3% | 0.09 | 0.6% |

### Decoder by Role

| Role | Ops | 1 thread (ms) | Share | 4 threads (ms) | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `FULLY_CONNECTED` on the 400 memory tokens (K/V projections) | 8 | 5.31 | 9.0% | 1.37 | 8.2% |
| `FULLY_CONNECTED` on the 64 queries (Q, out-proj, FFN) | 27 | 3.39 | 5.8% | 1.08 | 6.5% |
| Attention (`BATCH_MATMUL` + `SOFTMAX`) | 20 | 1.88 | 3.2% | 0.57 | 3.4% |
| LayerNorm (decomposed into mean, sub, rsqrt, …) | 175 | 0.54 | 0.9% | 0.55 | 3.3% |
| `RESHAPE` / `TRANSPOSE` | 55 | 0.48 | 0.8% | 0.30 | 1.8% |
| Other | 13 | 0.07 | 0.1% | 0.06 | 0.3% |

### Most Expensive Single Ops

| Op index | Op | Section | Role | Output | 1 thread (ms) | 4 threads (ms) |
| ---: | :--- | :--- | :--- | :--- | ---: | ---: |
| 9 | `CONV_2D` | Encoder stage 0 | EdgeResidual 3×3 expand | 80×80×128 | 5.63 | 1.40 |
| 97 | `CONV_2D` | Encoder stage 3 | UIB expand 1×1 | 20×20×960 | 1.39 | 0.35 |
| 33 | `CONV_2D` | Encoder stage 2 | UIB expand 1×1 | 40×40×480 | 1.35 | 0.34 |
| 15 | `CONV_2D` | Encoder stage 1 | UIB expand 1×1 | 80×80×192 | 1.34 | 0.33 |
| 4 | `PAD` | Stem conv | Pad input before stem | 322×322×3 | 1.31 | 0.36 |
| 191 | `FULLY_CONNECTED` | Decoder layer 0 | K/V over memory tokens | 400×512 | 1.17 | 0.30 |
| 42, 51, 60, 69, 78, 90 | `CONV_2D` | Encoder stage 2 | UIB expand 1×1 (each) | 20×20×640 | 0.92–0.93 | 0.23–0.24 |
| 46, 73, 80 | `CONV_2D` | Encoder stage 2 | UIB project 1×1 (each) | 20×20×160 | 0.92 | 0.24–0.29 |

## Implications

### Custom kernels

There is nothing for a custom kernel to win. The time is in standard convolutions and matmuls that XNNPACK already handles well. The only fused composite LiteRT offers, attention, would act on about 3% of the frame. The decomposed LayerNorm is the one spot with many small ops (175 of them), but it costs only 0.7–2.3% in wasm.

The depthwise convs are the one place where wasm falls well behind native, but the kernels are still XNNPACK's. A custom op would mean maintaining a fork of the LiteRT.js runtime to compete with XNNPACK's own wasm kernels, for at most the 15% of the frame those convs take.

### Input handling

The input path is `CAST` → `SLICE` (RGBA to RGB) → `SUB` → `MUL` → `PAD` (320 to 322) → stem conv. All but the conv are memory-bound passes over a full-resolution image, totalling 5.1 ms on 1 thread in wasm (3.2%) and 2.7 ms natively (4.6%).

- **Folding the normalization into the stem conv's weights** (`SUB` and `MUL`), and **the alpha slice** (as a zero-weighted fourth input channel), would leave `CAST` → `PAD` → conv. That would save about 2.3 ms (1.4%) on 1 thread in wasm without retraining.
- **One caveat about the border.** The padding is currently zeros *after* normalization. After folding, it would be zeros in raw pixel space, which corresponds to a different value after normalization. To stay exact, the pad would have to use the mean pixel (`PADV2`); otherwise a regression check against the current model would be needed.

### Encoder

Stages 2 and 3 are 53–56% of the frame in wasm.

- **Pruning UIB expansion channels** shrinks the expand, mid-depthwise and project convs together. That is 61% of the frame on 1 thread in wasm (55% on 4). An earlier test with Torch-Pruning measured **-17% latency at 25% pruning and -31% at 50%** (native), but the pruned models need distillation fine-tuning to recover accuracy. In the browser the savings should be a little larger, as the mid depthwise convs weigh more there.
- **The stage 0 EdgeResidual conv** is about 236M MACs, roughly 11% of the model's 2.15 GMAC. It would be a narrowing target, though it sits close to the image, where pruning tends to cost more accuracy.

### Decoder

Each decoder layer costs about 4–6%, so going from 4 layers to 3 (comboA in [litert_ab_study.md](litert_ab_study.md)) saves about that much. Each layer's K/V projection over the 400 memory tokens is its largest piece, at about 2% per layer.

### Threads

From 1 to 4 threads the whole model speeds up 3.5× in wasm (3.6× natively), but reshape, add and LayerNorm ops barely speed up, so their share roughly doubles. The app already caps the browser at 4 threads; on a Pixel 7a, 8 threads were slower than 4.

## Pruned Model in the Browser (slim-drop7)

`slim-drop7-dinov3b`: v5 with 7 stage-3 encoder blocks skipped (3.3–3.6, 3.8–3.10) and distilled from the DINOv3-B teacher, the model scored with TensorRT in the image and video benchmarks. It was exported to the app's format, with the same three outputs as the shipped file (15.3 MB vs 21.8 MB). An export of v5 by the same script matched the shipped file exactly on 600 VAL images.

Whole-model latency on LiteRT.js wasm, two separate runs. Models alternate within each run (20 rounds of 10 runs per model), and the median is reported:

| Model | 1 thread, run 1 | 1 thread, run 2 | 4 threads, run 1 | 4 threads, run 2 |
| :--- | ---: | ---: | ---: | ---: |
| v5 (shipped) | 157.8 ms | 146.0 ms | 42.0 ms | 41.5 ms |
| v5, re-exported (control) | 157.8 ms (0.0%) | — | 41.7 ms (−0.6%) | — |
| slim-drop7 | 133.0 ms (**−15.7%**) | 126.1 ms (**−13.6%**) | 35.7 ms (**−14.9%**) | 35.1 ms (**−15.5%**) |

- **The pruned model is about 15% faster in the browser**, about the same as natively (−14%, measured when it was exported).
- **That matches the profile above.** In v5's wasm profile, the skipped blocks take 13.3–13.6% of the frame.
- **Absolute 1-thread times differ by about 10% between runs,** while the gap between the models holds, so compare models within one run.

```
node scripts/profile_litert_wasm.mjs --bench BASELINE.tflite OTHER.tflite [...]
```

## 3×3 Depthwise Kernels in the Browser (speed only)

The 5×5 depthwise convs take 11.5% of the frame in wasm, at 2.0 GMAC/s against 3.2 GMAC/s for 3×3 ones; on the same 20×20×640 shape a 5×5 op takes 2.88 ms and a 3×3 op 0.72 ms. To measure what 3×3 kernels would save, v5 and slim-drop7 were exported with every 5×5 depthwise conv shrunk to 3×3 (13 convs in v5, 10 in slim-drop7). The 3×3 kernels are the centres of the trained 5×5 ones, with padding 1 instead of 2, so all shapes are unchanged. **These exports are for timing only:** their accuracy is unknown until they are fine-tuned.

Whole-model latency on LiteRT.js wasm, all four models alternating in one run, two runs:

| Model | 1 thread, run 1 | 1 thread, run 2 | 4 threads, run 1 | 4 threads, run 2 |
| :--- | ---: | ---: | ---: | ---: |
| v5 (shipped) | 155.3 ms | 155.5 ms | 42.9 ms | 43.0 ms |
| v5, 3×3 depthwise | 142.4 ms (−8.3%) | 140.7 ms (−9.5%) | 39.0 ms (−9.1%) | 39.3 ms (−8.6%) |
| slim-drop7 | 134.4 ms (−13.4%) | 132.6 ms (−14.7%) | 36.3 ms (−15.5%) | 35.9 ms (−16.5%) |
| slim-drop7, 3×3 depthwise | 123.4 ms (**−20.5%**) | 121.0 ms (**−22.2%**) | 33.5 ms (**−21.9%**) | 33.6 ms (**−21.9%**) |

- **3×3 kernels save 8–9.5% on v5**, as the profile predicted (5×5 ops at 11.5% of the frame, running about 4× faster as 3×3).
- **On slim-drop7 they save a further 6–9%**, less than on v5 because its skipped blocks already removed 3 of the 5×5 convs.
- **Together the two changes make the model about 21% faster than v5**, provided fine-tuning recovers accuracy with the smaller kernels.

**Fine-tuning result: rejected.** slim-drop7 with 3×3 kernels was fine-tuned on Modal (3 epochs, the slim-drop7 recipe, from slim-drop7's weights). It came within 0.3 points of slim-drop7's board accuracy on VAL, but the image benchmark (TensorRT FP16, as for v5's card numbers) shows a real loss on the test splits. Static photos land at 66.8% of boards, level with v5's 66.6% but below slim-drop7's 69.1%. Video frames drop to 69.5%, against 71.4% for v5 and 72.7% for slim-drop7, with large drops on Anna Cramling (−6.0 points vs v5), ChessCam (−2.5) and ChessFlow (−2.3). The 8% speedup is not worth that loss.

## Native on the Pixel 7a

How much faster would the model run in a native Android app than in the browser, where it takes about 100 ms a frame on a Pixel 7a (LiteRT.js wasm, 4 threads)? Whole-model latency with LiteRT 2.5.0's `CompiledModel` C API, from the Android libraries on Google's Maven (`com.google.ai.edge.litert:litert` and `litert-gpu`), with XNNPACK on the CPU or the OpenCL accelerator on the GPU (Mali-G710). Inputs are random, so this times the model only, and the outputs are checked only for summing to 64. Each time is the median of 100 runs (v5, and v6 FP16 on 1 thread) or 20 runs (the rest), after warm-up, with the first output read back to the host on every run. The benchmark ran from `adb shell` rather than from an app.

| Model | CPU, 1 thread | CPU, 4 threads | GPU, FP16 | GPU, FP32 |
| :--- | ---: | ---: | ---: | ---: |
| v5 FP16 (shipped) | 92 ms | 45–53 ms | 18 ms | 32 ms |
| v6 FP16 | 65 ms | 31 ms | 18 ms | — |
| v6 static INT8 | **21 ms** | **13 ms** | fails to compile | — |

- **Static INT8 on the CPU is the fastest option: 13 ms on 4 threads, about 8× the browser.** On 1 thread it is 3× faster than v6 FP16 and as fast as the GPU. The x86 measurement in [QUANTIZATION.md](QUANTIZATION.md) (−6% natively) understated it, as the phone's CPU has int8 dot-product instructions.
- **On the CPU, the FP16 models run 2–3× faster natively than in the browser** (v5: 45–53 ms against about 100 ms on 4 threads), similar to the 2.5× measured on x86 above.
- **The GPU runs the whole FP16 graph** (no nodes fall back to the CPU) at 18 ms, about 5.5× the browser. Compiling it takes 1.3–1.5 s at load, and occasional runs take 100–300 ms. FP32 precision is 1.7× slower than FP16.
- **The INT8 model doesn't compile for the GPU** (`LiteRtCreateCompiledModel` returns a runtime failure). It is a CPU model.
- **The app caps live detection at 4 fps**, so the gain is mostly battery and heat rather than frame rate: at 4 fps, INT8 on 1 thread keeps the CPU busy about 8% of the time, against about 40% in the browser. It would also keep up with upload mode at 4× playback (16 fps).

**Not measured:** the camera frame conversion, heat over a full game, accuracy (the INT8 model's is in [QUANTIZATION.md](QUANTIZATION.md#residual-stream-equalization)), and v6 in the browser.

**Tooling.** Google's prebuilt `android_aarch64_benchmark_model` (the TensorFlow nightly bucket) is stale (NDK r25b): its XNNPACK fails to prepare these models' `DEPTHWISE_CONV_2D` nodes. LiteRT's GitHub releases ship no Android benchmark binary. The benchmark, [scripts/android/litert_bench.c](../scripts/android/litert_bench.c), is a small C program against LiteRT's C headers (`litert_cc_sdk.zip` from the release) and `libLiteRt.so`, built with NDK r28c. It sets CPU and GPU options as TOML payloads through `LiteRtCreateOpaqueOptions` (`xnnpack`: `num_threads`; `gpu_options`: `precision`), which avoids building the SDK's Abseil dependency. The GPU accelerator, `libLiteRtClGlAccelerator.so`, is found through `LD_LIBRARY_PATH`.

```
ANDROID_NDK=~/android/android-ndk-r28c scripts/android/build.sh
scripts/android/run.sh MODEL.tflite cpu|gpu [threads] [runs] [warmup] [fp16|fp32]
```
