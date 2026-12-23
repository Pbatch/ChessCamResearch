# LiteRT Architecture & Export A/B Study

Empirical evaluation of export, quantization, and architectural changes to the deployed ChessQueries LiteRT model (`mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k` at 320×320 + 64-query transformer decoder, `models/chessq-mnv4-conv-m-320-v3-fp32.safetensors`).

## Summary of Significant Findings

| Change | Retrain? | File Size | LiteRT CPU Latency (1T / 8T) | Accuracy Impact | Verdict |
| :--- | :---: | ---: | ---: | :--- | :--- |
| **Weight-only INT8 (`full_weight_only_recipe`)** | No | **23.91 → 13.09 MB (-45%)** | Neutral (130.9 vs 136.2 ms / 26.9 vs 26.1 ms) | **Lossless** on ChessQ Test (16/50, 94.38% vs 94.31%) | **Adopt immediately** |
| **Dynamic INT8 (`full_dynamic_recipe`)** | No | 23.91 → 13.02 MB (-46%) | **2.5–3× slower** on XNNPACK (76.5 vs 26.1 ms @ 8T) | **Degrades** ChessQ Test (93.75% vs 94.31%, max Δp 0.56) | **Avoid** |
| **FPN fusion (`s32` 2× upsample + `s16`, 400 tokens)** | Yes | 23.73 → 23.63 MB | **-7.1% @ 1T** (124.6 vs 134.1 ms), -2.9% MACs | **+0.78%** ChessReD val exact boards (85.77% vs 84.99%) | **Adopt in next train** |
| **Half-FFN (`ff_dim = 2×dim = 512`)** | Yes | 23.73 → 21.62 MB (-9%) | **-4.8% @ 1T / -5.6% @ 8T** | **+0.59%** ChessReD val exact boards (85.58% vs 84.99%) | **Adopt in next train** |
| **Combo A (`FPN + dim=256 + 3 layers + ff=512`)** | Yes | **19.90 MB FP16 / 10.86 MB WO-INT8** | **-10.8% @ 1T / -11.0% @ 8T** (-10.3% MACs) | **Tied** on ChessReD val (84.85% vs 84.99%) | **Recommended v4 arch** |
| **Too small: 2 layers or `dim=192, ff=384`** | Yes | 16.9–19.4 MB FP16 (9.2–9.7 MB WO-INT8) | -12% to -20% @ 1T | **-1.4% to -1.5%** ChessReD val exact boards | **Skip (accuracy cliff)** |
| **NHWC normalize + zero-copy `encode_cnn` flatten** | No | 23.90 MB | Within noise (-4 `TRANSPOSE` ops: 31 → 27) | Bit-for-bit identical | Optional cleanup |
| **Fused decoder attention (`odml.scaled_dot_product_attention`)** | No | 23.88 MB | Neutral on CPU (-20 `TRANSPOSE`, -10 `BATCH_MATMUL`) | Bit-for-bit identical | **Useful for WebGPU**, free on CPU |
| **Static INT8 + residual-stream equalization (`export_litert.py --int8`)** | No | 21.8 → 12.0 MB (-45%) | **-24.5% wasm 1T / -25.7% wasm 4T** (v5); -6% / -13% native | ChessQ Test boards unchanged (28/100), squares -0.5% | **Candidate**: needs the position head and a phone check ([QUANTIZATION.md](QUANTIZATION.md#residual-stream-equalization)) |

### Current Parameter Breakdown (`v3` baseline)
- **Encoder (`mobilenetv4_conv_medium`, strides 16 & 32)**: `7.20M` (61.4%)
- **Memory projections (`160→256`, `960→256`) + `level_emb`**: `0.29M` (2.5%)
- **Decoder (`4 layers, dim=256, nheads=8, ff_dim=1024`) + 64 queries**: `4.23M` (36.1%)
- **Final `LayerNorm` + 13-class head**: `0.004M` (<0.1%)
- **Total**: `11.73M` params (`2.278 GMAC` per 320×320 frame, `23.91 MB` FP16 `.tflite`).

---

## Experiment 1: Export, Quantization, and Graph Cleanups (Trained `v3` Weights)

All variants below were exported from the exact same trained checkpoint (`models/chessq-mnv4-conv-m-320-v3-fp32.safetensors`, `litert-torch==0.9.4`, `ai_edge_litert` XNNPACK CPU delegate on AMD Ryzen 7 5800H). Accuracy is measured on all 50 cropped photos of `joelseytre/chessq-test` (PyTorch FP32 reference: **16/50 exact boards, 94.31% square accuracy**). Latency is median ms over 20 round-robin interleaved rounds (alternating forward/reverse order to eliminate thermal drift).

| Variant | Size (MB) | 1T (ms) | 4T (ms) | 8T (ms) | ChessQ Exact | ChessQ Sq Acc | Max \|Δp\| vs FP32 | Total Ops | `TRANSPOSE` | `BATCH_MATMUL` | `COMPOSITE` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_baseline_fp16` (current `export_litert.py`) | 23.91 | 136.19 | 58.47 | 26.09 | 16/50 | 94.31% | 0.0074 | 547 | 31 | 13 | 0 |
| `02_clean_nhwc_fp16` (NHWC norm + zero-copy flatten) | 23.90 | 133.33 | 66.53 | 26.70 | 16/50 | 94.31% | 0.0074 | 543 | 27 | 13 | 0 |
| `03_clean_nhwc_fp32` (no quantization) | 46.56 | 133.03 | 62.23 | 26.06 | 16/50 | 94.31% | 0.00001 | 428 | 27 | 13 | 0 |
| `04_clean_dynamic_int8` (`full_dynamic_recipe`) | 13.02 | 170.38 | 143.26 | 76.51 | 16/50 | **93.75%** | **0.5555** | 428 | 27 | 13 | 0 |
| **`05_clean_weight_only_int8` (`full_weight_only_recipe`)** | **13.09** | **130.88** | 67.66 | 26.86 | **16/50** | **94.38%** | 0.1295 | 543 | 27 | 13 | 0 |
| `06_fused_dec5_fp16` (5 decoder attns fused + centroids) | 23.88 | 129.93 | 73.02 | 26.04 | 16/50 | 94.31% | 0.0074 | 513 | **7** | **3** | 5 |
| `07_fused_dec6_nocentroids_fp16` (all 6 fused, no centroids) | 23.87 | 136.91 | 65.75 | 24.75 | 16/50 | 94.31% | 0.0074 | 500 | **3** | **1** | 6 |
| `08_nocentroids_fp16` (unfused, no centroids) | 23.89 | 130.47 | 61.64 | 27.46 | 16/50 | 94.31% | 0.0074 | 536 | 27 | 13 | 0 |

### Key Takeaways (Experiment 1)
1. **`full_weight_only_recipe()` is a drop-in upgrade over `full_fp16_recipe()`**: It cuts the `.tflite` download from **23.91 MB → 13.09 MB (-45.3%)** with zero accuracy loss (94.38% vs 94.31% on ChessQ Test) and identical CPU latency.
2. **Do not use `full_dynamic_recipe()`**: Dynamic per-tensor activation quantization hurts both accuracy (`-0.56%` squares, `max |Δp| = 0.56`) and CPU throughput (`2.5–3×` slower on multi-threaded XNNPACK).
3. **FP16 gives no CPU compute speedup over FP32**: `02_clean_nhwc_fp16` and `03_clean_nhwc_fp32` run at identical speeds (~133 ms @ 1T, ~26 ms @ 8T), confirming XNNPACK dequantizes weights to FP32 on CPU.
4. **Fused decoder attention (`odml.scaled_dot_product_attention`) works cleanly on MobileNetV4**: Because MobileNetV4 uses 0 of the 7 WebGPU `MAX_FUSED_ATTENTION` slots, fusing decoder layers 1–3 self-attention and layers 1–2 cross-attention (5 composites; or all 6 if `position_head` replaces centroids) eliminates 20–24 `TRANSPOSE` ops and 10–12 `BATCH_MATMUL` ops without hurting CPU latency.

---

## Experiment 2: Decoder Slimming & FPN Fusion

### LiteRT Size, MACs, and Interleaved CPU Latency

Each architectural variant was exported to LiteRT with distinct per-layer weights (see Methodology note below) and benchmarked in the same round-robin interleaved pass.

| Architecture | Total Params | Dec Params | GMAC | FP16 (MB) | WO-INT8 (MB) | 1T FP16 (ms) | 4T FP16 (ms) | 8T FP16 (ms) | Δ 1T vs Base |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` (`d=256, L=4, ff=1024, 500t`) | 11.73M | 4.23M | 2.278 | 23.73 | 12.92 | 134.07 | 64.73 | 25.71 | — |
| `fpn` (`d=256, L=4, ff=1024, 400t`) | 11.73M | 4.23M | 2.212 | 23.63 | — | 124.61 | 64.28 | 27.15 | **-7.1%** |
| `halfffn` (`d=256, L=4, ff=512, 500t`) | 10.68M | 3.18M | 2.211 | 21.62 | — | 127.65 | 67.00 | 24.27 | **-4.8%** |
| `shallow3` (`d=256, L=3, ff=1024, 500t`) | 10.68M | 3.18M | 2.144 | 21.58 | — | 123.50 | 57.89 | 26.00 | **-7.9%** |
| `shallow2` (`d=256, L=2, ff=1024, 500t`) | 9.62M | 2.13M | 2.010 | 19.43 | — | 117.56 | 58.34 | 24.17 | **-12.3%** |
| `narrow` (`d=192, L=4, ff=768, 500t`) | 9.81M | 2.39M | 2.036 | 19.98 | — | 115.88 | 53.92 | 25.26 | **-13.6%** |
| **`comboA` (`FPN + d=256 + L=3 + ff=512`)** | **9.89M** | **2.39M** | **2.043** | **19.90** | **10.86** | **119.54** | **58.19** | **22.89** | **-10.8%** |
| `comboB` (`FPN + d=192 + L=3 + ff=384`) | 8.77M | 1.35M | 1.901 | 17.79 | 9.72 | 108.70 | 56.66 | 23.47 | **-18.9%** |
| `comboC` (`FPN + d=192 + L=2 + ff=384`) | 8.33M | 0.91M | 1.842 | 16.86 | 9.21 | 107.07 | 49.91 | 20.48 | **-20.1%** |

*(Weight-only INT8 latency for `comboA`/`comboB`/`comboC` matched FP16 within ±2–5% across 1T/4T/8T, e.g. `comboB` 4T: 52.75 ms WO-INT8 vs 56.66 ms FP16.)*

### Controlled Accuracy Ablation (Frozen `v3` Encoder on ChessReD)

To isolate decoder capacity without running 6 full multi-dataset trainings, stride-16 and stride-32 feature maps from the frozen `v3` MobileNetV4-Conv-M encoder were pre-extracted on ChessReD (`train=6,479`, `val=2,192`) and ChessQ Test (`50` crops). Each decoder + `memory_proj` + `head` variant was trained from scratch for 25 epochs (seed 42, AdamW `lr=3e-4`, 2-epoch warmup + cosine decay, CE + logit KL `T=2.0` from `v3`).

| Architecture | Head Params | ChessReD Val Exact | ChessReD Val Sq Acc | Δ Exact vs Base | ChessQ Test Sq Acc (OOD) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` (`d=256, L=4, ff=1024, 500t`) | 4.53M | 84.99% | 99.705% | — | 87.28% |
| **`fpn` (`d=256, L=4, ff=1024, 400t`)** | 4.53M | **85.77%** | **99.724%** | **+0.78%** | 87.03% |
| **`halfffn` (`d=256, L=4, ff=512, 500t`)** | 3.48M | **85.58%** | **99.713%** | **+0.59%** | 86.78% |
| **`comboA` (`FPN + d=256 + L=3 + ff=512`)** | **2.68M (-41%)** | **84.85%** | **99.699%** | **-0.14%** | 86.97% |
| `shallow2` (`d=256, L=2, ff=1024, 500t`) | 2.42M | 83.58% | 99.673% | **-1.41%** | 85.75% |
| `comboB` (`FPN + d=192 + L=3 + ff=384`) | 1.57M | 83.49% | 99.672% | **-1.50%** | 86.88% |

### Key Takeaways (Experiment 2)
1. **FPN fusion (`s32` 2× nearest-upsample + `s16`) is a clear win**: Dropping memory tokens from 500 → 400 reduced 1T latency by **7.1%**, eliminated `level_emb`, aligned directly with the 20×20 attention-distillation grid, and *improved* ChessReD exact-board accuracy by **+0.78%**.
2. **Half-FFN (`ff_dim = 2×dim = 512`) is a free win**: Cutting decoder FFN width in half saved 1.05M parameters (-25% decoder weights) and ~5% latency while improving ChessReD exact-board accuracy by **+0.59%**.
3. **`comboA` (`FPN + dim=256 + 3 layers + ff_dim=512`) hits the Pareto sweet spot**: Cuts decoder parameters by **43.5%**, MACs by **10.3%**, CPU latency by **~11%** across 1T/4T/8T, and `.tflite` size to **10.86 MB** with weight-only INT8 (a **54.6% size reduction** vs. the current 23.91 MB FP16 release) while matching baseline accuracy (`-0.14%` exact boards).
4. **Do not shrink below 3 layers or `dim=256`**: Both `shallow2` (2 layers) and `comboB` (`dim=192, ff=384`) cross an accuracy cliff of **-1.4% to -1.5% exact boards**.

---

## Experiment 3: Full Static INT8 (Trained `v5` Weights)

Moved to [QUANTIZATION.md](QUANTIZATION.md#residual-stream-equalization): the PT2E static INT8 export with residual-stream equalization (`uv run --project export python export/export_litert.py CKPT OUT --int8 CALIBRATION`), its accuracy against the shipped file and AI Edge Quantizer's `enc_wo`, and its latency.

---

## Methodology & Caveats

- **Interleaved latency benchmarking**: Laptop CPUs throttle over back-to-back exports; all latency figures above come from a single round-robin pass over all 21 `.tflite` models (20 alternating rounds per thread count) with no concurrent workloads.
- **Flatbuffer weight deduplication pitfall**: `QueryDecoder` initializes layers with `copy.deepcopy(layer)`. When benchmarking *untrained* architectural variants in LiteRT, identical layer weights are deduplicated by the flatbuffer serializer (artificially shrinking 4-layer models from 23.7 MB to 18.1 MB and keeping weights hot in L2 cache). All Group B exports perturbed each layer independently before conversion to avoid this artifact.
- **Frozen-encoder ablation caveat**: Experiment 2's accuracy numbers measure decoder capacity on a frozen `v3` encoder trained only on ChessReD (hence lower OOD ChessQ Test scores than full multi-dataset `v3`). End-to-end training with Lite V6 spatial attention distillation on all 12 datasets should be run to confirm `comboA` before shipping `v4`.
