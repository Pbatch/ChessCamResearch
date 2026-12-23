# Static INT8 Quantization of v5 for LiteRT.js

Can static INT8 make the shipped model, `chesscam-mobilenetv4-320-v5-cal-fp16.tflite`, faster on LiteRT.js's WebAssembly CPU runtime? The shipped file stores its weights in FP16, but XNNPACK expands them to FP32 at load time, so every op computes in FP32 ([litert_ab_study.md](litert_ab_study.md) measured FP16 and FP32 at the same speed).

## Summary

- **Update: residual-stream equalization recovers most of the loss without retraining** (see [Residual-Stream Equalization](#residual-stream-equalization)). The int8 error is concentrated in the encoder's stage-2 residual stream, whose channel ranges differ up to 13.6× under one per-tensor scale. Rescaling those channels, which is exact in float, keeps ChessQ Test at 28 of 100 boards (93.17% squares, against 93.67% for the shipped file), with a 24.5–25.7% wasm speedup. Some conclusions below predate this and are marked.
- **Equalized INT8 combines with a multi-query decoder:** 28.7% faster on 1 thread and 31.6% on 4, at 11.4 MB, in the app's three-output format (see [Equalized INT8 in the App's Format, and with MQA](#equalized-int8-in-the-apps-format-and-with-mqa)). The MQA decoder costs about 1.5–2.5 points of VAL boards beyond what its distillation recipe costs (a control run with v5's decoder kept), and 3–4 boards of 100 on ChessQ Test, of which the control loses 2.
- **INT8 in the CNN encoder alone cuts browser latency by 23–25%** (146 → 112 ms on 1 thread, 42 → 31.5 ms on 4). With the rest of the weights stored as weight-only INT8, the file shrinks from 21.8 MB to 12.3 MB.
- **It costs accuracy on the out-of-distribution test set:** ChessQ Test squares drop from 93.67% to 92.11% and whole boards from 28 to 21 of 100. VAL barely moves (98.93% → 98.88% squares), so VAL alone would have hidden the loss.
- **Quantizing the decoder too makes the model slower, not faster:** +20% on 1 thread and 2.4× on 4 threads. Its int8 ops apparently leave XNNPACK's fast kernels, and they don't speed up with threads.
- **No stage of the encoder is the culprit, and other weight algorithms don't help.** Keeping any one stage in float recovers at most 0.7 points of the loss on ChessQ Test, and the MSE and OCTAV algorithms do no better than min/max. The encoder's activations are well behaved: they have light tails and stay inside their calibrated ranges on ChessQ Test. Instead, the model reacts more strongly to int8 noise on these harder images (see [Encoder and Decoder Quantization Friendliness](#encoder-and-decoder-quantization-friendliness)). Nothing in AI Edge Quantizer's post-training methods addresses that. *(Superseded: the tail and range measurements miss how unevenly the channels within one tensor are scaled, which is where the error comes from; see [Residual-Stream Equalization](#residual-stream-equalization).)*
- **`enc_wo` is not shippable as is.** Its accuracy loss is fixed by equalization rather than quantization-aware training (see the update above).

## Method

- **Export:** `v5-cal-fp32` is v5 (`models/chessq-mnv4-conv-m-320-v5-fp32.safetensors` + `located.pt`, `T = 1.816032`) exported in float32 by the same code that made the shipped file, with the same three outputs. It matches the shipped file exactly on the 600 VAL images (100% argmax agreement, max |Δp| 0.01).
- **Quantization:** AI Edge Quantizer 0.9.0 (from `litert-torch` 0.9.4) on that float32 `.tflite`. Weights are per-channel int8, and activations per-tensor int8 from min/max calibration. Afterwards the int32 input is rewritten to uint8, as in `export_litert.py`.
- **Calibration:** 240 TRAIN images, 16 from each of 15 datasets, none in VAL or TEST.
- **Accuracy:** argmax square accuracy and whole boards on 600 VAL images (40 per dataset) and on ChessQ Test (`chessq_test` + `chessq_test_whole`, 100 images), each run in `ai-edge-litert` 2.4.1. "Agree" is the share of squares whose argmax matches the shipped FP16 file.
- **Latency:** `node scripts/profile_litert_wasm.mjs --bench` (LiteRT.js 2.6.0, headless Chrome, AMD Ryzen 7 5800H): 20 alternating rounds of 10 runs per model, median reported.

## Variants

| Variant | What is int8 | Size | Outputs |
| :--- | :--- | ---: | :--- |
| Shipped (FP16 weights) | nothing | 21.8 MB | float32 |
| `static_wi8_ai8` | every supported op (AEQ's stock recipe) | 12.1 MB | **int8** (unusable) |
| `nohead` | everything except input normalize, LayerNorms, heads and outputs | 16.1 MB | float32 |
| `enc` | CNN encoder (stem through stage 4); rest float32 | 21.9 MB | float32 |
| **`enc_wo`** | CNN encoder; rest float compute with weight-only int8 weights | **12.3 MB** | float32 |

The stock `static_wi8_ai8` recipe also quantizes the outputs. The probabilities come out in steps of 1/256, with the smallest ones rounded to 0, which breaks the tracker's log-probabilities. Sigma also shares a scale with x and y. Any shipped variant needs float outputs.

## Latency (wasm)

| Model | 1 thread | 4 threads |
| :--- | ---: | ---: |
| Shipped (run 1) | 146.5 ms | 42.9 ms |
| `enc` | 113.8 ms (**−22.3%**) | 32.9 ms (**−23.4%**) |
| `nohead` | 175.2 ms (+19.6%) | 100.8 ms (+134.7%) |
| `static_wi8_ai8` | 180.8 ms (+23.4%) | 104.8 ms (+144.0%) |
| Shipped (run 2) | 145.9 ms | 42.0 ms |
| `enc` | 114.3 ms (**−21.7%**) | 31.9 ms (**−24.1%**) |
| `enc_wo` | 112.0 ms (**−23.2%**) | 31.5 ms (**−25.1%**) |

The encoder is 78% of the frame in wasm on 1 thread and 73% on 4 ([PROFILING.md](PROFILING.md)), so a 23–25% cut of the whole frame means about 30–35% off the encoder.

## Accuracy

| Model | VAL squares | VAL boards | VAL agree | Test squares | Test boards | Test agree |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped (FP16 weights) | 98.93% | 66.7% | — | 93.67% | 28 / 100 | — |
| `v5-cal-fp32` (control) | 98.93% | 66.7% | 100.00% | 93.67% | 28 / 100 | 100.00% |
| `enc` | 98.87% | 65.3% | 99.63% | — | — | — |
| `nohead` | 98.88% | 66.0% | 99.61% | — | — | — |
| **`enc_wo`** | 98.88% | 66.0% | 99.64% | **92.11%** | **21 / 100** | 96.55% |

### Where the loss comes from

Each row below is `enc_wo` with one part of the encoder computing in float (weights still stored as weight-only int8), or with a different algorithm for the encoder's weights:

| Change to `enc_wo` | Test squares | Test boards | VAL squares | VAL boards |
| :--- | ---: | ---: | ---: | ---: |
| none | 92.11% | 21 | 98.88% | 66.0% |
| stem + stage 0 float | 92.33% | 23 | 98.84% | 65.3% |
| stage 1 float | 92.30% | 21 | 98.88% | 65.3% |
| stage 2 float | 92.78% | 25 | 98.91% | 66.3% |
| stage 3 float | 92.34% | 23 | 98.85% | 65.5% |
| stage 4 float | 92.12% | 21 | 98.88% | 66.0% |
| MSE weight algorithm | 92.03% | 23 | 98.83% | 64.3% |
| OCTAV weight algorithm | 92.19% | 21 | 98.83% | 64.8% |

- **The loss is spread out.** The best single stage to keep in float, stage 2 (28% of the frame), still leaves the model 0.9 points short on squares. *(Stage 2 does recover the most; its residual stream is also what [equalization](#residual-stream-equalization) fixes. The stream runs through every stage-2 block and into stage 3 and the decoder, so keeping one stage's ops in float leaves the stream quantized at its edges.)*
- **Changing how the weights are rounded doesn't help,** so the error is in the per-tensor int8 activations.
- **GPTQ is not an option:** with AEQ's GPTQ algorithm, every encoder conv stayed in float (it fell back to weight-only), so it would give no speedup. Its accuracy (93.64%, 27 boards) only confirms that weight-only int8 is lossless.

## Encoder and Decoder Quantization Friendliness

### Accuracy

| Model | Test squares | Test boards |
| :--- | ---: | ---: |
| Shipped (FP16 weights) | 93.67% | 28 |
| `enc_wo` (int8 encoder) | 92.11% | 21 |
| `nohead` (int8 encoder + decoder, LayerNorms float) | 92.28% | 21 |
| `static_wi8_ai8` (everything int8, LayerNorm and softmax included) | 92.19% | 21 |

- **The decoder costs no accuracy in int8,** even with int8 LayerNorm and softmax. All of the loss comes from the encoder.

### Encoder activations

Measured on the float32 model with `outputs/quantization/act_stats.py`:

| Part | Tensors | Tail: max \|x\| / p99.99 \|x\| on TRAIN, median [p90] | ChessQ Test values outside TRAIN range | Worst overshoot, p99 over tensors |
| :--- | ---: | ---: | ---: | ---: |
| Encoder stem | 4 | 1.0 [1.5] | 0.0 ppm | 0.0% |
| Encoder stage 0 | 7 | 1.3 [2.2] | 0.0 ppm | 0.0% |
| Encoder stage 1 | 26 | 1.0 [2.4] | 0.0 ppm | 0.0% |
| Encoder stage 2 | 92 | 1.4 [2.3] | 0.2 ppm | 0.5% |
| Encoder stage 3 | 119 | 1.5 [2.4] | 0.3 ppm | 0.0% |
| Encoder stage 4 | 3 | 1.7 [3.5] | 0.0 ppm | 0.0% |
| Decoder | 310 | 1.2 [1.6] | 649 ppm | 6.1% |
| Other (normalize, FPN, heads) | 136 | 1.0 [1.5] | 1336 ppm | 1.7% |

- **The encoder's activations are well behaved.** Their tails are light, and ChessQ Test images stay inside the ranges calibrated on TRAIN. So the usual causes of int8 loss, outliers that stretch the range and clipping on new data, are absent. *(These statistics pool every channel of a tensor. Per channel, the stage-2 residual stream's ranges differ up to 13.6×, so most of its channels get a small fraction of the 256 levels; see [Residual-Stream Equalization](#residual-stream-equalization).)*
- **The decoder does see out-of-range values on ChessQ Test** (6% overshoot), but they don't hurt it (see the accuracy table above).

### Why the loss shows up on ChessQ Test

Measured with `outputs/quantization/margin.py`: squares grouped by the FP16 model's top-1 minus top-2 probability ("margin"), with the share whose argmax changes in `enc_wo`:

| FP16 margin | VAL squares | VAL flip rate | VAL median L1 change | Test squares | Test flip rate | Test median L1 change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0–0.2 | 214 | 32.2% | 0.187 | 200 | 39.0% | 0.335 |
| 0.2–0.5 | 321 | 14.0% | 0.162 | 294 | 25.9% | 0.285 |
| 0.5–0.9 | 1,228 | 1.6% | 0.058 | 776 | 6.1% | 0.144 |
| 0.9–1.0 | 36,637 | 0.01% | 0.0006 | 5,130 | 0.39% | 0.0019 |

- **ChessQ Test has more borderline squares:** 3.1% have a margin under 0.2, against 0.6% on VAL.
- **int8 also moves the outputs 2–3× more on ChessQ Test at every margin,** and confident squares flip about 40× as often (0.39% vs 0.01%). The noise int8 adds to the encoder is amplified more on these images, although their activations stay in range. Why is not yet known. One hypothesis to test: their activations fill less of each calibrated range, so int8 rounding is coarser relative to their values. *(Consistent with the later finding: the narrow channels of the stage-2 stream get the coarsest rounding, and equalizing them cuts ChessQ Test flips from 3.45% to 1.20%.)*
- **On VAL the flips roughly cancel** (68 right→wrong, 48 wrong→right). On ChessQ Test they mostly hurt (133 vs 33).

### What this means for future models

- **Spend compute in the conv encoder.** Its conv and depthwise ops run on XNNPACK's int8 kernels and get about 30–35% faster. The accuracy problem was largely uneven channel ranges in the residual streams, which equalization at export fixes; quantization-aware training remains the option for what is left.
- **Keep the decoder small and float.** It costs nothing in accuracy as int8, but in LiteRT.js it runs much slower that way and doesn't benefit from threads. That its int8 ops leave XNNPACK's fast kernels is inferred from the timings, not checked op by op. Decoder speed has to come from fewer or narrower layers, as in [litert_ab_study.md](litert_ab_study.md).
- **Keep the head and outputs in float,** so small probabilities and sigma keep their precision.
- **Judge quantization on ChessQ Test, not VAL.** VAL images sit far from the decision boundary and hide the loss.

## The Decoder in int8, Op by Op

Per-op wasm profile of `static_wi8_ai8` (everything int8), made with the PROFILING.md method (`profile_litert_ops.py --export-ops`, then `profile_litert_wasm.mjs`, floor subtracted), next to the shipped model's profile from PROFILING.md:

| Decoder part | FP16 weights, 1 thread | int8, 1 thread | FP16 weights, 4 threads | int8, 4 threads |
| :--- | ---: | ---: | ---: | ---: |
| K/V projections on the 400 memory tokens (`FULLY_CONNECTED`) | 13.5 ms | 11.3 ms | 3.7 ms | 3.0 ms |
| FCs on the 64 queries (Q, out-proj, FFN) | 8.4 ms | 6.9 ms | 2.9 ms | 2.5 ms |
| Attention (`BATCH_MATMUL` + `SOFTMAX`) | 4.7 ms | **70.4 ms** | 1.7 ms | **67.3 ms** |
| LayerNorm (decomposed) | 1.1 ms | 4.7 ms | 1.1 ms | 3.9 ms |

- **int8 `BATCH_MATMUL` is what makes the int8 decoder slow.** Each cross-attention matmul (8×64×400 or 8×64×32 output) takes 7.3–8.6 ms in int8, against 0.46–0.49 ms in float, and doesn't speed up with threads. These are matmuls of two activations. int8 matmuls against constant weights (`FULLY_CONNECTED`, `CONV_2D`) are fast.
- **int8 softmax and LayerNorm are also slower than float,** by about 8× and 4×.
- **int8 helps only the decoder's `FULLY_CONNECTED` ops, by about 18%.** They take 76% of the decoder's float time, so even a perfect int8 decoder would save only about 4 ms on 1 thread and 1 ms on 4 (about 3% of the frame).
- **`enc_wo_decfc`** (`enc_wo` plus int8 decoder `FULLY_CONNECTED` ops, with attention, softmax and LayerNorm in float) was benchmarked once with the machine under load from other jobs: −25.9% vs −22.3% for `enc_wo` on 1 thread. That matches the 4 ms estimate above. **To be re-run on a quiet machine,** together with an accuracy check. *(The equalized PT2E export has nearly this layout: decoder `FULLY_CONNECTED` ops int8, attention, softmax and LayerNorm float. On a quiet machine it is −24.5% on 1 thread against −22.0% for `enc_wo` in the same run, at the accuracy in [Residual-Stream Equalization](#residual-stream-equalization).)*

### Decoder redesign for speed

In this runtime the decoder's attention should stay in float, and its int8 ceiling is small. Shrinking its work pays more than making it int8-friendly. The K/V projections over the 400 memory tokens are the largest decoder cost (47% of its float time):

- **Multi-query or grouped-query attention:** one shared K/V head (32 wide) instead of 8 would make the K/V projections up to 8× cheaper, about 12 ms on 1 thread and 3 ms on 4 (estimated, not measured). Needs retraining.
- **K/V computed once and shared by all 4 layers:** the memory is the same in every layer, so this cuts the K/V projections 4×. Can be combined with the above.
- **Fewer memory tokens** (for example the 10×10 stride-32 grid instead of 20×20) cuts the K/V projections and attention 4×, but risks square localization.
- **Narrower FFN and fewer layers** for the query side, as in [litert_ab_study.md](litert_ab_study.md) (`comboA`: −11% latency at equal accuracy).
- **Int8 only for the decoder's `FULLY_CONNECTED` ops**, the `enc_wo_decfc` layout, which adds about 3% on top of whichever of the above is chosen.

## Multi-Query Cross-Attention in the Decoder

The decoder's cross-attention rebuilt with one K/V head (32 wide) shared by all 8 query heads, in two variants: a K/V projection per layer, or one K/V projection shared by all 4 layers. Self-attention (64 tokens) is unchanged.

- **Conversion:** each K and V projection is averaged over heads (and, for the shared variant, over layers), the GQA "uptraining" initialisation. Before training this gives 67% squares.
- **Training:** distilled from v5 for 4 epochs (18,444 steps, batch 32, AdamW at 2e-4, cosine), with the recipe of the earlier `slim-drop7` distillation: KD on the piece logits (T = 2) + 0.5 × CE on the labels + L1 on v5's position outputs. All datasets, TRAIN splits only. The encoder is v5's and frozen, so one encoder pass feeds both teacher and student. The per-layer variant was trained locally (`mqa_distill.py`, 125 ms/step on an RTX 3060 Laptop GPU), the shared one on Modal (`modal_job/mqa_modal.py --shared`, about 25 ms/step).
- **Evaluation:** the 1,836-image VAL cache (up to 150 per dataset) and ChessQ Test (100 images), in PyTorch. The exported FP16 `.tflite` files reproduce the PyTorch accuracy.

| Model | VAL squares | VAL boards | VAL agree with v5 | Test squares | Test boards |
| :--- | ---: | ---: | ---: | ---: | ---: |
| v5 | 99.03% | 70.2% | — | 93.67% | 28 |
| Control: the same distillation, v5's decoder unchanged (Modal) | 99.03% | 69.6% | 99.82% | 93.75% | 26 |
| MQA, K/V per layer, epoch 1 | 98.94% | 66.6% | 99.52% | 93.75% | 25 |
| MQA, K/V per layer, epoch 4 | 98.99% | 68.2% | 99.62% | 93.61% | 24 |
| MQA, one K/V for all layers, epoch 4 | 98.95% | 67.2% | 99.54% | 93.58% | 25 |

- **Squares match v5, but whole boards fall 2–3 points short on VAL** (68.2% and 67.2% vs 70.2%), and 3–4 boards of 100 on ChessQ Test.
- **Sharing one K/V across all layers costs about 1 more point of VAL boards** than a K/V per layer.
- **The control splits the gap.** The recipe alone costs 0.6 points of VAL boards (and 2 of 100 ChessQ Test boards, within noise there). MQA costs a further 1.4 points of VAL boards with a K/V per layer and 2.4 with one shared K/V, about 25–45 of the 1,836 VAL boards. It also changes 2–2.5× as many squares from v5's as the control does (agreement 99.62% and 99.54% vs 99.82%).
- **So MQA's own cost is about 1.5–2.5 points of VAL boards, for 7–10% of speed.** On ChessQ Test (100 images) the MQA models are 1–2 boards below the control, which is within noise.
### Latency

The multiply-accumulates on the 400 memory tokens drop from 236M to 36M (K/V per layer) or 16M (shared). In the exported graph each distinct K/V projection runs once, and layer 0's scores, whose queries are constant, are a `FULLY_CONNECTED` of the keys against the constant scaled queries.

**How layers 1–3 compute q·kᵀ decides whether MQA is faster.** Written as one 2D matmul of query-major `(64 × 8, 32)` queries against the `(400, 32)` keys, it is converted into a `FULLY_CONNECTED` op that takes the keys as weights. Because those weights change every frame, LiteRT.js runs it slowly: 2.0 ms per layer on both 1 and 4 threads, against 0.47 and 0.15 ms for v5's per-head `BATCH_MATMUL` (per-op wasm profile). Written as a `BATCH_MATMUL` against the keys broadcast over a batch dimension (`export_mqa.py --layout bq`: `(64, 8, 32) @ (1, 32, 400)`), it costs about the same as v5's matmul.

Whole model in wasm, against v5 re-exported by the same exporter (`v5-control-fp16`, which matches the shipped file's speed: −0.1% and −1.9%). Two runs, models alternating within each, 30 rounds of 10:

| Model | 1 thread | 4 threads |
| :--- | ---: | ---: |
| MQA shared, q·kᵀ as `FULLY_CONNECTED` | −8.3% | **+5.1%** |
| MQA shared, `BATCH_MATMUL`, batch over queries (`bq`) | −9.2% / −7.8% | −9.9% / −8.2% |
| MQA shared, `BATCH_MATMUL`, batch over heads (`hb`) | −8.1% | −9.7% |
| MQA per layer, `bq` | −6.9% | −7.8% |

- **With a `BATCH_MATMUL`, MQA makes the whole model 7–10% faster on both 1 and 4 threads** (for example 41.5 → 38.1 ms on 4 threads), close to the 6–7% the reduction in multiply-accumulates predicts.
- **Sharing one K/V across the layers adds about 1 point of speed** to a K/V per layer, for about 1 point of VAL boards.
- **The batch layout doesn't matter:** queries or heads as the batch run the same.

Files: `outputs/quantization/models/mqa-bq-fp16.tflite` (20.8 MB) and `mqa-shared-bq-fp16.tflite` (20.7 MB), from `export_mqa.py --layout bq`. Their accuracy in `ai-edge-litert` matches the PyTorch numbers above (ChessQ Test 93.61% / 24 boards and 93.56% / 25 boards).

## Residual-Stream Equalization

A second route to static INT8, made later: `export/export_litert.py --int8`, which uses litert-torch's PT2E quantizer on the PyTorch model, rather than AI Edge Quantizer on a float `.tflite`. With the encoder's residual streams equalized first, it keeps most of the accuracy without retraining.

### Where the int8 error comes from

A PyTorch fake-quant simulation of v5: per-channel int8 weights, per-tensor 8-bit activations at every tensor LiteRT would hold in int8, min/max calibrated on 256 VAL images. Quantizing one group at a time, on ChessQ Test crops (50 images), against float:

| Quantized | ChessQ flips | ChessQ KL |
| :--- | ---: | ---: |
| Weights only | 0.34% | 0.0007 |
| Each decoder activation group alone (attention, softmax, linears, LayerNorm inputs and outputs) | 0.06–0.22% | ≤ 0.0005 |
| Encoder activations alone | 4.62% | 0.077 |
| Everything | 4.84% | 0.076 |

- **Three tensors carry most of the error.** Quantizing one encoder tensor at a time, the outputs of blocks 2.0, 2.1 and 2.2 come first (KL 0.039, 0.019 and 0.003; block 2.0 alone flips 3.06% of squares), and no other tensor exceeds 0.001. They are the start of stage 2's residual stream: 160 channels at 20 × 20, the stream every stage-2 block adds to and the stride-16 map the decoder reads.
- **The cause is uneven channel ranges, not outliers.** In that stream the widest channel's range is 13.6× the narrowest's (8× the median) on the calibration set. One per-tensor scale covers the widest, so most channels get a small fraction of the 256 levels.
- **Clipping the ranges makes it worse.** Calibrating to the 99.99th percentile instead of the min/max doesn't help, and the 99.9th makes ChessReD exact boards collapse from 87% to 21%.

### Equalization

Each channel *i* of a stage's residual stream is divided by its calibrated range *sᵢ* (in the BatchNorm of every block's projection conv) and multiplied back by *sᵢ* in the input weights of every conv that reads the stream: the next blocks, the next stage's first block, and the memory projection for stage 2. This is exact in float (largest logit difference 4e-6) and adds no ops. Weights are quantized per output channel, so the rescaled weights lose almost no precision. It is applied to stages 1–3, whose channel ranges spread 3.4×, 13.6× and 7.5×.

In the simulation, equalizing stage 2 alone cuts ChessQ Test KL from 0.076 to 0.007, and flips from 4.8% to 1.0%.

### The export

PT2E quantization with per-channel int8 weights and per-tensor int8 activations. In int8: every conv, the encoder's residual adds and the decoder's `FULLY_CONNECTED` ops. In float: LayerNorm, softmax, the attention matmuls and the outputs. Calibration: 256 VAL images (`scripts/make_calibration_images.py`, 48 per dataset).

- **Residual adds:** litert-torch's add annotator finds adds through `source_fn_stack` metadata, which `torch.export` no longer records (torch 2.14 and later). Without a fix every residual add runs in float, between a `DEQUANTIZE` and a `QUANTIZE`. The exporter's `Int8Quantizer` annotates the encoder's adds itself.
- **No position head:** `export/export_litert.py` makes the probabilities and attention-centroid outputs, not the shipped file's square positions.

### Results

The same VAL (600) and ChessQ Test (100) sets as the tables above, in `ai-edge-litert` 2.4.1. Flips are against the shipped file:

| Model | VAL boards / squares | ChessQ Test boards / squares | ChessQ flips |
| :--- | ---: | ---: | ---: |
| Shipped (FP16 weights) | 66.7% / 98.93% | 28 / 93.67% | — |
| PT2E weight-only INT8 | 66.5% / 98.93% | 27 / 93.64% | 0.41% |
| `enc_wo` (AEQ, int8 encoder) | 66.0% / 98.88% | 21 / 92.11% | 3.45% |
| PT2E static INT8, no equalization | 65.2% / 98.86% | 25 / 92.70% | 3.11% |
| **PT2E static INT8 + equalization** | **66.8% / 98.94%** | **28 / 93.17%** | **1.20%** |

One wasm benchmark run on a quiet machine (`profile_litert_wasm.mjs --bench`, 20 alternating rounds):

| Model | 1 thread | 4 threads |
| :--- | ---: | ---: |
| Shipped (FP16 weights) | 147.4 ms | 41.7 ms |
| `enc_wo` | 115.0 ms (−22.0%) | 32.0 ms (−23.3%) |
| **PT2E static INT8 + equalization** | **111.3 ms (−24.5%)** | **31.0 ms (−25.7%)** |

- **Equalization is what recovers the accuracy:** without it the PT2E export is close to `enc_wo`. It doesn't change latency.
- **The extra ~2.5 points of speed come from the decoder's int8 `FULLY_CONNECTED` ops,** as estimated for `enc_wo_decfc` above.
- **Natively the gain is smaller** (`ai-edge-litert` on the same CPU: −6% on 1 thread, −13% on 4), as this x86 CPU has no int8 dot-product instructions. ARM phones have them, so the Pixel 7a may gain more; not measured.
- **Where the int8 model's time goes** (native, 1 thread): convs 68%, fully connected layers 13%, and the stem conv plus the input `PAD` about 8% (2.6 + 1.9 ms). Folding the input normalization into the stem conv would also remove the float `SUB` and `QUANTIZE` at the input.

## Equalized INT8 in the App's Format, and with MQA

`outputs/quantization/export_int8.py` applies `export/export_litert.py`'s `equalize_residual_streams` and `convert_int8` to the app's three-output model (probabilities, square positions, attention centroids), for v5 and for the two MQA students, whose encoder is v5's. It is calibrated on the 240 TRAIN images (`rgba_calib.npz`), not VAL, so VAL is clean; the channel ranges spread 3.0×, 11.1× and 8.6× on them (stages 1–3).

| Model | VAL boards / squares | ChessQ Test boards / squares | Size | 1 thread | 4 threads |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Shipped (FP16 weights) | 66.7% / 98.93% | 28 / 93.67% | 21.8 MB | 142.2 ms | 41.4 ms |
| v5, PT2E INT8, no equalization | 66.0% / 98.88% | 23 / 92.33% | 12.1 MB | — | — |
| v5, PT2E INT8 + equalization | 66.3% / 98.94% | 27 / 93.17% | 12.1 MB | −24.7% | −27.7% |
| MQA per layer, PT2E INT8 + equalization | 65.8% / 98.91% | 24 / 93.38% | 11.5 MB | −28.0% | −30.5% |
| **MQA shared, PT2E INT8 + equalization** | 65.7% / 98.88% | 24 / 93.33% | 11.4 MB | **−28.7%** | **−31.6%** |

- **Equalization reproduces with TRAIN calibration:** ChessQ Test squares come out at the same 93.17%, so calibrating on VAL did not flatter the earlier numbers.
- **It works with the position head:** the square positions move a median 0.08 squares from the shipped file's (0.04 for the FP16 MQA models).
- **INT8 and MQA stack:** MQA adds about 4 points of speed to equalized INT8, for 31.6% in all on 4 threads. INT8 costs the MQA models only 0.2 points of ChessQ Test squares. They inherit MQA's board loss (24 vs 27–28 on ChessQ Test, 65.7% vs 66.3% on VAL), most of it MQA's own rather than the distillation recipe's (see the control in [Multi-Query Cross-Attention](#multi-query-cross-attention-in-the-decoder)).
- **Every dynamic matmul needs a batch dimension greater than 1.** litert-torch 0.11.1 (the int8 path) lowers a 2D or batch-1 matmul of two activations, here layer 0's attention × V, to a `FULLY_CONNECTED` with dynamic weights, as 0.9.4 did with q·kᵀ (see [Latency](#latency)). Before that was fixed, the INT8 MQA model was slower than INT8 v5 on 4 threads (−26.8% vs −27.4%). Batching over the 64 queries (`(64, 8, 400) @ (1, 400, 32)`) keeps it a `BATCH_MATMUL`.

```
EXPORT_LITERT=export/export_litert.py uv run --project export python outputs/quantization/export_int8.py \
    mqa-shared outputs/quantization/runs/mqa-shared-v5/located_ep3.pt outputs/quantization/models/mqa-shared-eq-int8.tflite
```

## Possible Next Steps

- **Add the position head to the equalized INT8 export** (`export/export_litert.py` makes two outputs, the shipped file three), then time it on the Pixel 7a and check the video benchmark. This is the shippable candidate.
- **Quantization-aware fine-tuning of the encoder**, only if the remaining 0.5 points of ChessQ Test squares matter after equalization.
- **Check the video benchmark** before ruling the current `enc_wo` out. The tracker averages over frames and may absorb a 1.5-point square loss on single images. ChessQ Test is only 100 images.
- **Combine with pruning:** the speedup should stack with the 15% from `slim-drop7`, as both shrink the encoder's convs.

## Reproducing

Residual-stream equalization and the PT2E export (the exporter is its own uv project, `export/`, on torch 2.15 and torchao 0.18). The simulation, evaluation and benchmark scripts are in `outputs/int8/scripts/` (not tracked by git):

```
uv run python -m scripts.make_calibration_images outputs/calibration-320.npy
uv run --project export python export/export_litert.py \
    models/chessq-mnv4-conv-m-320-v5-cal-fp32.safetensors outputs/int8/v5-int8.tflite \
    --int8 outputs/calibration-320.npy
uv run python outputs/int8/scripts/quant_sim.py      # group sensitivity, ranges, clipping
uv run python outputs/int8/scripts/per_key.py        # one encoder tensor at a time
uv run python outputs/int8/scripts/equalize.py       # equalization in the simulation
```

AI Edge Quantizer variants:

Scripts, the calibration and evaluation sets, the `.tflite` files and the benchmark JSONs are in `outputs/quantization/` (not tracked by git). `export_static.py` needs `export_located.py` beside it:

```
uv run --no-project outputs/quantization/export_static.py \
    models/chessq-mnv4-conv-m-320-v5-fp32.safetensors \
    outputs/position/runs/pos-v4-kd-dinov3b-v14-all/located.pt \
    outputs/quantization/models --temperature 1.816032 --recipes enc_wo
node scripts/profile_litert_wasm.mjs --bench \
    ../ChessCam/public/models/chesscam-mobilenetv4-320-v5-cal-fp16.tflite \
    outputs/quantization/models/v5-cal-enc_wo.tflite
```

Multi-query decoder: train, score, export (`export_located.py` loads `export_litert_head.py`, a copy of `scripts/export_litert.py` at commit `18b7c93`):

```
PYTHONPATH=. uv run python outputs/quantization/mqa_distill.py --name mqa --epochs 4
.venv/bin/modal run --detach outputs/quantization/modal_job/mqa_modal.py --run-name mqa-shared-v5 --shared
PYTHONPATH=. uv run python outputs/quantization/eval_ckpt.py outputs/quantization/runs/mqa/located_ep3.pt:per-layer
uv run --no-project outputs/quantization/export_mqa.py outputs/quantization/runs/mqa/located_ep3.pt \
    outputs/quantization/models mqa-bq --layout bq
```

The `enc_wo` recipe, in AI Edge Quantizer (later rules override earlier ones):

```python
rm = recipe_manager.RecipeManager()
rm.add_weight_only_config(regex=".*", operation_name=Op.ALL_SUPPORTED, num_bits=8)
rm.add_static_config(
    regex="MobileNetV3Features_encoder", operation_name=Op.ALL_SUPPORTED, activation_num_bits=8, weight_num_bits=8
)
```
