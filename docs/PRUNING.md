# Pruning v5 into v6

v6 is v5 with most of its encoder's stage 3 removed and stage 2's blocks narrowed, distilled back to v5's accuracy and
quantized to static INT8. In LiteRT.js on a desktop CPU it runs 45% faster than v5 (82 ms a frame on 1 thread, 23 ms
on 4), at about v5's accuracy on images, and slightly below it on video. On a Pixel 7a the gain is smaller: 218 ms on 1
thread and 51 ms on 4 against v5's 254 ms and 62 ms (14% and 18% faster).

## Summary

- **Where the time goes:** in v5's browser profile the encoder takes 73–78% of a frame, stages 2 and 3 about 28% each,
  almost all in the UIB blocks' 1×1 expand and project convs and their depthwise convs. In wasm a 1×1 conv's cost is
  proportional to its channels, so removing a channel or a block saves its share of the profile.
- **What was cut:** blocks 3.1–3.10 (all of stage 3 but its first block) and 25% of stage 2's expansion channels. 5.4
  million of v5's 10.7 million parameters remain.
- **What it costs:** before distillation the pruned model reads 54% of VAL boards (v5: 70%); after 3 epochs of
  distillation 71%. On the benchmarks the FP32 checkpoint is better than v5 on the static image datasets (69.4% vs
  66.6% macro boards), slightly worse on frames from the video channels (70.1% vs 71.4%), and on test videos its
  Record mode keeps a correct prefix of 90.1% of moves (v5: 91.7%). INT8 costs another 0.4 points of ChessQ Test squares.
- **Choosing channels by weight size doesn't work here.** Torch-Pruning's `GroupMagnitudeImportance` (L2 norm of each
  channel group's weights) at 25% left 0% of VAL boards right without retraining, about the same as random channels.
  Scoring each channel by its mean absolute activation times the norm of its column in the projection conv kept 61%.
- **Longer distillation doesn't help:** 6 epochs ended at the same VAL accuracy as 3 (70.3% vs 70.7% boards).

## Cost and Sensitivity

One-shot (no retraining) VAL board accuracy against the share of v5's frame each cut saves (LiteRT.js, 1 thread, from
the per-op profile). v5 reads 70.2% of these boards.

| Cut | Frame saved | Boards | Points lost per 1% saved |
| :--- | ---: | ---: | ---: |
| Blocks 3.3–3.6, 3.8–3.10 | 13.6% | 69.2% | 0.07 |
| Blocks 3.1, 3.2, 3.7 as well | 9.7% more | 60.2% | 0.93 |
| Stage 2 expansion channels, 30% | ~8% | 62.9% | 0.91 |
| Stage 2 expansion channels, 50% | ~13.5% | 26.4% | 3.2 |
| Stage 0 EdgeResidual expansion, 25% | 2.5% | 64.7% | 2.2 |
| Stage 1.0 expansion, 25% | 1.4% | 65.8% | 3.1 |
| Stage 1.1 expansion, 25% | 0.5% | 69.1% | 2.2 |

The stage 0 and 1 channels are the most expensive per channel (they run at 80 × 80 and 40 × 40), but the model
depends on them more, so they give the least speed per point of accuracy. Stage 0 at 25%, distilled with the rest,
ended 2 VAL boards lower for about 2% more speed, so v6 leaves it.

## Distilled Models

Distilled on Modal (`scripts/pruning/distill_modal.py`), 3 epochs from the previous step, about 21 minutes a run on an
RTX PRO 6000. VAL: 150 images per dataset; ChessQ Test (`chessq_test` + `chessq_test_whole`, 100 images) and wasm
latency from the exported `.tflite` files (`ai-edge-litert` 2.4.1; LiteRT.js 2.6.0 in headless Chrome, Ryzen 7 5800H,
alternating rounds, two runs).

| Model | VAL boards | ChessQ Test boards / squares | 1 thread | 4 threads |
| :--- | ---: | ---: | ---: | ---: |
| v5 (FP16 weights) | — | 28 / 93.67% | 156–157 ms | 44–45 ms |
| drop 7 blocks | 69.4% | 26 / 93.25% | −14% | −14 to −16% |
| drop 10 blocks | 70.4% | 26 / 93.38% | −23 to −24% | −24 to −26% |
| drop 10, stage 2 −25% | 70.7% | 27 / 93.06% | −31% | −31 to −33% |
| drop 10, stage 2 and stage 0 −25% | 68.4% | 27 / 93.11% | −33 to −34% | −33 to −36% |
| **drop 10, stage 2 −25%, INT8 (v6)** | — | 27 / 92.70% | **−45%** | **−47 to −48%** |

The profile predicted each pruned model's speed-up to within about a point.

On a Pixel 7a (LiteRT.js 2.6.0 in Chrome 159 over CDP, 6 alternating rounds of 5 runs, phone warm) v6 INT8 is only
14% (1 thread) and 18% (4 threads) faster than v5. Static INT8 helps less there: v5's own INT8 export was slower
than its FP16 one on the phone (305 vs 254 ms on 1 thread).

## INT8

The same method as v5's INT8 export (docs/QUANTIZATION.md): each channel of the encoder's stage 1 and 2 residual
streams is rescaled to the same range, which is exact in float, then litert-torch's PT2E quantizer makes per-channel
INT8 weights and per-tensor INT8 activations, calibrated on 240 TRAIN images. Distillation widened the spread of stage
2's channel ranges from 11× to 23×, but equalization still copes: INT8 costs v6 0.4 points of ChessQ Test squares, v5
0.5. Stage 3 has no residual stream left to equalize.

The INT8 export of the app's three-output model is not in this repo yet: it ran `equalize_residual_streams` and
`convert_int8` from the reworked LiteRT exporter on the pruned model, with v6's calibrated temperature.

## Benchmarks

FP32 checkpoints on TensorRT (FP16), as for the other models on the card. v6's temperature (1.748) was fitted on 41,700
frames of 39 validation videos.

| | v5 | v6 |
| :--- | ---: | ---: |
| Static image datasets, macro boards | 66.6% | 69.4% |
| Video-channel frames, macro boards | 71.4% | 70.1% |
| Record mode: perfect games / correct prefix | 81 / 91.7% | 82 / 90.1% |
| Record mode: corrections per game | 3.48 | 2.94 |
| Play mode: perfect sides / wrong moves | 150 / 7 | 151 / 10 |

## Reproducing

```
# 1. Drop 7 stage-3 blocks and distil (3 epochs)
.venv/bin/modal run --detach scripts/pruning/distill_modal.py --run-name slim-drop7-distill-dinov3b \
    --piece-teacher /runs/dinov3-b16-512-clean-15ep-v14/last.safetensors --teacher-res 512
# 2. Drop 3.1, 3.2 and 3.7, prune stage 2 by 25%, and distil again
.venv/bin/modal run --detach scripts/pruning/distill_modal.py --run-name slim-drop10-s2w25-distill-dinov3b \
    --piece-teacher /runs/dinov3-b16-512-clean-15ep-v14/last.safetensors --teacher-res 512 \
    --student-init /runs/slim-drop7-distill-dinov3b/located_ep2.pt --extra-drop 3.1,3.2,3.7 --prune 2=0.25
# 3. Safetensors, ONNX, temperature, benchmarks
uv run python -m scripts.pruning.to_safetensors models/chessq-mnv4-conv-m-320-v5-fp32.safetensors \
    RUN/located_ep2.pt models/chessq-mnv4-conv-m-320-slim-drop10-s2w25-dinov3b-fp32.safetensors
uv run python -m scripts.export_tensorrt models/...-dinov3b-fp32.safetensors models/...-dinov3b.onnx
uv run python -m camera_chess.videos.chesscam_model -d <validation games> --model ...-dinov3b
uv run python -m scripts.calibrate_temperature models/...-dinov3b-fp32.safetensors --video-model ...-dinov3b \
    -o models/...-dinov3b-cal-fp32.safetensors
uv run python -m scripts.eval_image_benchmark --model chessq-chesscam-mnv4m-320-v6
uv run python -m scripts.tracking_benchmark.run --model chessq-chesscam-mnv4m-320-v6 --generate-missing
# 4. Release checkpoint with the position head; FP16 app model (v6's released file is INT8, see above)
uv run python -m scripts.pruning.to_safetensors models/chessq-mnv4-conv-m-320-v5-fp32.safetensors RUN/located_ep2.pt \
    models/chesscam-mobilenetv4-320-v6-cal-fp32.safetensors --position-head --calibrated models/...-dinov3b-cal-fp32.safetensors
uv run --no-project scripts/pruning/export_tflite.py models/chessq-mnv4-conv-m-320-v5-fp32.safetensors \
    RUN/located_ep2.pt OUT.tflite --temperature 1.747990
```

The first run takes `--drop` (default: the 7 blocks above) without `--student-init`; each run's `slim.json` records
what it removed.
