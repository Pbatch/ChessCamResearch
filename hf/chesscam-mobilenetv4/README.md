---
license: mit
base_model:
  - timm/mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k
tags:
  - chess
  - computer-vision
  - image-to-fen
  - litert
  - safetensors
  - mobilenetv4
---

# ChessCam MobileNetV4

Reads chess positions from camera footage in the browser, for [ChessCam](https://www.chesscam.net). For each of the 64
squares it predicts the piece and where the square is in the image, so ChessCam can find and crop the board by itself.

- **Architecture:** pruned MobileNetV4 Conv-M encoder and a 4-layer transformer decoder with 64 learned square queries,
  based on [ChessQueries](https://github.com/JSeytre/chessqueries) ([paper](https://arxiv.org/abs/2608.30762))
- **Input:** 320 × 320 (35% fewer MACs than v5)
- **Speed:** 51 ms a frame on a Pixel 7a's CPU with LiteRT.js (4 threads), 18% faster than v5; 45% faster on a desktop
  CPU
- **Teacher:** distilled from a DINOv3 ViT-B/16 (`vit_base_patch16_dinov3.lvd1689m`, 512 × 512) teacher with the same ChessQueries-based decoder, trained on all 15 datasets (`Split.TRAIN` only)

## Files

| File | Format | Size |
| :--- | :--- | ---: |
| `chesscam-mobilenetv4-320-v6-cal-int8.tflite` | v6: LiteRT, static INT8 with baked temperature calibration (`T = 1.7480`), for [LiteRT.js](https://ai.google.dev/edge/litert/web) on the CPU (WebAssembly) | 6.2 MB |
| `chesscam-mobilenetv4-320-v6-cal-fp32.safetensors` | v6: PyTorch, FP32 weights with baked temperature calibration (`T = 1.7480`) and model settings in metadata, including the pruned encoder's `dropped_blocks` and `pruned_widths` | 22.0 MB |
| `chesscam-mobilenetv4-320-v5-cal-fp16.tflite` | v5: LiteRT, FP16 weights with baked temperature calibration (`T = 1.8160`) | 21.8 MB |
| `chesscam-mobilenetv4-320-v5-cal-fp32.safetensors` | v5: PyTorch, FP32 weights with baked temperature calibration (`T = 1.8160`) and model settings in metadata | 43.3 MB |

## Usage

**Input:** uint8 `(1, 320, 320, 4)` RGBA pixels.

**Outputs** (their order depends on the runtime, so tell them apart by shape; squares in FEN order, a8, b8, …, h1):

| Shape | Contents |
| :--- | :--- |
| `(1, 64, 13)` | Piece probabilities for each square; classes `. P N B R Q K p n b r q k` (`.` is empty) |
| `(1, 64, 3)` | Each square's centre `(x, y)` in [0, 1] (outside it for squares cut off by the crop) and its uncertainty, as a standard deviation |
| `(1, 64, 2)` | Where each square's query attends; pulled towards the board centre, so use it only for orientation (which way rank 8 lies) |

<details>
<summary>Architecture and how ChessCam finds the board</summary>

The encoder is timm's `mobilenetv4_conv_medium` (`features_only`), pruned: stage 3 keeps only its first block (blocks
3.1–3.10 are removed), and the expansion layers of stage 2's blocks have 25% fewer channels (e.g. 480 instead of 640).
Its stride-16 and stride-32 feature maps are
each projected to 256 channels, fused via FPN (stride-32 2× nearest-upsampled and added to stride-16, giving a single
20 × 20 grid of 400 tokens), given 2D sine position codes, and passed to a post-norm transformer decoder (4 layers,
8 heads, width 256, FFN width 512) whose 64 learned square queries attend to them. A position head
(Linear 256 → 256, GELU, Linear 256 → 3) on each decoded square gives its centre and uncertainty.

ChessCam fits a homography to the square centres (robust to squares hidden by hands) and crops to it. The board
counts as found when at least 40 of the 64 squares agree with the fit and the median uncertainty is at most 0.6 of
a square; a board too small to find that surely is looked for again in a crop around a rougher fit.

</details>

## Benchmarks

Scores are for the FP32 checkpoints, run with TensorRT (FP16). v6's INT8 file reads 0.4 points fewer squares correctly
on ChessQ Test than its FP32 checkpoint.

<!-- BEGIN:EVAL_TABLES -->
### Image-Level Evaluation

Format: **Exact Board % / Per-Square %** on each held-out test split (`-` indicates the model trained on that split or was not evaluated on it).

| Model | Input | Test | Video Test |
| :--- | ---: | ---: | ---: |
| ChessCam MobileNetV4 v6 | 320 × 320 | 36.0% / 94.16% | 70.1% / 99.07% |
| ChessCam MobileNetV4 v5 | 320 × 320 | 36.0% / 95.03% | 71.3% / 99.11% |
| ChessQ Lite V6 | 644 × 644 | 62.0% / 98.66% | 64.4% / 97.87% |

<details>
<summary>Per-dataset test split breakdown (all 16 test splits)</summary>

| Dataset (test split) | ChessCam MobileNetV4 v6 | ChessCam MobileNetV4 v5 | ChessQ Lite V6 |
| :--- | ---: | ---: | ---: |
| ChessQ Test (crop) | 36.0% / 94.16% | 36.0% / 95.03% | 62.0% / 98.66% |
| ChessQ Test (whole) | 18.0% / 91.97% | 20.0% / 92.31% | 62.0% / 98.81% |
| ChessReD | 88.7% / 99.77% | 87.5% / 99.75% | 98.9% / 99.98% |
| ChessCog | 87.7% / 99.79% | 84.5% / 99.72% | 98.0% / 99.97% |
| ChessCam | 51.6% / 98.71% | 54.5% / 98.84% | 33.4% / 97.11% |
| SLCC | 76.7% / 98.88% | 73.7% / 98.81% | 84.7% / 99.49% |
| CVChess | 98.4% / 99.98% | 96.9% / 99.95% | 100.0% / 100.00% |
| Synthetic | 46.8% / 98.21% | 37.8% / 97.92% | 41.7% / 96.80% |
| Digitizer | 78.2% / 99.48% | 75.0% / 99.46% | 94.1% / 99.91% |
| Fenit | 72.4% / 99.35% | 72.4% / 99.22% | 81.0% / 99.14% |
| Samryan | 23.9% / 96.50% | 17.4% / 97.08% | 37.0% / 95.21% |
| YunkerChess | 77.8% / 99.32% | 76.6% / 99.28% | 81.5% / 99.35% |
| ChessFlow | 71.1% / 99.14% | 74.7% / 99.29% | 73.0% / 98.78% |
| Anna Cramling | 55.0% / 97.83% | 55.9% / 98.09% | 47.7% / 95.93% |
| Charlotte | 89.2% / 99.72% | 89.2% / 99.73% | 91.7% / 99.76% |
| ChessBase India | 82.7% / 99.55% | 81.8% / 99.51% | 77.1% / 99.20% |
| MaDD | 44.7% / 98.86% | 50.0% / 98.77% | 15.3% / 94.21% |

</details>

### Video-Level Evaluation — Record / Upload Mode

Replayed with `@chesscam/recorder` `BeamTracker` on the 97 held-out test games across all 6 channels at 4 fps.

| Model | Perfect Games | Correct Prefix | Corrections | Misread Sq/Frame |
| :--- | ---: | ---: | ---: | ---: |
| ChessCam MobileNetV4 v6 | 82/97 (84.5%) | 90.1% | 285 (2.94/game) | 0.50 |
| ChessCam MobileNetV4 v5 | 81/97 (83.5%) | 91.7% | 338 (3.48/game) | 0.48 |

<details>
<summary>Per-channel Record mode breakdown</summary>

| Channel | ChessCam MobileNetV4 v6 | ChessCam MobileNetV4 v5 |
| :--- | ---: | ---: |
| YunkerChess | 41/42 (0.02 corr/g) | 40/42 (1.69 corr/g) |
| ChessFlow | 7/13 (1.92 corr/g) | 7/13 (4.31 corr/g) |
| Anna Cramling | 14/17 (7.65 corr/g) | 13/17 (5.94 corr/g) |
| Charlotte | 2/3 (3.00 corr/g) | 2/3 (3.00 corr/g) |
| ChessBase India | 18/21 (5.29 corr/g) | 18/21 (4.81 corr/g) |
| MaDD | 0/1 (9.00 corr/g) | 1/1 (0.00 corr/g) |

</details>

### Video-Level Evaluation — Play Mode

Replayed from both White and Black sides per test game (194 game-sides across 6 channels) with `@chesscam/recorder` `PlayTracker`.

| Model | Perfect Game-Sides | Wrong Moves Sent | Unsent User Moves | Median Delay |
| :--- | ---: | ---: | ---: | ---: |
| ChessCam MobileNetV4 v6 | 151/194 (77.8%) | 10 (0.3%) | 72 (2.3%) | 1.05 s |
| ChessCam MobileNetV4 v5 | 150/194 (77.3%) | 7 (0.2%) | 67 (2.2%) | 1.05 s |

<details>
<summary>Per-channel Play mode breakdown (perfect sides, wrong / unsent moves)</summary>

| Channel | ChessCam MobileNetV4 v6 | ChessCam MobileNetV4 v5 |
| :--- | ---: | ---: |
| YunkerChess | 70/84 (0w / 17u) | 69/84 (1w / 17u) |
| ChessFlow | 15/26 (1w / 17u) | 16/26 (0w / 17u) |
| Anna Cramling | 25/34 (4w / 25u) | 25/34 (1w / 20u) |
| Charlotte | 4/6 (1w / 2u) | 4/6 (1w / 2u) |
| ChessBase India | 36/42 (4w / 9u) | 35/42 (4w / 10u) |
| MaDD | 1/2 (0w / 2u) | 1/2 (0w / 1u) |

</details>
<!-- END:EVAL_TABLES -->

### Speed

Median time per frame with LiteRT.js 2.6.0 in Chrome on a Pixel 7a's CPU (WebAssembly):

| Model | 1 thread | 4 threads |
| :--- | ---: | ---: |
| ChessCam MobileNetV4 v6 (INT8) | 218 ms | 51 ms |
| ChessCam MobileNetV4 v5 (FP16 weights) | 254 ms | 62 ms |

On a desktop CPU (AMD Ryzen 7 5800H):

| Model | 1 thread | 4 threads |
| :--- | ---: | ---: |
| ChessCam MobileNetV4 v6 (INT8) | 82 ms | 23 ms |
| ChessCam MobileNetV4 v5 (FP16 weights) | 147 ms | 43 ms |

## Training

v6 is v5 pruned, distilled back to v5's accuracy, and quantized:

1. **Pruning:** blocks 3.1–3.10 of the encoder are removed, and stage 2's expansion layers lose the 25% of their
   channels with the least effect on the output.
2. **Distillation:** 3 epochs after each pruning step, on all 15 datasets (`Split.TRAIN` only), from the DINOv3-B
   teacher's piece probabilities and v5's square positions.
3. **INT8:** each encoder stage's residual-stream channels are rescaled to the same range (exact in float), then the
   model is quantized to static INT8.

v5 was trained in two stages, both at 320 × 320:

1. **Reading the board:** 30 epochs on board crops from all 15 datasets (`Split.TRAIN` only), distilled from a DINOv3 ViT-B/16 (512 × 512) teacher.
2. **Finding the board:** a position head is added and the model fine-tuned for 13 epochs on images with known board
   corners.

<details>
<summary>Datasets</summary>

| Dataset | Train | Val | Test | Total | Source |
| :--- | ---: | ---: | ---: | ---: | :--- |
| [YunkerChess](https://huggingface.co/datasets/PBatch23888/chesscam-yunker) | 62,321 | 7,074 | 5,085 | 74,480 | Frames from 600 blitz videos by [The Yunkers' Chess & Co](https://www.youtube.com/channel/UCwaKAQ6ZGQUC8_HhOZ20Vlw), labelled from the 2D board the videos show beside the real one, keeping only frames where the position had stood still for at least half a second |
| ChessCam | 15,653 | 71 | 2,275 | 17,999 | Frames from recorded [ChessCam](https://www.chesscam.net) games, labelled by converting the app's piece boxes and board grids to FENs, leaving out pieces standing beside the board |
| [ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f) | 6,479 | 2,192 | 2,129 | 10,800 | Chess Recognition Dataset (ChessReD) by Athanasios Masouris, TU Delft (CC BY-NC-SA 4.0) |
| Synthetic | 4,527 | 140 | 333 | 5,000 | Blender renders |
| [ChessCog](https://osf.io/xf3ka/) | 4,400 | 146 | 342 | 4,888 | Rendered chess images from Georg Wölflein and Ognjen Arandjelović's ChessCog, "Determining Chess Game State from an Image" (Journal of Imaging, 2021) (CC BY 4.0) |
| [SLCC](https://huggingface.co/datasets/joelseytre/slcc) | 1,475 | 326 | 373 | 2,174 | SLCC annotations by Joël Seytre (CC BY-NC 4.0) |
| [Digitizer](https://github.com/OliverButlerSU/Realtime-Chess-Digitizer) | 1,027 | 141 | 188 | 1,356 | Webcam frames of 20 games from Oliver Butler's [Realtime-Chess-Digitizer](https://github.com/OliverButlerSU/Realtime-Chess-Digitizer) (CC0) |
| [Samryan](https://github.com/samryan18/chess-dataset) | 408 | 46 | 46 | 500 | Overhead photos from Sam Ryan and Mukund Vaidya's [chess-dataset](https://github.com/samryan18/chess-dataset) (MIT) |
| [Fenit](https://data.mendeley.com/datasets/wpp9xnbcp6/1) | 268 | 58 | 58 | 384 | Phone photos from "Annotated Image Dataset for Fenit: Automatic Chessboard Digitization and FEN Generation" (Harjanto, Oei and Susanto, Binus University; CC BY 4.0) |
| [CVChess](https://drive.google.com/drive/folders/1lxS3GpYvDLU_1a9oqzIRlNmJUSYbmGZp) | 224 | 64 | 64 | 352 | CVChess, with the labels released with ChessQueries (CC BY-NC 4.0) |
| [Charlotte](https://huggingface.co/datasets/PBatch23888/chesscam-charlotte-chess) | 2,652 | 450 | 351 | 3,453 | Frames from blitz and rapid videos by [Charlotte Chess Center](https://www.youtube.com/@charlottechesscenter), labelled from the 2D board the videos show beside the real one |
| [MaDD](https://huggingface.co/datasets/PBatch23888/chesscam-madd-chess-club) | 906 | 120 | 150 | 1,176 | Frames from club blitz and rapid videos by [Meltham and Denby Dale Chess Club](https://www.youtube.com/@MelthamandDenbyDaleChessClub), labelled the same way |
| [ChessQ Test](https://huggingface.co/datasets/joelseytre/chessq-test) | – | – | 50 | 50 | Human-reviewed photos chosen as hard but fair cases, across 15 chess-set types, viewpoints, lighting and backgrounds, by Joël Seytre (CC BY-NC 4.0) |
| **All** | **100,340** | **10,828** | **11,444** | **122,612** | |

Every crop is exactly the board region, with no margin.

</details>

<details>
<summary>Full training recipe</summary>

**Stage 1.** The encoder starts from timm's `mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k` weights (ImageNet-12k
then ImageNet-1k); the decoder starts from scratch. Batch 64, differential learning rates (decoder 1e-3, encoder 3e-4
unfrozen at epoch 2, 3 warm-up epochs), bf16 mixed precision. The loss is the cross-entropy with the labels, plus:

- the KL divergence from the DINOv3 ViT-B/16 (`vit_base_patch16_dinov3.lvd1689m`, 512 × 512) teacher's probabilities for each square (weight 1.0,
  temperature 2, scaled by its square);
- attention distillation: the student's last-layer cross-attention (its FPN-fused 20 × 20 feature-map weights) matched to the teacher's 32 × 32 patch attention (area-pooled to 20 × 20)
  by KL divergence (weight 1.0).

**Stage 2.** Batch 32, bf16 mixed precision:

1. 12 epochs with the encoder frozen: decoder, queries and piece head at learning rate 1e-4, position head at 1e-3,
   100 warm-up steps and cosine decay.
2. 1 epoch with the encoder unfrozen: half those learning rates, and a tenth of that for the encoder.

The loss is the cross-entropy with the labels, plus the KL divergence from the frozen Stage 1 model (temperature 2),
plus 0.1 × the Gaussian negative log-likelihood of each square's true centre. Positions are learnt from ChessReD
(including corners fitted by a model), ChessCog, the synthetic renders, SLCC, ChessCam's board grids, and the
training videos of YunkerChess and [ChessFlow](https://huggingface.co/datasets/PBatch23888/chesscam-chessflow). Each
epoch adds 10,000 YunkerChess crops for reading only. Images are cut at random around the board (a quarter exactly to
the board, 15% the whole image, the rest a box 1 to 3 times the board's size, which the board may run off) and turned
through random multiples of 90°.

</details>

<details>
<summary>v6 pruning, distillation and quantization recipe</summary>

**Pruning.** Seven of stage 3's blocks (3.3–3.6 and 3.8–3.10) were removed first and the model distilled; then blocks
3.1, 3.2 and 3.7 were removed and stage 2's expansion channels pruned. Each channel is scored by its mean absolute
activation times the norm of its weights in the block's projection conv, on 2,048 training crops, and each block keeps
the top 75%, rounded to a multiple of 8.

**Distillation.** Each step: 3 epochs from the previous step's weights, batch 32, AdamW at learning rate 1e-4 with
cosine decay. The loss is the KL divergence from the DINOv3-B teacher's piece probabilities (temperature 2), plus
0.5 × the cross-entropy with the labels, plus the L1 distance to v5's square positions and uncertainties. Teacher and
student see the same augmented crop, at 512 × 512 and 320 × 320.

**Quantization.** Static INT8 with litert-torch's PT2E quantizer: per-channel INT8 weights and per-tensor INT8
activations; LayerNorm, softmax, the attention matmuls and the outputs stay in float. Ranges are calibrated on 240
training images. Before quantization, each channel of stages 1 and 2's residual streams is divided by its range in
the projection BatchNorms and multiplied back in the convs that read it.

The temperature was fitted on 39 validation videos.

</details>

## Credits

The decoder is based on [ChessQueries](https://github.com/JSeytre/chessqueries) by Joël Seytre
([paper](https://arxiv.org/abs/2608.30762)). The CVChess labels and the ChessQ Test benchmark were also released with
ChessQueries.
