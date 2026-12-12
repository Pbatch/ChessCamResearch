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

- **Architecture:** MobileNetV4 Conv-M encoder and a 4-layer transformer decoder with 64 learned square queries, based
  on [ChessQueries](https://github.com/JSeytre/chessqueries) ([paper](https://arxiv.org/abs/2608.30762))
- **Input:** 320 × 320 (2.15 GMAC a frame)
- **Speed:** about 100 ms a frame on a Pixel 7a's CPU with LiteRT.js
- **Teacher:** distilled from a DINOv3 ViT-B/16 (`vit_base_patch16_dinov3.lvd1689m`, 512 × 512) teacher with the same ChessQueries-based decoder, trained on all 15 datasets (`Split.TRAIN` only)

## Files

| File | Format | Size |
| :--- | :--- | ---: |
| `chesscam-mobilenetv4-320-v5-cal-fp16.tflite` | LiteRT, FP16 weights with baked temperature calibration (`T = 1.8160`), for [LiteRT.js](https://ai.google.dev/edge/litert/web) on the CPU (WebAssembly) | 21.8 MB |
| `chesscam-mobilenetv4-320-v5-cal-fp32.safetensors` | PyTorch, FP32 weights with baked temperature calibration (`T = 1.8160`) and model settings in metadata | 43.3 MB |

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

The encoder is timm's `mobilenetv4_conv_medium` (`features_only`). Its stride-16 and stride-32 feature maps are
each projected to 256 channels, fused via FPN (stride-32 2× nearest-upsampled and added to stride-16, giving a single
20 × 20 grid of 400 tokens), given 2D sine position codes, and passed to a post-norm transformer decoder (4 layers,
8 heads, width 256, FFN width 512) whose 64 learned square queries attend to them. A position head
(Linear 256 → 256, GELU, Linear 256 → 3) on each decoded square gives its centre and uncertainty.

ChessCam fits a homography to the square centres (robust to squares hidden by hands) and crops to it. The board
counts as found when at least 40 of the 64 squares agree with the fit and the median uncertainty is at most 0.6 of
a square; a board too small to find that surely is looked for again in a crop around a rougher fit.

</details>

## Benchmarks

<!-- BEGIN:EVAL_TABLES -->
### Image-Level Evaluation

Format: **Exact Board % / Per-Square %** on each held-out test split (`-` indicates the model trained on that split or was not evaluated on it).

| Model | Input | Test | Video Test |
| :--- | ---: | ---: | ---: |
| ChessCam MobileNetV4 v5 (DINOv3-B teacher) | 320 × 320 | 36.0% / 95.03% | 71.3% / 99.11% |
| ChessCam MobileNetV4 v4 | 320 × 320 | 36.0% / 95.09% | 68.2% / 98.83% |
| ChessCam MobileNetV4 v3 | 320 × 320 | 32.0% / 94.28% | 57.9% / 98.06% |
| ChessQ Lite V6 | 644 × 644 | 62.0% / 98.66% | 64.4% / 97.87% |

<details>
<summary>Per-dataset test split breakdown (all 16 test splits)</summary>

| Dataset (test split) | ChessCam MobileNetV4 v5 (DINOv3-B teacher) | ChessCam MobileNetV4 v4 | ChessCam MobileNetV4 v3 | ChessQ Lite V6 |
| :--- | ---: | ---: | ---: | ---: |
| ChessQ Test (crop) | 36.0% / 95.03% | 36.0% / 95.09% | 32.0% / 94.28% | 62.0% / 98.66% |
| ChessQ Test (whole) | 20.0% / 92.31% | 22.0% / 93.28% | 12.0% / 92.22% | 62.0% / 98.81% |
| ChessReD | 87.5% / 99.75% | - | - | 98.9% / 99.98% |
| ChessCog | 84.5% / 99.72% | - | - | 98.0% / 99.97% |
| ChessCam | 54.5% / 98.84% | - | - | 33.4% / 97.11% |
| SLCC | 73.7% / 98.81% | - | - | 84.7% / 99.49% |
| CVChess | 96.9% / 99.95% | 95.3% / 99.93% | - | 100.0% / 100.00% |
| Synthetic | 37.8% / 97.92% | - | - | 41.7% / 96.80% |
| Digitizer | 75.0% / 99.46% | 77.1% / 99.53% | - | 94.1% / 99.91% |
| Fenit | 72.4% / 99.22% | 67.2% / 99.19% | - | 81.0% / 99.14% |
| Samryan | 17.4% / 97.08% | 13.0% / 95.58% | - | 37.0% / 95.21% |
| YunkerChess | 76.6% / 99.28% | 77.4% / 99.29% | 75.0% / 99.13% | 81.5% / 99.35% |
| ChessFlow | 74.7% / 99.29% | 72.8% / 99.15% | 48.0% / 98.05% | 73.0% / 98.78% |
| Anna Cramling | 55.9% / 98.09% | 52.7% / 97.63% | 40.2% / 96.07% | 47.7% / 95.93% |
| Charlotte | 89.2% / 99.73% | 89.7% / 99.74% | - | 91.7% / 99.76% |
| ChessBase India | 81.8% / 99.51% | 83.3% / 99.52% | 68.4% / 98.99% | 77.1% / 99.20% |
| MaDD | 50.0% / 98.77% | 33.3% / 97.69% | - | 15.3% / 94.21% |

</details>

### Video-Level Evaluation — Record / Upload Mode

Replayed with `@chesscam/recorder` `BeamTracker` on the 97 held-out test games across all 6 channels at 4 fps.

| Model | Perfect Games | Correct Prefix | Corrections | Misread Sq/Frame |
| :--- | ---: | ---: | ---: | ---: |
| ChessCam MobileNetV4 v5 (DINOv3-B teacher) | 81/97 (83.5%) | 91.7% | 338 (3.48/game) | 0.48 |
| ChessCam MobileNetV4 v4 | 80/97 (82.5%) | 91.2% | 239 (2.46/game) | 0.55 |
| ChessCam MobileNetV4 v3 | 73/97 (75.3%) | 87.4% | 577 (5.95/game) | 0.93 |

<details>
<summary>Per-channel Record mode breakdown</summary>

| Channel | ChessCam MobileNetV4 v5 (DINOv3-B teacher) | ChessCam MobileNetV4 v4 | ChessCam MobileNetV4 v3 |
| :--- | ---: | ---: | ---: |
| YunkerChess | 40/42 (1.69 corr/g) | 40/42 (0.50 corr/g) | 39/42 (1.64 corr/g) |
| ChessFlow | 7/13 (4.31 corr/g) | 9/13 (0.92 corr/g) | 7/13 (4.85 corr/g) |
| Anna Cramling | 13/17 (5.94 corr/g) | 13/17 (4.82 corr/g) | 10/17 (12.65 corr/g) |
| Charlotte | 2/3 (3.00 corr/g) | 2/3 (3.00 corr/g) | 2/3 (3.00 corr/g) |
| ChessBase India | 18/21 (4.81 corr/g) | 16/21 (5.29 corr/g) | 15/21 (10.38 corr/g) |
| MaDD | 1/1 (0.00 corr/g) | 0/1 (4.00 corr/g) | 0/1 (3.00 corr/g) |

</details>

### Video-Level Evaluation — Play Mode

Replayed from both White and Black sides per test game (194 game-sides across 6 channels) with `@chesscam/recorder` `PlayTracker`.

| Model | Perfect Game-Sides | Wrong Moves Sent | Unsent User Moves | Median Delay |
| :--- | ---: | ---: | ---: | ---: |
| ChessCam MobileNetV4 v5 (DINOv3-B teacher) | 150/194 (77.3%) | 7 (0.2%) | 67 (2.2%) | 1.05 s |
| ChessCam MobileNetV4 v4 | 147/194 (75.8%) | 5 (0.2%) | 74 (2.4%) | 1.05 s |
| ChessCam MobileNetV4 v3 | 123/194 (63.4%) | 12 (0.4%) | 158 (5.1%) | 1.00 s |

<details>
<summary>Per-channel Play mode breakdown (perfect sides, wrong / unsent moves)</summary>

| Channel | ChessCam MobileNetV4 v5 (DINOv3-B teacher) | ChessCam MobileNetV4 v4 | ChessCam MobileNetV4 v3 |
| :--- | ---: | ---: | ---: |
| YunkerChess | 69/84 (1w / 17u) | 73/84 (0w / 13u) | 67/84 (2w / 21u) |
| ChessFlow | 16/26 (0w / 17u) | 12/26 (0w / 17u) | 10/26 (0w / 33u) |
| Anna Cramling | 25/34 (1w / 20u) | 23/34 (2w / 29u) | 15/34 (4w / 75u) |
| Charlotte | 4/6 (1w / 2u) | 4/6 (1w / 1u) | 3/6 (3w / 2u) |
| ChessBase India | 35/42 (4w / 10u) | 35/42 (2w / 10u) | 28/42 (3w / 21u) |
| MaDD | 1/2 (0w / 1u) | 0/2 (0w / 4u) | 0/2 (0w / 6u) |

</details>
<!-- END:EVAL_TABLES -->

### Speed

Median time per frame with LiteRT.js 2.6.0 in Chrome on a cool Pixel 7a's CPU (WebAssembly, 8 threads):

| Model | Time per frame |
| :--- | ---: |
| ChessCam MobileNetV4 v3 | 103 ms |

## Training

Two stages, both at 320 × 320:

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

## Credits

The decoder is based on [ChessQueries](https://github.com/JSeytre/chessqueries) by Joël Seytre
([paper](https://arxiv.org/abs/2608.30762)). The CVChess labels and the ChessQ Test benchmark were also released with
ChessQueries.
