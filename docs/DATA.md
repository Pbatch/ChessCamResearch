# Data

Ideas for more training data, and what the error analysis of v6 (December 2026) says about where data would help.

## Current Data

147,563 `Split.TRAIN` images across 15 datasets, 77% of them video frames:

| Dataset | TRAIN images | v6 TEST boards |
| :--- | ---: | ---: |
| yunker | 62,321 | 78% |
| chessbase_india | 19,195 | 83% |
| chesscam | 15,653 | 52% |
| anna_cramling | 14,216 | 55% |
| chessflow | 13,812 | 71% |
| chessred | 6,479 | 89% |
| synthetic | 4,527 | 47% |
| chesscog | 4,400 | 88% |
| charlotte_chess | 2,652 | 89% |
| slcc | 1,475 | 77% |
| digitizer | 1,027 | 78% |
| madd_chess_club | 906 | 45% |
| samryan | 408 | 24% |
| fenit | 268 | 72% |
| cvchess | 224 | 98% |

ChessQ has no TRAIN split, so phone photos like ChessQ Test, the closest benchmark to the app's input, are not
represented in training at all.

## What the Errors Say

- **ChessQ Test is the largest gap.** v6 gets 27% of boards right. The DINOv3-B teacher (512 px), trained on the same
  data, gets 50%. ChessQ Lite V6 (ViT-S, 644 px, trained on undisclosed data) gets 62%. Capacity and resolution close
  part of the gap; in-domain data is the most likely explanation for the rest.
- **Small datasets do worst:** samryan (408 images) 24%, madd_chess_club (906) 45%. Dataset difficulty differs too, so
  this is suggestive, not proof.
- **Low-resolution video is limited by pixels, not data volume.** anna_cramling has 14k TRAIN images and is still at 55%.
  Its crops are about 455 × 231 px. Errors there persist across frames of the same position (70–80% of wrong squares
  are still wrong in the next labelled frame) and are often confident.
- **More epochs on the same data don't help:** 6 epochs of distillation did not beat 3.

## Ideas

### New Video Sources

Candidates for `camera_chess/videos/sources.py`. The pipeline labels 3D board crops from a synced 2D overlay
(`make_training_data.py`), so each needs an on-screen 2D board that follows the game:

| Source | URL |
| :--- | :--- |
| @CoffeeChess (channel) | https://www.youtube.com/@CoffeeChess/videos |
| @nyhchess (channel) | https://www.youtube.com/@nyhchess |
| Eric Rosen (video) | https://www.youtube.com/watch?v=Exq2qxTL0rg |
| Ramirez (video) | https://www.youtube.com/watch?v=yKIP62HLPrI |
| Belenkaya (video) | https://www.youtube.com/watch?v=oYEA50DT3aM |

To check for each: a 2D overlay (or a PGN that can be synced instead), how much of the frame the board fills, the camera
angle, and the board and piece styles, which should differ from the existing sources. Single videos add little volume
but may add new sets, boards and angles.

`harvest.py` downloads at up to 720p, which is why video crops are only about 230–330 px tall. Where a source has
1080p, downloading at 1080p would give about 1.5× the pixels per square, which matters for the pawn and piece-type
confusions that dominate the errors.

### In-Domain Phone Photos

A few hundred photos of real boards taken with a phone, as a new TRAIN source. The distillation loss only needs the
teacher's predictions, so unlabelled photos already help close v6's gap to the teacher. A labelled subset would also
give a VAL set in this domain. Sources: own photos, or app users' images with their consent.

### Teacher Pseudo-Labels on Unlabelled Frames

Videos without a 2D overlay can still be used for distillation, by taking frames from them and training on the
teacher's predictions. This widens the pool of channels beyond those with an overlay. It needs a confidence filter,
since the teacher gets 50% of ChessQ Test boards wrong.

### Hard Examples

Most errors are a pawn missed or invented (about half), or the wrong piece type of the right colour (B↔P, N↔B, Q↔K).
Positions with many bishops, queens and kings next to pawns, or with pawns behind taller pieces, are worth sampling
more often, from new sources or by reweighting existing frames.

### Label Audit

A third of v6's video errors have confidence above 0.95. Some may be label errors, such as frames caught mid-move.
Reviewing a sample of them, with the squares drawn on the crop, would show how much of the video error is label noise.
More data would not fix that, but cleaning labels would.

## Deciding Whether More Data Will Pay Off

A learning curve: train the usual recipe on 50% of each dataset's TRAIN images, keeping all 15 datasets (AGENTS.md),
and compare with 100%. A large drop means more data will help; a flat curve means it won't, and the effort is better
spent on resolution or capacity. One Modal run, about 20 minutes.
