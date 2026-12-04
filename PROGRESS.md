# Progress: learned play-mode move scorer (TemporalMoveScorer → SymmetricSquareScorer)

Last worked on 2026-12-04. Nothing here is committed or shipped yet.

## Goal

Replace or improve `PlayTracker` (`@chesscam/recorder`), which decides when the user's move in play mode has been
made and sends it, with a small learned model. The aim: send more moves, sooner, without sending more wrong ones —
and with as few runtime magic numbers as possible.

## Where things are

| What | Where |
|---|---|
| **Chosen model (Symmetric+dt), training, replay** | `scripts/tracking_benchmark/streaming_symmetric.py` |
| **Chosen checkpoint (5,357 params, 30 KB)** | `outputs/temporal_scorer/optA_sym_dt.pt` (git-ignored) |
| v1 model, features, training, replay | `scripts/tracking_benchmark/temporal_scorer.py` |
| v1 parallel evaluator | `scripts/tracking_benchmark/eval_temporal_scorer.py` |
| v1 checkpoint (original, queen-only promo) | `models/temporal-scorer-v1.pt` (git-ignored) |
| v1 retrained with the promotion fix | `outputs/temporal_scorer/v1_promo.pt` (git-ignored) |
| Latest results and logs | `outputs/temporal_scorer/*.json` |
| Change to the current tracker's scoring | `scripts/tracking_benchmark/replay.mjs`, in `scorePlay` (next to your own uncommitted edits there) |

The work started in Antigravity's scratch folder (`~/.gemini/antigravity-cli/brain/19067bb9-…/scratch/`). Everything
needed was moved into the repo, and the v2 and sweep files there were deleted. What's left in that folder is
Antigravity's original scripts and is safe to ignore.

## Chosen model: `SymmetricSquareScorer + dt` (5,357 params, frozen `hold = 0, tau = 0.95`)

Replaces v1's 8-frame sliding window, `p_ref` EMA (`0.75` gate, `0.8/0.2`, `0.85/0.15`), 20 hand-crafted features,
`/5` and `/10` scaling divisors, `conv1`/`conv2`, and `hold = 2` streak counter with a single streaming model:

- **Per-`(square, class)` streaming GRU:** A tiny shared `GRU(8, 8)` runs continuously on every `(square, class)`
  stream `[p, log_p, dt]` (~460 params). It is 100% piece-identity invariant, learns each square/class's resting
  baseline and settling dynamics natively (no `p_ref` EMA, no `WINDOW`), and adapts to variable FPS via `dt`.
- **Candidate readout:** For each legal move (plus `"no move yet"` and `"behind"`), gathers the changed squares'
  before/after temporal states and probs, pools `other_mean` + top-5 `other_max` over unchanged squares, and scores
  with a small MLP + exact **leave-one-out `other_best`** (`topk(2)`) so close competing moves see each other.
- **Sending:** Single runtime knob **`tau = 0.95`**, **`hold = 0`** (no consecutive-frame streak counter needed).
- **Training:** 130 train games, 12 epochs, contiguous turn sequences (`stride = 1`), `fp_weight = 2.0`,
  `seq_fp_weight = 0.4` (sequence-level peak wrong-move penalty), with variable-FPS augmentation (4 fps, 2 fps, and
  random 15–55% frame drops).

### Held-out test results (78 games / 156 sides, 2,541 scorable moves)

| Tracker | Params | Setting | Perfect sides | Wrong (per 1k) | Unsent | Median delay |
|---|---:|---|---:|---:|---:|---:|
| Current `PlayTracker` (0.4.2) | — | defaults | 102/156 (65.4%) | 10 (3.9) | 165 (6.5%) | 1.85s |
| v1 + promotion fix | ~28K | `hold 2, tau 0.90` | 113/156 (72.4%) | 14 (5.5) | 87 (3.4%) | 1.00s |
| **`Symmetric+dt`** *(frozen)* | **5.4K** | **`hold 0, tau 0.95`** | **113/156 (72.4%)** | **8 (3.1)** | **80 (3.1%)** | 1.15s |
| `Symmetric+dt` *(ref only)* | 5.4K | `hold 0, tau 0.90` | 126/156 (80.8%) | 16 (6.3) | 56 (2.2%) | 0.95s |

### Validation variable-FPS robustness (`Symmetric+dt`, `hold = 0, tau = 0.95`)

| Eval FPS | Perfect sides | Wrong | Unsent | Median delay |
|---|---:|---:|---:|---:|
| 4 fps | 151/190 | 10 | 74 (2.5%) | 1.15s |
| Jittered (~2.6 fps, 35% drop) | 150/190 | 8 | 78 (2.6%) | 1.45s |
| 2 fps (`stride = 2`) | 147/190 | 9 | 85 (2.9%) | 1.50s |

### Ablation findings that led to `Symmetric+dt` (validation)

- **Streaming per-square GRU (Option A) vs per-candidate GRU without `p_ref` (Option B):** Option B collapsed to
  113/190 perfect (persistent misreads on unrelated squares kill recall without either `p_ref` or a per-square GRU).
  Option A's continuous per-square GRU learns `p_ref` natively.
- **3×3 board conv overfits:** Adding a `3×3` Conv2d over the `8×8` board pushed train `frame_acc` to 96.8% and
  doubled validation wrong moves. `1×1` (per-square) generalizes much better.
- **Three 1-factor-at-a-time wins over Option A v1 (132/190, 16 wrong, 101 unsent at `hold 2, tau 0.90`):**
  1. Leave-one-out `other_best` (`topk(2)`) instead of `c_max`: 156/190, 14 wrong, 63 unsent (`hold 2, tau 0.90`).
  2. Class-symmetric `(square, class)` GRU (5.3K params): 152/190, 15 wrong, 67 unsent, 1.00 s even at **`hold = 0`**.
  3. `seq_fp_weight = 0.4` (vs `1.0` or `0.0`): 154/190, 16 wrong, 57 unsent.
- **Pruning:** Dropping `other_max` *or* `c_mean` alone was neutral, but dropping both lost ~6 perfect sides.
- **`--use-dt` (+8 params):** Kept 4 fps accuracy at `tau = 0.95` while cutting 2 fps delay from 2.45 s → 1.50 s
  and lifting 2 fps perfect sides from 135/190 → 147/190.

## How v1 worked (superseded)

- **Candidates:** every legal move, plus "no move yet", plus "behind" (the opponent's move not yet seen).
- **Features:** 20 per candidate, for each of the last 8 frames at 4 fps. They cover how strongly the move's squares
  read as the board after the move, how much they and the other squares changed against a reference board, entropy,
  motion, the margin over the next best move, and move-type flags.
- **Network:** LayerNorm, two 1D convolutions, a GRU and a small head, giving one score per candidate. A softmax
  across candidates gives probabilities.
- **Sending:** the top move is sent when its probability is at least **tau**, and with `--hold N` it has to stay so
  for N more consecutive frames.
- **Training:** the 130 train games, 8 epochs, with an extra penalty on probability given to wrong moves
  (`fp_weight`). Tau and hold are chosen on the 95 validation games; the 78 test games are kept for the final check.

## Current results (validation, tau 0.90)

These use the benchmark's scoring, now the same for both trackers. Right, unsent, delay and perfect sides are counted
over **scorable** moves: the user's moves where the reply came 5 s or more later (`play_min_gap_s`), plus the last
move. That's 2,948 moves on validation. Wrong moves count everywhere, except **moves sent after the game's last move,
which no longer count as wrong**.

| Tracker | Perfect sides | Wrong | Unsent | Median delay |
|---|---|---|---|---|
| Current `PlayTracker` (0.4.2 defaults) | 134/190 | **12** | 189 (6.4%) | 1.9s |
| Current `PlayTracker` (0.4.2 defaults, after label/takeback audit) | 140/190 | **7** | 182 (6.2%) | 1.9s |
| v1, hold 0 | 147/190 | 25 | **83 (2.8%)** | **0.50s** |
| v1, hold 1 | 148/190 | 19 | 86 (2.9%) | 0.75s |
| **v1, hold 2** | **151/190** | **14** | 88 (3.0%) | 1.00s |
| v1 + promotion fix, hold 0 | 140/190 | 28 | 83 (2.8%) | 0.50s |
| v1 + promotion fix, hold 1 | 148/190 | 18 | 84 (2.8%) | 0.75s |
| v1 + promotion fix, hold 2 | 149/190 | 15 | 89 (3.0%) | 1.00s |
| **v1 + promotion fix, hold 2 (after label/takeback audit)** | **154/190** | **9** | **83 (2.8%)** | 1.00s |

**Takeaway:** v1 with hold 2 is nearly level with the current tracker on wrong moves (14 against 12). It beats it on
everything else: 17 more perfect sides, half the unsent moves, and half the delay. The test set hasn't been scored
with the new scoring yet.

## Findings, in the order they came

1. **v2 (v1 plus the vision model's embeddings) was worse.** It made about twice the wrong moves of v1 on validation
   and on test, probably because embedding distances pick up things specific to each video. It's dropped: the code,
   the embeddings and the files are deleted.
2. **`fp_weight` (2, 4, 8, 16) doesn't help.** It moves the model along the same wrong-against-unsent trade-off as
   tau does. **Decision: keep 2.**
3. **What v1's wrong moves are** (validation, old scoring, 18 at tau 0.98):
   - 8 were the right piece sent to a nearby wrong square, within about 1.5 s of the move: the piece was still in the
     hand, or a tall piece (king, queen, rook) read one square off. Mostly yunker, which has 3 times the wrong-move
     rate of the other channels.
   - 6 were sent before the real move, with the board reading something other than the labels say. These are likely
     label errors or the physical board differing from the online game. **Not yet checked against the video frames.**
   - 2 were the right piece sent to a wrong square, well after the move.
   - 1 was a promotion bug.
   - 1 was a move sent after the game ended.
4. **Promotion bug, fixed.** `build_candidates` kept only the queen promotion, so promotions to a rook, bishop or
   knight could never be sent correctly. All four are now candidates. Retraining with the fix changes results by
   about the level of noise.
5. **Hold, added.** It cuts v1's wrong moves almost in half (25 to 14 at hold 2), costing 0.5 s of delay.
6. **Earlier comparisons with the current tracker were wrong.** Antigravity's calibration script reported
   `PlayTracker` at 0/156 perfect and 41% unsent. The benchmark's real scoring gives 134/190 and 6.4%. v1 was also
   being scored on every move, not the scorable ones. Both now use the same scoring. Treat any older numbers as
   superseded.
7. **The current tracker's calibration is off.** With T=3.0 and floor 0.05, the expected calibration error is 0.099.
   Fitting T on validation (about 1.7) brings it to about 0.002.

## Decisions

- **Chosen model:** `SymmetricSquareScorer + dt` (`outputs/temporal_scorer/optA_sym_dt.pt`, 5,357 params) at
  **`hold = 0, tau = 0.95`** (frozen on validation, confirmed on held-out test: 8 wrong vs PlayTracker's 10 and v1's 14).
- Moves sent after the game ends aren't penalised, in either tracker's scoring.
- Use validation for choosing settings, and test only for the final comparison.

## Speed work (done)

- Building training samples runs on 8 processes: 117 s down to 18–28 s.
- The training loop pads batches by vectorised gathers and syncs with the GPU once per epoch: about 3 min down to 1.5.
- The replay runs the 8 replays of a game (2 colours × 4 taus) side by side, batches the network call, and shares work
  between identical states. Per-frame values are computed once per game. It gives identical results and is 2.4x
  faster. A validation evaluation at one tau takes about 1 minute; it was about 6.
- Profiling: about 63% is the network (compute-bound beyond about 8 frames per batch), 33% features, under 1% python-chess.
  TorchScript, a NumPy network and a faster chess library aren't worth it. torch 2.15.0 is already the newest.
- The v2 embedding extraction was limited by decoding on the CPU (720p, mostly 30–60 fps H.264). Decoding on the
  laptop GPU (NVDEC) was slower. Only about 22% of the footage, nearly all anna_cramling, is 60 fps.

## Benchmark against the app

- The app (`ChessCam`) installs `@chesscam/recorder` 0.4.2 and creates `PlayTracker({ color })` with default
  settings, as the benchmark does. It runs a 16-bit TFLite version of the v3 vision model, where the benchmark uses
  full-precision v3 probabilities. It runs at whatever frame rate the device manages, with automatic cropping; the
  benchmark uses a fixed crop at exactly 4 fps.
- **`ChessCamRecorder` has uncommitted, unreleased tracker changes** (`playTracker.ts`, `bayesianTracker.ts`,
  `beamTracker.ts`). For `PlayTracker` they drop temperature and floor and lower `evidenceWeight` from 0.4 to 0.25. If
  they're released, re-score the baseline against them.

## Next steps

1. Port `SymmetricSquareScorer + dt` (5,357 params, ~21 KB float32 weights) to TypeScript in `ChessCamRecorder`
   behind the `MoveTracker` interface, with `tau = 0.95` and `hold = 0`. Check parity against Python with `replay.mjs`,
   then release.
2. Score the unreleased `PlayTracker` changes from the `ChessCamRecorder` working copy against `Symmetric+dt`.
3. ~~Look at the video frames for the wrong moves sent before the real move (finding 3), to see whether they're label
   errors. If they are, exclude them from scoring.~~ **Done:** audited validation labels with
   `scripts/tracking_benchmark/audit_labeller/`, added per-ply `takeback_plies` support in `config.json`/scoring
   (4 plies), and fixed 8 `overlay_moves.json` files (2 wrong moves, 1 post-resignation truncation, 5 timestamp fixes).
   On `v1_promo` hold 2 this improved validation from 149/190 perfect, 15 wrong, 89 unsent to **154/190 perfect, 9 wrong,
   83 unsent** (over 2,942 scorable plies).
4. Clean up / commit `streaming_symmetric.py` (inlining the small shared helpers from `streaming_scorer.py`) and the
   `replay.mjs` scoring change.

## Commands

```bash
# Train Symmetric+dt (5,357 params), save outputs/temporal_scorer/optA_sym_dt.pt, evaluate on validation
uv run python -m scripts.tracking_benchmark.streaming_symmetric --use-dt --seq-fp-weight 0.4 \
    --out outputs/temporal_scorer/optA_sym_dt.json --taus 0.80 0.85 0.90 0.95 --holds 0 1 2

# Train v1 (superseded)
uv run python -m scripts.tracking_benchmark.temporal_scorer --out outputs/temporal_scorer/v1.json --hold 2

# Evaluate a checkpoint; add --splits validation test for the final comparison
uv run python -m scripts.tracking_benchmark.eval_temporal_scorer --ckpt models/temporal-scorer-v1.pt \
    --out outputs/temporal_scorer/eval.json --hold 2

# Current tracker on test (run.py scores test only)
uv run python -m scripts.tracking_benchmark.run --model chessq-chesscam-mnv4m-320-v3
```
