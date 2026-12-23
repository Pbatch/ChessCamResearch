# Upload / Record Mode Neural Tracking A/B Results

Last updated: 2026-12-06.
**Split hygiene:** All model/hyperparameter tuning was done on the **95-game validation split** (trained on the 130-game train split). On 2026-12-06, we ran a single frozen one-shot check on the **78-game held-out test split** (Section 2 below).

All comparisons use the **folded-temperature** vision probabilities (`T = 1.7798`, matching `models/chessq-mnv4-conv-m-320-v3-cal-fp32.safetensors`, with `floor = 0.0` in `BayesianTracker`).

---

## 1. Validation Results (95 games)

| Variant | Neural Params | Tracker / Beam Settings | Perfect | Prefix% | Edits | Capped Edits |
|---|---:|---|---:|---:|---:|---:|
| `A1` Folded-temp baseline | — | `T=1.78, f=0, w=1.25` / `W=4, m=37.5, h=10s` | 77/95 | 89.00% | 449 | 149 |
| `B1b` BiGRU class denoiser | 1,066 | `T=1, f=0, w=3.5` / `W=4, m=37.5, h=10s` | 58/95 | 79.83% | 759 | 269 |
| `B1b` BiGRU class denoiser | 1,066 | `T=1, f=0, w=5.0` / `W=4, m=37.5, h=10s` | 60/95 | 77.10% | 890 | 279 |
| `B1c` ±1-frame `Conv1d` filter (10× fast-move weight) | 293 | `T=1, f=0, w=2.0` / `W=4, m=37.5, h=10s` | 76/95 | 87.80% | 470 | 156 |
| `C2+` BiGRU gate + lag features (`k=1,2,4`) | 4,337 | `T=1, f=0, w=1.5` / `W=4, m=37.5, h=10s` | 77/95 | 86.43% | 484 | 142 |
| `F2a` Drop `horizon=10s` only | — | `T=1.78, f=0, w=1.25` / `W=4, m=37.5, h=∞` | 77/95 | 89.00% | 443 | 149 |
| `F2b` Wider beam + drop `horizon` | — | `T=1.78, f=0, w=1.25` / `W=8, m=37.5, h=∞` | 77/95 | 89.00% | 430 | 145 |
| `F2c` Upload beam (`W=8, m=60, h=∞`) | — | `T=1.78, f=0, w=1.25` / `W=8, m=60, h=∞` | 77/95 | 89.00% | 374 | 134 |
| `C2` 6-feature BiGRU reliability gate (`max_g=1.5`) | 4,017 | `T=1, f=0, w=1.25` / `W=4, m=37.5, h=10s` | 78/95 | 89.89% | 405 | 124 |
| **`C2` + `F2c` (best so far)** | **4,017** | **`T=1, f=0, w=1.25` / `W=8, m=60, h=∞`** | **79/95** | **90.14%** | **334** | **118** |
| `C2_bidir_g2` (`max_g=2.0`, `w=1.0`) | 4,017 | `T=1, f=0, w=1.0` / `W=8, m=60, h=∞` | 76/95 | 88.13% | 394 | 138 |
| `C2_causal_g2` (`max_g=2.0`, `w=1.0`, live Record) | 2,097 | `T=1, f=0, w=1.0` / `W=8, m=60, h=∞` | 75/95 | 87.67% | 396 | 135 |
| `C2` + `F2d` wider beam (`W=16, m=100, h=∞`) | 4,017 | `T=1, f=0, w=1.25` / `W=16, m=100, h=∞` | 79/95 | 90.02% | 359 | 121 |
| `C2` + `F2d` (`W=16, m=100, thr=0.98`) | 4,017 | `T=1, f=0, w=1.25, thr=0.98` / `W=16, m=100, h=∞` | 79/95 | 90.68% | 348 | 115 |
| `C3` Spatial 3×3 Conv2d + edge/corner + BiGRU (`max_g=1.5`) | 5,105 | `T=1, f=0, w=1.25` / `W=8, m=60, h=∞` | 78/95 | 89.79% | 373 | 125 |
| `C3` Spatial + BiGRU (`w=1.5`) | 5,105 | `T=1, f=0, w=1.5` / `W=8, m=60, h=∞` | 79/95 | 90.19% | 365 | 118 |
| `C2_mlp6_local` Stateless 6-feat MLP (`max_g=1.5`, no GRU) | 401 | `T=1, f=0, w=1.25` / `W=8, m=60, h=∞` | 77/95 | 89.47% | 384 | 141 |
| `C2_mlp6_local` Stateless 6-feat MLP (`w=1.5`) | 401 | `T=1, f=0, w=1.5` / `W=8, m=60, h=∞` | 78/95 | 89.71% | 352 | 126 |
| `C2_mlp5_causal` Stateless 5-feat causal MLP (`max_g=1.5`) | 385 | `T=1, f=0, w=1.25` / `W=8, m=60, h=∞` | 77/95 | 89.47% | 389 | 135 |

*(1 of the remaining 16 non-perfect validation games is a known takeback ply: `yunker/49M5y31RQKs` ply 99, listed in `scripts/tracking_benchmark/config.json` under `takeback_plies`.)*

---

## 2. Held-Out Test Results (78 games — one-shot frozen check, 2026-12-06)

Frozen `C2` (`outputs/upload_ab/C2_gate_bigru.pt`) vs. `F2c` alone vs. `A1` baseline (`outputs/upload_ab/test_eval_78.json`):

| Variant | Neural Params | Tracker / Beam Settings | Perfect | Prefix% | Edits | Capped Edits |
|---|---:|---|---:|---:|---:|---:|
| `A1` Folded-temp baseline | — | `T=1.78, f=0, w=1.25` / `W=4, m=37.5, h=10s` | 56/78 | 87.43% | 390 | 145 |
| **`F2c` Upload beam alone (winner)** | **—** | **`T=1.78, f=0, w=1.25` / `W=8, m=60, h=∞`** | **58/78** | **88.34%** | **366** | **124** |
| `C2` + default beam | 4,017 | `T=1, f=0, w=1.25` / `W=4, m=37.5, h=10s` | 56/78 | 86.62% | 454 | 139 |
| `C2` + `F2c` | 4,017 | `T=1, f=0, w=1.25` / `W=8, m=60, h=∞` | 56/78 | 86.74% | 402 | 128 |

**Key finding on held-out test:**
- **`F2c` alone (`W=8, m=60, h=∞`) generalized cleanly:** `+2` perfect games (`56 → 58/78`), `+0.91%` prefix, `-24` edits (`-6%`), `-21` capped edits (`-14.5%`), with zero neural weights.
- **`C2` did NOT beat `F2c` out-of-sample:** Even though `C2`'s gate calibration generalized identically (`RIGHT=1.317, WRONG=0.947` on test vs. `1.320 / 0.940` on val), it regressed `BeamTracker` vs. `F2c` alone (`58 → 56/78`, `366 → 402` edits, `124 → 128` capped). It fixed 2 games (`t1myUy291y8`, `l9ZMT-4A-c0`) but broke 4 previously perfect games (`3dsLvQaEF2c: 0→39`, `KcDWB0dvoGo: 0→4`, `ZhDyE87HTPU: 0→1`, `uFcrlw0z4us: 0→1`). **Do not ship `C2` in `@chesscam/recorder`.**

---

## 2. Key Lessons Learned (Play Mode → Upload Mode)

1. **Confidence gating beats class-probability denoising before `BeamTracker`:**
   - Unconditional temporal denoising (`B1b`, BiGRU over `[p, log_p, ent]`) slashed validation still-frame NLL by 28% (`0.0409 → 0.0294`) and misreads/frame by 24% (`0.647 → 0.494`), **yet tanked `BeamTracker`** (`77/95 → 60/95`).
   - Root cause: 10/10 top regressions were fast blitz captures/recaptures (`0.0–1.4s` gap) smeared out by the BiGRU.
   - **Solution (`C2`):** Predict a scalar per-`(frame, square)` reliability gate `g(t, q) > 0` from 6 simple piece-identity-invariant features (`[ent, max_p, l1_prev, l1_next, board_ent, board_mot]`) and output:
     $$p_{\text{gated}}(t, q, c) = \text{softmax}\big(g(t, q) \cdot \log p_{\text{cal}}(t, q, c)\big)$$
   - Preserves argmax on every frame (zero fast-capture smearing, zero regressions on passing games), quiets occluded/glitchy squares (`mean g = 1.32` on right squares vs. `0.94` on wrong squares), runs **once per video** outside the beam, and uses **4,017 params (~16 KB float32)**.
   - Adding hand-crafted lag-agreement features (`C2+`) hurt by over-gating fast moves — simpler features generalized better.

2. **Upload mode genuinely needs 2-ply `(move1, move2)` hypotheses:**
   - Direct port of Play mode's 1-ply `SymmetricSquareScorer` (`B2`, 7,390 params, trained with a `mismatch` head for beam pruning) failed immediately on fast openings where two moves appear on the same 4 fps frame (e.g. `yunker/-3c6f3k0_7c`, where `1. e4 c6` both landed on `t = 13.0s`). Seeing `c7/c6` change alongside `e2/e4` caused the 1-ply scorer's `other_max` to reject `e4` (`p = 0.008`).
   - Keeping `BeamTracker` + `BayesianTracker`'s 2-ply `(move1, move2)` pairs avoids this completely.

3. **Upload mode should not inherit Record mode's `horizon = 10s` — and `F2c` (`W=8, m=60, h=∞`) is already saturated:**
   - Dropping `horizon = 10s` and widening to `W = 8, margin = 60` (`F2c`) cut total edits by 17% on its own and stacked directly with `C2` (`-26%` total edits: `449 → 334`, `-21%` capped edits: `149 → 118`).
   - Further widening (`F2d`: `W = 12/16/24`, `margin = 100/150`) did not rescue any additional games (`79/95` ceiling, edits `338–359`).

4. **The BiGRU in `C2` is genuinely load-bearing (stateless MLP and spatial Conv2d both underperform):**
   - Replacing the BiGRU with a stateless 6-feature MLP (`C2_mlp6_local`, 401 params) collapsed right-vs-wrong gate separation by 4× (`1.32 vs 0.94` → `1.19 vs 1.09`) and regressed to `77/95` (`384` edits at `w=1.25`, `78/95` / `352` edits at `w=1.5`) — barely ahead of `F2c` alone. Causal stateless `C2_mlp5_causal` (`77/95`, `389` edits) added nothing over `F2c`.
   - Adding a 3×3 spatial `Conv2d` + edge/corner indicators (`C3`, 5,105 params) also weakened separation (`WRONG` gate `0.94 → 0.993`) and regressed (`78/95`, `373` edits at `w=1.25`).
   - Multi-frame per-square temporal context in the BiGRU is what distinguishes brief move transitions from sustained hand occlusions.

---

## 3. Remaining Failure Breakdown (17 games on `C2` + default beam)

1. **Vision blind spot on edge/corner square → skipped 1–2 plies → permanent derailment (6 games):**
   `anna_cramling/3bdRHu1CGWo` (`h3`, ed=65), `chessbase_india/zCbj1Kj3us8` (`Rad8`, ed=60), `anna_cramling/IJ0bmZUaOs4` (`Ne2, Ne7`, ed=53), `chessflow/HPF_nmJH7oY` (`h3`, ed=51), `anna_cramling/kaumee1cnBI` (`Rxa8, Qxa8`, ed=39), `anna_cramling/v0_2EX27pRo` (`Kh1`, ed=7).
2. **Hallucinated move bursts during heavy occlusion (3 games):**
   `anna_cramling/dXAztTDwOKM` (ed=20), `anna_cramling/uRQjcqUn8Hg` (ed=14), `yunker/_0ZnLwcHKFY` (ed=5).
3. **Single-piece or adjacent-square confusion (7 games):**
   `anna_cramling/EPxI_40EEaw` (`exd5` vs `Nxd5`, ed=54), `anna_cramling/nZZ5_4acw2Q` (`Bg4` vs `Qg4`, ed=15), `yunker/qZmRifM1kaY` (`Rcb7` vs `Rbb7`, ed=7), `chessflow/5cdfrg6QPzU` (`Rd5+` vs `Rd1`, ed=6), `yunker/6h7ND0jok5I` (`Ra1` vs `Rb1`, ed=4), `chessflow/lOWQ_oL-syk` (`Re7` vs `Re5`, ed=3), `yunker/GZxBLKTqPO0` (`Kc6` vs `Kd6`, ed=1).
4. **Known takeback in ground truth (1 game):**
   `yunker/49M5y31RQKs` (ply 99, ed=1).

---

## 4. Saved Artifacts & Checkpoints (git-ignored under `outputs/upload_ab/`)

- `outputs/upload_ab/baselines_val.json` — `A0` / `A1` folded-temp validation sweep.
- `outputs/upload_ab/C2_gate_bigru.pt` & `.json` — winning 6-feature `SquareReliabilityGate` (4,017 params, `max_g = 1.5`).
- `outputs/upload_ab/C2_dt_gate.pt`, `C2_dt_gate_weights.json`, & `C2_dt_varfps_val.json` — variable-FPS `SquareReliabilityGate(use_dt=True)` (4,081 params, ~15.94 KB float32) trained with 4/2/1 fps + random-drop augmentation.
- `outputs/upload_ab/C2_plus_F2.json` — combined `C2 + F2c` validation results (`79/95`, 334 edits, 118 capped edits).
- `outputs/upload_ab/C2plus_gate.pt` & `.json` — `C2+` lag-feature ablation.
- `outputs/upload_ab/B1b_bigru_d8.pt` & `.json` — BiGRU class denoiser ablation.
- `outputs/upload_ab/B1c_conv3.pt` & `.json` — ±1-frame Conv1d ablation.
- `outputs/upload_ab/B2_bidir_beam.pt` — 1-ply `UploadSymmetricScorer` checkpoint.

### Variable-FPS (`dt`) Validation Benchmark (95 games, `F2c` beam `W=8, m=60, h=∞`)

| Regime | `A1` (no gate) | `C2` (fixed 4 fps) | `C2+dt` (4,081 params) |
|---|---|---|---|
| **4 fps** (native) | 77/95 · 89.00% · 399 ed (139 cap) | 79/95 · 90.14% · 334 ed (118 cap) | **79/95** · 90.05% · **320 ed** (122 cap) |
| **2 fps** (stride 2) | 77/95 · 89.50% · 430 ed (147 cap) | 76/95 · 89.11% · 410 ed (139 cap) | **77/95** · **89.63%** · **377 ed** (**124 cap**) |
| **1 fps** (stride 4) | 62/95 · 79.35% · 953 ed (276 cap) | 53/95 · 73.48% · 1,058 ed (323 cap) | 61/95 · **80.63%** · **777 ed** (**275 cap**) |
| **Irregular** (35% drop) | 73/95 · 86.77% · 508 ed (163 cap) | 68/95 · 84.06% · 545 ed (203 cap) | 71/95 · 86.14% · **467 ed** (**159 cap**) |

### `F2c` Alone Variable-FPS (`dt`) Verification

- **Validation `dt` scaling sweep (95 games, `outputs/upload_ab/F2c_dt_exp_val.json`):** `@chesscam/recorder`'s built-in linear `evidenceWeight * steps` (`dt_exp = 1.0`) beat `dt_exp = 0.5` and `0.0` in every non-4fps regime (`2 fps`: `78/95` vs `77`/`75`; `1 fps`: `61/95` vs `56`/`48`; `35%` drop: `71/95` vs `70`/`68`).
- **Held-out test split (78 games, `outputs/upload_ab/F2c_dt_test.json`, `dt_exp = 1.0`):**

| Regime | Perfect | Prefix% | Edits | Capped Edits |
|---|---:|---:|---:|---:|
| **4 fps** (native) | **58/78** | 88.34% | **366** | 124 |
| **2 fps** (stride 2) | **58/78** | **88.62%** | 395 | **117** |
| **Irregular** (35% drop) | **58/78** | 87.87% | 381 | 128 |
| **1 fps** (stride 4) | 43/78 | 74.64% | 672 | 240 |

- `outputs/upload_ab/F2d_beam_sweep.json` — wider beam / margin / tracker-knob sweep on `C2`.
- `outputs/upload_ab/F2c_dt_exp_val.json` & `F2c_dt_test.json` — `F2c` alone variable-FPS `dt` scaling validation sweep and held-out 78-game test check.
- `outputs/upload_ab/C3_spatial_gate.pt` & `.json` — 3×3 spatial Conv2d + edge/corner BiGRU ablation.
- `outputs/upload_ab/C2_mlp6_local.pt`, `C2_mlp5_causal.pt` & `C2_mlp_ablation.json` — stateless local MLP ablations.
- `outputs/upload_ab/test_eval_78.json` — one-shot frozen 78-game held-out test evaluation (`A1` vs `F2c` vs `C2` vs `C2+F2c`).

Experiment scripts live in this conversation's scratch folder:
`~/.gemini/antigravity-cli/brain/02782e81-d458-41f6-9c96-1b7626e013f7/scratch/`
(`upload_gate_ab.py`, `upload_c2_ablation_and_test.py`, `upload_denoiser_ab.py`, `upload_sharp_filter_ab.py`, `upload_neural_beam_ab.py`).

---

## 5. Next Steps

1. **Ship `F2c` (`W=8, margin=60, horizon=∞`) for Upload mode:** Verified on both validation (`-17%` edits, `-10%` capped) and held-out test (`56 → 58/78` perfect, `-14.5%` capped edits), with zero neural weights. Do **not** ship `C2`.
2. **Focus next work directly on the dominant failure mode (Bucket 1 — 67% of remaining validation edits):** Vision blind spots on edge/corner squares (`h3`, `Rad8`, `Ne2/Ne7`, `Rxa8/Qxa8`) cause a skipped ply, and once 2 more plies are played, the true board is 3 plies away — outside `BayesianTracker`'s 2-ply lookahead — causing permanent derailment. Prototype an **Upload-mode derailment resync / 3-ply gap-bridging** pass (developed strictly on validation).
