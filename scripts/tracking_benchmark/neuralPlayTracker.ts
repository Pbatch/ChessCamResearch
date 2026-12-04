/**
 * TypeScript implementation of SymmetricSquareScorer (+ dt) behind @chesscam/recorder's MoveTracker interface.
 *
 * - 5,357 float32 parameters (~21 KB raw), 100% piece-identity & square-order invariant.
 * - No p_ref EMA, no sliding window, no conv layers, no hand-crafted feature scaling.
 * - Single runtime knob: `tau` (default 0.95) and optional `hold` (default 0).
 * - Variable-FPS native via `dt` (seconds since previous frame).
 */

import { GameBoard, makeBoard, makeSan, type BeamMove, type Color, type MoveTracker, type Piece, type Position } from "@chesscam/recorder";

const NUM_SQUARES = 64;
const NUM_LABELS = 13;
const EMPTY = 12; // ["b","k","n","p","q","r","B","K","N","P","Q","R","."].indexOf(".")
const PIECE_ROLES = ["bishop", "king", "knight", "pawn", "queen", "rook"] as const;
const EPS = 1e-6;
const LN_EPS = 1e-5;
const D_CELL = 8;
const D_SQ = 16;
const D_OTHER = 4;
const D_CHG = 24;
const D_CAND = 32;
const D_HEAD = 16;

export interface ExportedTensor {
  shape: number[];
  data_b64: string;
}

export interface SymmetricWeightsJson {
  format: string;
  use_dt: boolean;
  default_tau: number;
  default_hold: number;
  total_params: number;
  tensors: Record<string, ExportedTensor>;
}

export interface NeuralPlayOptions {
  color?: Color | null;
  tau?: number;
  hold?: number;
}

interface Candidate {
  san: string | null;
  kind: 0 | 1 | 2; // 0=root, 1=behind, 2=move
  isSpecial: number; // 0 or 1
  sq: number[]; // length 0..4
  lbl: number[]; // length 0..4
}

interface DecodedWeights {
  useDt: boolean;
  cellInW: Float32Array;
  cellInB: Float32Array;
  gruWih: Float32Array;
  gruWhh: Float32Array;
  gruBih: Float32Array;
  gruBhh: Float32Array;
  sqBoardW: Float32Array;
  sqBoardB: Float32Array;
  sqBoardLnW: Float32Array;
  sqBoardLnB: Float32Array;
  otherProjW: Float32Array;
  otherProjB: Float32Array;
  chgW: Float32Array;
  chgB: Float32Array;
  chgLnW: Float32Array;
  chgLnB: Float32Array;
  candW: Float32Array;
  candB: Float32Array;
  candLnW: Float32Array;
  candLnB: Float32Array;
  head0W: Float32Array;
  head0B: Float32Array;
  headLnW: Float32Array;
  headLnB: Float32Array;
  head3W: Float32Array;
  head3B: Float32Array;
}

function decodeBase64F32(b64: string): Float32Array {
  const buf = Buffer.from(b64, "base64");
  const out = new Float32Array(buf.byteLength / 4);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  for (let i = 0; i < out.length; i++) {
    out[i] = view.getFloat32(i * 4, true);
  }
  return out;
}

function decodeWeights(json: SymmetricWeightsJson): DecodedWeights {
  const t = (name: string) => decodeBase64F32(json.tensors[name].data_b64);
  return {
    useDt: json.use_dt,
    cellInW: t("cell_in.0.weight"),
    cellInB: t("cell_in.0.bias"),
    gruWih: t("cell_gru.weight_ih_l0"),
    gruWhh: t("cell_gru.weight_hh_l0"),
    gruBih: t("cell_gru.bias_ih_l0"),
    gruBhh: t("cell_gru.bias_hh_l0"),
    sqBoardW: t("sq_board.0.weight"),
    sqBoardB: t("sq_board.0.bias"),
    sqBoardLnW: t("sq_board.1.weight"),
    sqBoardLnB: t("sq_board.1.bias"),
    otherProjW: t("other_proj.weight"),
    otherProjB: t("other_proj.bias"),
    chgW: t("chg_mlp.0.weight"),
    chgB: t("chg_mlp.0.bias"),
    chgLnW: t("chg_mlp.1.weight"),
    chgLnB: t("chg_mlp.1.bias"),
    candW: t("cand_mlp.0.weight"),
    candB: t("cand_mlp.0.bias"),
    candLnW: t("cand_mlp.1.weight"),
    candLnB: t("cand_mlp.1.bias"),
    head0W: t("head.0.weight"),
    head0B: t("head.0.bias"),
    headLnW: t("head.1.weight"),
    headLnB: t("head.1.bias"),
    head3W: t("head.3.weight"),
    head3B: t("head.3.bias"),
  };
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error ~1.5e-7)
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) *
      Math.exp(-ax * ax);
  return sign * y;
}

const INV_SQRT2 = 1.0 / Math.SQRT2;
function gelu(x: number): number {
  return 0.5 * x * (1.0 + erf(x * INV_SQRT2));
}

function sigmoid(x: number): number {
  return 1.0 / (1.0 + Math.exp(-x));
}

function linearLayerNormGelu(
  inp: Float32Array,
  inDim: number,
  w: Float32Array,
  b: Float32Array,
  lnW: Float32Array,
  lnB: Float32Array,
  out: Float32Array,
  outOffset: number,
  outDim: number,
): void {
  let mean = 0;
  for (let o = 0; o < outDim; o++) {
    let sum = b[o];
    const row = o * inDim;
    for (let i = 0; i < inDim; i++) {
      sum += w[row + i] * inp[i];
    }
    out[outOffset + o] = sum;
    mean += sum;
  }
  mean /= outDim;
  let variance = 0;
  for (let o = 0; o < outDim; o++) {
    const d = out[outOffset + o] - mean;
    variance += d * d;
  }
  const invStd = 1.0 / Math.sqrt(variance / outDim + LN_EPS);
  for (let o = 0; o < outDim; o++) {
    const normed = (out[outOffset + o] - mean) * invStd * lnW[o] + lnB[o];
    out[outOffset + o] = gelu(normed);
  }
}

function pieceToLabel(piece: Piece): number {
  return (piece.color === "white" ? 6 : 0) + PIECE_ROLES.indexOf(piece.role as (typeof PIECE_ROLES)[number]);
}

function labelsOf(position: Position): Int32Array {
  const out = new Int32Array(NUM_SQUARES);
  for (let sq = 0; sq < NUM_SQUARES; sq++) {
    const piece = position.board.get(sq);
    out[sq] = piece === undefined ? EMPTY : pieceToLabel(piece);
  }
  return out;
}

export class NeuralPlayTracker implements MoveTracker {
  readonly #w: DecodedWeights;
  #color: Color | null;
  readonly #tau: number;
  readonly #hold: number;

  // Persistent per-(square, class) GRU hidden state: (64 * 13 * D_CELL)
  readonly #hCell = new Float32Array(NUM_SQUARES * NUM_LABELS * D_CELL);
  #lastTimeMs: number | null = null;

  // Current tracked game state
  #knownMoves: string | null = null;
  #startFen = "";
  #turn: Color = "white";
  #root = new Int32Array(NUM_SQUARES);
  #candidates: Candidate[] = [];
  #hasBehind = false;
  #done = false;
  #streak = 0;
  #streakSan: string | null = null;

  // Reusable scratch buffers (zero per-frame allocations in hot loop)
  readonly #xCell = new Float32Array(D_CELL);
  readonly #gi = new Float32Array(3 * D_CELL);
  readonly #gh = new Float32Array(3 * D_CELL);
  readonly #sqIn = new Float32Array(D_CELL + 3);
  readonly #sqState = new Float32Array(NUM_SQUARES * D_SQ);
  readonly #sqSumAll = new Float32Array(D_SQ);
  readonly #otherFeat = new Float32Array(NUM_SQUARES * D_OTHER);
  readonly #chgIn = new Float32Array(D_CELL * 2 + 6);
  readonly #chgOut = new Float32Array(D_CHG);
  readonly #chgMean = new Float32Array(D_CHG);
  readonly #chgMin = new Float32Array(D_CHG);
  readonly #chgSqSum = new Float32Array(D_SQ);
  readonly #candIn = new Float32Array(D_CHG * 2 + D_SQ + D_OTHER + 4);
  readonly #headIn = new Float32Array(D_CAND * 3);
  readonly #headHidden = new Float32Array(D_HEAD);

  constructor(weights: SymmetricWeightsJson, options: NeuralPlayOptions = {}) {
    this.#w = decodeWeights(weights);
    this.#color = options.color ?? null;
    this.#tau = options.tau ?? weights.default_tau;
    this.#hold = options.hold ?? weights.default_hold;
  }

  setColor(color: Color | null): void {
    this.#color = color;
  }

  reset(): void {
    this.#hCell.fill(0);
    this.#lastTimeMs = null;
    this.#knownMoves = null;
    this.#done = false;
    this.#streak = 0;
    this.#streakSan = null;
  }

  /**
   * `update`: 64x13 piece probabilities (square order a1..h8, label order b..R,.),
   * `now`: timestamp in ms, `game`: TrackedGame from @chesscam/recorder.
   */
  update(update: number[][], now: number, game: { moves: string; start: string; fromOpponent?: boolean }): BeamMove | null {
    if (this.#knownMoves === null || game.start !== this.#startFen || game.moves !== this.#knownMoves) {
      this.#restart(game);
    }

    const dt =
      this.#lastTimeMs === null ? 0.0 : Math.min(Math.max((now - this.#lastTimeMs) / 1000.0, 0.0), 2.0);
    this.#lastTimeMs = now;

    // 1. Always step the per-(square, class) streaming GRU so visual memory stays continuous
    this.#stepCells(update, dt);

    const waiting = this.#done || (this.#color !== null && this.#turn !== this.#color);
    const C = this.#candidates.length;
    if (waiting || C <= 1) {
      this.#streak = 0;
      this.#streakSan = null;
      return null;
    }

    // 2. Score all candidates and pick best legal move
    const probs = this.#scoreCandidates(update);
    const moveStart = this.#hasBehind ? 2 : 1;
    if (moveStart >= C) {
      return null;
    }
    let bestIdx = moveStart;
    for (let i = moveStart + 1; i < C; i++) {
      if (probs[i] > probs[bestIdx]) {
        bestIdx = i;
      }
    }

    if (probs[bestIdx] < this.#tau) {
      this.#streak = 0;
      this.#streakSan = null;
      return null;
    }

    const san = this.#candidates[bestIdx].san!;
    this.#streak = san === this.#streakSan ? this.#streak + 1 : 1;
    this.#streakSan = san;
    if (this.#streak <= this.#hold) {
      return null;
    }

    this.#streak = 0;
    this.#streakSan = null;
    this.#done = true;

    const board = makeBoard({ moves: this.#knownMoves!, start: this.#startFen });
    const times: (number | null)[] = board.history.map(() => null);
    board.playSan(san);
    times.push(now);
    this.#knownMoves = board.moves;
    return { board, times };
  }

  #stepCells(update: number[][], dt: number): void {
    const w = this.#w;
    const cellInW = w.cellInW;
    const cellInB = w.cellInB;
    const gruWih = w.gruWih;
    const gruWhh = w.gruWhh;
    const gruBih = w.gruBih;
    const gruBhh = w.gruBhh;
    const inDim = w.useDt ? 3 : 2;
    const hCell = this.#hCell;
    const xCell = this.#xCell;
    const gi = this.#gi;
    const gh = this.#gh;

    for (let sq = 0; sq < NUM_SQUARES; sq++) {
      const row = update[sq];
      for (let lbl = 0; lbl < NUM_LABELS; lbl++) {
        const p = row[lbl];
        const lp = Math.log(p > EPS ? p : EPS);
        for (let d = 0; d < D_CELL; d++) {
          const wOff = d * inDim;
          let v = cellInB[d] + cellInW[wOff] * p + cellInW[wOff + 1] * lp;
          if (w.useDt) {
            v += cellInW[wOff + 2] * dt;
          }
          xCell[d] = gelu(v);
        }

        const hOff = (sq * NUM_LABELS + lbl) * D_CELL;
        for (let g = 0; g < 3 * D_CELL; g++) {
          let si = gruBih[g];
          let sh = gruBhh[g];
          const rOff = g * D_CELL;
          for (let k = 0; k < D_CELL; k++) {
            si += gruWih[rOff + k] * xCell[k];
            sh += gruWhh[rOff + k] * hCell[hOff + k];
          }
          gi[g] = si;
          gh[g] = sh;
        }

        for (let d = 0; d < D_CELL; d++) {
          const r = sigmoid(gi[d] + gh[d]);
          const z = sigmoid(gi[D_CELL + d] + gh[D_CELL + d]);
          const n = Math.tanh(gi[2 * D_CELL + d] + r * gh[2 * D_CELL + d]);
          hCell[hOff + d] = (1.0 - z) * n + z * hCell[hOff + d];
        }
      }
    }
  }

  #scoreCandidates(update: number[][]): Float32Array {
    const w = this.#w;
    const hCell = this.#hCell;
    const root = this.#root;
    const sqState = this.#sqState;
    const sqSumAll = this.#sqSumAll;
    const otherFeat = this.#otherFeat;
    sqSumAll.fill(0);

    // 1. Per-square board-conditioned state (64, D_SQ) + other_proj (64, D_OTHER)
    for (let sq = 0; sq < NUM_SQUARES; sq++) {
      const row = update[sq];
      let ent = 0;
      for (let lbl = 0; lbl < NUM_LABELS; lbl++) {
        const p = row[lbl];
        ent -= p * Math.log(p > EPS ? p : EPS);
      }
      const rLbl = root[sq];
      const pRoot = row[rLbl];
      const lpRoot = Math.log(pRoot > EPS ? pRoot : EPS);
      const hOff = (sq * NUM_LABELS + rLbl) * D_CELL;
      for (let d = 0; d < D_CELL; d++) {
        this.#sqIn[d] = hCell[hOff + d];
      }
      this.#sqIn[D_CELL] = pRoot;
      this.#sqIn[D_CELL + 1] = lpRoot;
      this.#sqIn[D_CELL + 2] = ent;

      const sOff = sq * D_SQ;
      linearLayerNormGelu(
        this.#sqIn,
        D_CELL + 3,
        w.sqBoardW,
        w.sqBoardB,
        w.sqBoardLnW,
        w.sqBoardLnB,
        sqState,
        sOff,
        D_SQ,
      );
      for (let d = 0; d < D_SQ; d++) {
        sqSumAll[d] += sqState[sOff + d];
      }
      const oOff = sq * D_OTHER;
      for (let o = 0; o < D_OTHER; o++) {
        let sum = w.otherProjB[o];
        const wOff = o * D_SQ;
        for (let d = 0; d < D_SQ; d++) {
          sum += w.otherProjW[wOff + d] * sqState[sOff + d];
        }
        otherFeat[oOff + o] = sum;
      }
    }

    // 2. Candidate hidden states (C, D_CAND)
    const C = this.#candidates.length;
    const candH = new Float32Array(C * D_CAND);
    const chgIn = this.#chgIn;
    const chgOut = this.#chgOut;
    const chgMean = this.#chgMean;
    const chgMin = this.#chgMin;
    const chgSqSum = this.#chgSqSum;
    const candIn = this.#candIn;

    for (let c = 0; c < C; c++) {
      const cand = this.#candidates[c];
      const m = cand.sq.length;
      chgMean.fill(0);
      chgSqSum.fill(0);
      if (m > 0) {
        chgMin.fill(1e9);
        for (let k = 0; k < m; k++) {
          const sq = cand.sq[k];
          const lbl = cand.lbl[k];
          const rLbl = root[sq];
          const row = update[sq];
          const pAfter = row[lbl];
          const lpAfter = Math.log(pAfter > EPS ? pAfter : EPS);
          const pRoot = row[rLbl];
          const lpRoot = Math.log(pRoot > EPS ? pRoot : EPS);
          const hAfterOff = (sq * NUM_LABELS + lbl) * D_CELL;
          const hRootOff = (sq * NUM_LABELS + rLbl) * D_CELL;

          for (let d = 0; d < D_CELL; d++) {
            chgIn[d] = hCell[hAfterOff + d];
            chgIn[D_CELL + d] = hCell[hRootOff + d];
          }
          chgIn[2 * D_CELL] = pAfter;
          chgIn[2 * D_CELL + 1] = lpAfter;
          chgIn[2 * D_CELL + 2] = pRoot;
          chgIn[2 * D_CELL + 3] = lpRoot;
          chgIn[2 * D_CELL + 4] = lpAfter - lpRoot;
          chgIn[2 * D_CELL + 5] = lbl === EMPTY ? 1.0 : 0.0;

          linearLayerNormGelu(chgIn, D_CELL * 2 + 6, w.chgW, w.chgB, w.chgLnW, w.chgLnB, chgOut, 0, D_CHG);
          for (let d = 0; d < D_CHG; d++) {
            chgMean[d] += chgOut[d];
            if (chgOut[d] < chgMin[d]) {
              chgMin[d] = chgOut[d];
            }
          }
          const sOff = sq * D_SQ;
          for (let d = 0; d < D_SQ; d++) {
            chgSqSum[d] += sqState[sOff + d];
          }
        }
        const invM = 1.0 / m;
        for (let d = 0; d < D_CHG; d++) {
          chgMean[d] *= invM;
        }
      } else {
        chgMin.fill(0);
      }

      // Assemble candIn: [chg_mean (24), chg_min (24), other_mean (16), other_max (4), kind_oh (3), is_special (1)]
      let off = 0;
      for (let d = 0; d < D_CHG; d++) candIn[off++] = chgMean[d];
      for (let d = 0; d < D_CHG; d++) candIn[off++] = chgMin[d];
      const invOther = 1.0 / Math.max(NUM_SQUARES - m, 1);
      for (let d = 0; d < D_SQ; d++) candIn[off++] = (sqSumAll[d] - chgSqSum[d]) * invOther;

      // Exact max of otherFeat over all 64 squares not in cand.sq
      for (let o = 0; o < D_OTHER; o++) {
        let best = -1e9;
        for (let sq = 0; sq < NUM_SQUARES; sq++) {
          let excluded = false;
          for (let k = 0; k < m; k++) {
            if (cand.sq[k] === sq) {
              excluded = true;
              break;
            }
          }
          if (!excluded) {
            const v = otherFeat[sq * D_OTHER + o];
            if (v > best) best = v;
          }
        }
        candIn[off++] = best;
      }

      candIn[off++] = cand.kind === 0 ? 1.0 : 0.0;
      candIn[off++] = cand.kind === 1 ? 1.0 : 0.0;
      candIn[off++] = cand.kind === 2 ? 1.0 : 0.0;
      candIn[off++] = cand.isSpecial;

      linearLayerNormGelu(candIn, off, w.candW, w.candB, w.candLnW, w.candLnB, candH, c * D_CAND, D_CAND);
    }

    // 3. Leave-one-out other_best + c_mean across candidates -> head -> logits -> softmax
    const cMean = new Float32Array(D_CAND);
    const top1Val = new Float32Array(D_CAND).fill(-1e9);
    const top2Val = new Float32Array(D_CAND).fill(-1e9);
    const top1Idx = new Int32Array(D_CAND).fill(-1);

    for (let c = 0; c < C; c++) {
      const base = c * D_CAND;
      for (let d = 0; d < D_CAND; d++) {
        const v = candH[base + d];
        cMean[d] += v;
        if (v > top1Val[d]) {
          top2Val[d] = top1Val[d];
          top1Val[d] = v;
          top1Idx[d] = c;
        } else if (v > top2Val[d]) {
          top2Val[d] = v;
        }
      }
    }
    const invC = 1.0 / C;
    for (let d = 0; d < D_CAND; d++) cMean[d] *= invC;

    const logits = new Float32Array(C);
    let maxLogit = -Infinity;
    for (let c = 0; c < C; c++) {
      const base = c * D_CAND;
      for (let d = 0; d < D_CAND; d++) {
        this.#headIn[d] = candH[base + d];
        this.#headIn[D_CAND + d] = top1Idx[d] === c ? top2Val[d] : top1Val[d];
        this.#headIn[2 * D_CAND + d] = cMean[d];
      }
      linearLayerNormGelu(
        this.#headIn,
        D_CAND * 3,
        w.head0W,
        w.head0B,
        w.headLnW,
        w.headLnB,
        this.#headHidden,
        0,
        D_HEAD,
      );
      let logit = w.head3B[0];
      for (let d = 0; d < D_HEAD; d++) {
        logit += w.head3W[d] * this.#headHidden[d];
      }
      logits[c] = logit;
      if (logit > maxLogit) maxLogit = logit;
    }

    const probs = new Float32Array(C);
    let sumExp = 0;
    for (let c = 0; c < C; c++) {
      const e = Math.exp(logits[c] - maxLogit);
      probs[c] = e;
      sumExp += e;
    }
    for (let c = 0; c < C; c++) probs[c] /= sumExp;
    return probs;
  }

  #restart(game: { moves: string; start: string; fromOpponent?: boolean }): void {
    const board = makeBoard(game);
    this.#knownMoves = game.moves;
    this.#startFen = game.start;
    const position = board.position;
    this.#turn = position.turn;
    this.#root = labelsOf(position);

    const cands: Candidate[] = [{ san: null, kind: 0, isSpecial: 0, sq: [], lbl: [] }];

    // Behind candidate (when there is a previous ply in the game)
    this.#hasBehind = false;
    if (board.history.length > 0) {
      const before = new GameBoard(board.start);
      for (let i = 0; i < board.history.length - 1; i++) {
        before.playSan(board.history[i].san);
      }
      const was = labelsOf(before.position);
      const sq: number[] = [];
      const lbl: number[] = [];
      for (let s = 0; s < NUM_SQUARES; s++) {
        if (was[s] !== this.#root[s]) {
          sq.push(s);
          lbl.push(was[s]);
        }
      }
      cands.push({ san: null, kind: 1, isSpecial: 0, sq, lbl });
      this.#hasBehind = true;
    }

    // All legal moves (including under-promotions)
    for (const mv of position.legalMoves()) {
      const san = makeSan(position, mv);
      const isSpecial = san.includes("x") || san.startsWith("O-O") || san.includes("=") ? 1 : 0;
      const next = position.clone();
      next.play(mv);
      const after = labelsOf(next);
      const sq: number[] = [];
      const lbl: number[] = [];
      for (let s = 0; s < NUM_SQUARES; s++) {
        if (after[s] !== this.#root[s]) {
          sq.push(s);
          lbl.push(after[s]);
        }
      }
      cands.push({ san, kind: 2, isSpecial, sq, lbl });
    }

    this.#candidates = cands;
    this.#done = false;
    this.#streak = 0;
    this.#streakSan = null;
  }
}
