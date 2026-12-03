// Replays saved model outputs through ChessCam's move tracking (@chesscam/recorder 0.4.2):
//   - mode "record": BeamTracker via replay(), scored by edit distance and correct prefix.
//   - mode "play":   PlayTracker via replayPlay() for both white and black, scored by wrong/unsent moves and delay.
//
// Reads JSON on stdin:
//   { mode: "record" | "play", games: [{ channel, name, dir, probs }], fps, leadIn, settings: [...] }
// Writes JSON array on stdout (one entry per setting).
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { BeamTracker, makeSan, parseUci, PlayTracker, Position, replay, replayPlay } from "@chesscam/recorder";

const toSans = (ucis) => {
  const pos = Position.default();
  return ucis.map((uci) => {
    const move = parseUci(uci);
    if (move === undefined || !pos.isLegal(move)) throw new Error(`Bad move ${uci}`);
    const san = makeSan(pos, move);
    pos.play(move);
    return san;
  });
};

const scoreRecord = (predicted, truth, truthTimes) => {
  const end = truthTimes[truthTimes.length - 1];
  let firstAfterEnd = predicted.length;
  while (firstAfterEnd > 0 && predicted[firstAfterEnd - 1].time > end) firstAfterEnd -= 1;
  let correctPrefix = 0;
  while (correctPrefix < Math.min(predicted.length, truth.length) && predicted[correctPrefix].san === truth[correctPrefix]) {
    correctPrefix += 1;
  }
  let previous = Array.from({ length: truth.length + 1 }, (_, j) => j);
  let editDistance = (firstAfterEnd === 0) ? previous[truth.length] : Number.POSITIVE_INFINITY;
  for (let i = 1; i <= predicted.length; i++) {
    const row = [i];
    for (let j = 1; j <= truth.length; j++) {
      const change = previous[j - 1] + ((predicted[i - 1].san === truth[j - 1]) ? 0 : 1);
      row.push(Math.min(change, previous[j] + 1, row[j - 1] + 1));
    }
    previous = row;
    if (i >= firstAfterEnd) editDistance = Math.min(editDistance, row[truth.length]);
  }
  return { plies: truth.length, correctPrefix, editDistance, afterEnd: predicted.length - firstAfterEnd };
};

const scorePlay = (playResult, color, truth, truthTimes, minGap) => {
  const isUsers = (ply) => ((ply % 2 === 0) ? "white" : "black") === color;
  const isScorable = (ply) =>
    isUsers(ply) && (ply === truth.length - 1 || (truthTimes[ply + 1] - truthTimes[ply]) >= minGap);

  const scorablePlies = new Set();
  for (let p = 0; p < truth.length; p++) {
    if (isScorable(p)) scorablePlies.add(p);
  }
  let wrongMoves = 0;
  let rightScorable = 0;
  const delays = [];
  for (const send of playResult.sends) {
    if (send.accepted && send.san === truth[send.ply]) {
      if (scorablePlies.has(send.ply)) {
        rightScorable += 1;
        delays.push(Math.round((send.time - truthTimes[send.ply]) * 1000) / 1000);
      }
    } else {
      wrongMoves += 1;
    }
  }
  const unsentMoves = scorablePlies.size - rightScorable;
  return {
    color,
    userPlies: scorablePlies.size,
    rightMoves: rightScorable,
    wrongMoves,
    unsentMoves,
    perfect: wrongMoves === 0 && unsentMoves === 0,
    delays,
  };
};

const FRAME_SIZE = 64 * 13;

const subsampleProbs = (probs, stride) => {
  if (stride <= 1) return probs;
  const totalFrames = Math.floor(probs.length / FRAME_SIZE);
  const kept = Math.ceil(totalFrames / stride);
  const out = new Float32Array(kept * FRAME_SIZE);
  for (let i = 0, dst = 0; i < totalFrames; i += stride, dst += 1) {
    out.set(probs.subarray(i * FRAME_SIZE, (i + 1) * FRAME_SIZE), dst * FRAME_SIZE);
  }
  return out;
};

const job = JSON.parse(fs.readFileSync(0, "utf8"));
const mode = job.mode ?? "record";
const speed = job.speed ?? 1;
const playMinGap = job.playMinGap ?? 5;

const results = job.settings.map(() => []);
const effectiveFps = job.fps / speed;

// Stream one game at a time so each worker holds only ~10 MB of decompressed probs in memory
// and decompresses each .f32.gz once across all sweep settings.
for (const { channel, name, dir, probs: probsStem } of job.games) {
  const meta = JSON.parse(fs.readFileSync(path.join(dir, `${probsStem}.json`), "utf8"));
  if (meta.fps !== job.fps) throw new Error(`${dir}: saved at ${meta.fps} fps, not ${job.fps}`);
  const buffer = zlib.gunzipSync(fs.readFileSync(path.join(dir, `${probsStem}.f32.gz`)));
  const [game] = JSON.parse(fs.readFileSync(path.join(dir, "overlay_moves.json"), "utf8"));
  const ch = channel ?? "yunker";
  const gameName = name ?? path.basename(dir);
  const model = meta.model;
  const rawProbs = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.byteLength / 4);
  const truth = toSans(game.moves);
  const start = Math.max(0, game.times[0] - job.leadIn);

  if (mode === "record") {
    const strided = subsampleProbs(rawProbs, speed);
    const until = (shown) => shown.length >= truth.length && shown[truth.length - 1].san === truth[truth.length - 1];
    for (let sIdx = 0; sIdx < job.settings.length; sIdx += 1) {
      const setting = job.settings[sIdx];
      const tracker = Object.keys(setting).length > 0 ? new BeamTracker(setting) : new BeamTracker();
      const moves = replay(strided, effectiveFps, start, tracker, until);
      results[sIdx].push({ channel: ch, game: gameName, model, speed, ...scoreRecord(moves, truth, game.times) });
    }
  } else if (mode === "play") {
    for (let sIdx = 0; sIdx < job.settings.length; sIdx += 1) {
      const setting = job.settings[sIdx];
      for (const color of ["white", "black"]) {
        const tracker = Object.keys(setting).length > 0 ? new PlayTracker({ ...setting, color }) : new PlayTracker({ color });
        const playResult = replayPlay(rawProbs, job.fps, {
          color,
          truth,
          truthTimes: game.times,
          start,
          tracker,
        });
        results[sIdx].push({ channel: ch, game: gameName, model, ...scorePlay(playResult, color, truth, game.times, playMinGap) });
      }
    }
  } else {
    throw new Error(`Unknown replay mode: ${mode}`);
  }
}

process.stdout.write(JSON.stringify(results));
