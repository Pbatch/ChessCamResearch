// Latency of LiteRT models on LiteRT.js's WebAssembly CPU runtime, in headless Chrome, as the ChessCam app runs them.
//
// Profile mode times the whole model and each one-op model written by `profile_litert_ops.py --export-ops`, and saves
// JSON profiles that `profile_litert_ops.py --from-json` turns into the docs/PROFILING.md tables:
//
//   uv run --no-project scripts/profile_litert_ops.py MODEL --export-ops outputs/profiling/ops-v5
//   node scripts/profile_litert_wasm.mjs MODEL outputs/profiling/ops-v5 --out-dir outputs/profiling
//   uv run --no-project scripts/profile_litert_ops.py --subtract-floor --from-json outputs/profiling/*-wasm-t*.json
//
// Bench mode compares whole models: all are loaded into one page and timed in alternating rounds (forward, then
// reverse order), so CPU throttling and background noise fall on each alike. The first model is the baseline:
//
//   node scripts/profile_litert_wasm.mjs --bench BASELINE.tflite OTHER.tflite [...]
//
// The runtime is loaded as @chesscam/recorder's worker loads it: the threaded build with 4 threads when the page is
// cross-origin isolated and has relaxed SIMD, otherwise the single-threaded (JSPI) build. LiteRT.js and Playwright
// come from the ChessCam app's node_modules, so the version timed is the one the app ships.

import { mkdir, readFile, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { basename, extname, join, resolve } from "node:path";
import { parseArgs } from "node:util";

const { values: opts, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    bench: { type: "boolean", default: false },
    chesscam: { type: "string", default: "../ChessCam" },
    chrome: { type: "string", default: "/usr/bin/google-chrome" },
    threads: { type: "string", default: "1,4" },
    "out-dir": { type: "string", default: "outputs/profiling" },
    "full-runs": { type: "string", default: "100" },
    "op-runs": { type: "string", default: "50" },
    rounds: { type: "string", default: "6" },
    "runs-per-round": { type: "string", default: "5" },
  },
});
if (opts.bench ? positionals.length < 1 : positionals.length !== 2) {
  console.error(
    "usage: node scripts/profile_litert_wasm.mjs MODEL.tflite OPS_DIR [--threads 1,4] [--out-dir DIR]\n" +
      "       node scripts/profile_litert_wasm.mjs --bench BASELINE.tflite [OTHER.tflite ...] [--rounds 6] [--runs-per-round 5]",
  );
  process.exit(2);
}
const modelPaths = (opts.bench ? positionals : positionals.slice(0, 1)).map((p) => resolve(p));
const opsDir = opts.bench ? null : resolve(positionals[1]);
const chesscam = resolve(opts.chesscam);
const litert = join(chesscam, "node_modules/@litertjs");
const { chromium } = createRequire(join(chesscam, "package.json"))("playwright");
const litertVersion = JSON.parse(await readFile(join(litert, "core/package.json"), "utf8")).version;

// Served with the app's isolation headers, so the threaded runtime can use SharedArrayBuffer
const ROOTS = { "/core/": join(litert, "core"), "/wasm-utils/": join(litert, "wasm-utils") };
if (opsDir) ROOTS["/ops/"] = opsDir;
const TYPES = { ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".html": "text/html" };
const PAGE = `<!DOCTYPE html><script type="importmap">
{"imports": {"@litertjs/core": "/core/dist/index.js", "@litertjs/wasm-utils": "/wasm-utils/dist/index.js"}}
</script><script type="module">
import { loadAndCompile, loadLiteRt, supportsFeature, Tensor } from "@litertjs/core";

const ARRAYS = { float32: Float32Array, int32: Int32Array, uint8: Uint8Array, int8: Int8Array, float16: Float16Array };

const load = async (threads) => {
  const threaded = threads > 1;
  if (threaded && !(crossOriginIsolated && await supportsFeature("relaxedSimd"))) {
    throw new Error("threads need a cross-origin isolated page with relaxed SIMD");
  }
  const jspi = !threaded && "Suspending" in WebAssembly;
  await loadLiteRt("/core/wasm/", { jspi, threads: threaded });
  return { jspi, userAgent: navigator.userAgent };
};

// Random inputs as the Python profiler makes them: floats kept away from 0 (for RSQRT and DIV), integers 0
const inputs = (model) => model.getInputDetails().map((d) => {
  const shape = Array.from(d.shape);
  const data = new ARRAYS[d.dtype](shape.reduce((a, b) => a * b, 1));
  if (d.dtype === "uint8") data.forEach((_, i) => { data[i] = Math.floor(Math.random() * 256); });
  else if (d.dtype.startsWith("float")) data.forEach((_, i) => { data[i] = Math.random() + 0.5; });
  return new Tensor(data, shape);
});

const runOnce = async (model, input) => { for (const out of await model.run(input)) out.delete(); };

// Mean ms per run over a batch: run() is timed in batches, as a cross-origin isolated page's clock only ticks every
// 5 microseconds or so, and many ops take less than that
const batchMs = async (model, input, runs) => {
  const start = performance.now();
  for (let i = 0; i < runs; i++) await runOnce(model, input);
  return (performance.now() - start) / runs;
};

// Median of 5 batches
const time = async (url, numThreads, runs) => {
  const model = await loadAndCompile(url, { accelerator: "wasm", cpuOptions: { numThreads } });
  const input = inputs(model);
  try {
    for (let i = 0; i < 5; i++) await runOnce(model, input);
    const batch = Math.max(1, Math.round(runs / 5));
    const means = [];
    for (let b = 0; b < 5; b++) means.push(await batchMs(model, input, batch));
    return means.sort((a, b) => a - b)[2];
  } finally {
    input.forEach((t) => t.delete());
    model.delete();
  }
};

window.profile = async ({ threads, fullRuns, opRuns, ops }) => {
  const info = await load(threads);
  // Timed before and after the ops: Chrome first runs wasm baseline-compiled and swaps in optimised code as it
  // becomes hot, so the first timing can be off; the second, on the code the ops ran on, is the one reported
  const fullMsFirst = await time("/models/0.tflite", threads, fullRuns);
  console.log("full model " + fullMsFirst.toFixed(2) + " ms (first)");
  const rows = [];
  for (const [n, op] of ops.entries()) {
    try {
      rows.push({ ...op, ms: await time("/ops/op_" + op.i + ".tflite", threads, opRuns) });
    } catch (e) {
      console.log("op " + op.i + " " + op.op + " could not be timed alone: " + e);
    }
    if (n % 50 === 0) console.log("  " + n + "/" + ops.length + " ops");
  }
  const fullMs = await time("/models/0.tflite", threads, fullRuns);
  console.log("full model " + fullMs.toFixed(2) + " ms (after the ops)");
  return { ...info, fullMs, fullMsFirst, rows };
};

// Each model's mean ms per run in every round, models taken in alternating order
window.bench = async ({ threads, count, rounds, runs }) => {
  const info = await load(threads);
  const models = [];
  for (let k = 0; k < count; k++) {
    const model = await loadAndCompile("/models/" + k + ".tflite", { accelerator: "wasm", cpuOptions: { numThreads: threads } });
    const input = inputs(model);
    const outputs = model.getOutputDetails().map((d) => Array.from(d.shape));
    models.push({ model, input, outputs, times: [] });
  }
  for (const m of models) await batchMs(m.model, m.input, 20);  // warm-up, past wasm tier-up
  for (let r = 0; r < rounds; r++) {
    for (const m of (r % 2 ? [...models].reverse() : models)) m.times.push(await batchMs(m.model, m.input, runs));
  }
  for (const m of models) { m.input.forEach((t) => t.delete()); m.model.delete(); }
  return { ...info, models: models.map(({ times, outputs }) => ({ times, outputs })) };
};
window.ready = true;
</script>`;

const server = createServer(async (req, res) => {
  const path = new URL(req.url, "http://localhost").pathname;
  const headers = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };
  try {
    let body;
    const model = path.match(/^\/models\/(\d+)\.tflite$/);
    if (path === "/") body = PAGE;
    else if (model && modelPaths[Number(model[1])]) body = await readFile(modelPaths[Number(model[1])]);
    else {
      const prefix = Object.keys(ROOTS).find((p) => path.startsWith(p));
      const file = prefix && resolve(ROOTS[prefix], path.slice(prefix.length));
      if (!file || !file.startsWith(ROOTS[prefix])) throw new Error("outside the served folders");
      body = await readFile(file);
    }
    res.writeHead(200, { ...headers, "Content-Type": TYPES[extname(path) || ".html"] ?? "application/octet-stream" });
    res.end(body);
  } catch {
    res.writeHead(404, headers).end();
  }
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const origin = `http://127.0.0.1:${server.address().port}`;

const quantile = (xs, q) => {
  const s = [...xs].sort((a, b) => a - b);
  const i = (s.length - 1) * q;
  return s[Math.floor(i)] + (s[Math.ceil(i)] - s[Math.floor(i)]) * (i - Math.floor(i));
};
const label = (threads) => `wasm, ${threads} thread${threads > 1 ? "s" : ""}`;

// One page per runtime: LiteRT.js loads one runtime per page
const onPage = async (browser, threads, fn, args) => {
  const page = await browser.newPage();
  // The runtime logs every model it compiles at INFO, and looks for a GPU and NPU it is not asked to use
  const quiet = /^INFO:|WebGPU|GPU adapter|No available adapters|NPU accelerator|Failed to load resource|^\s+at /;
  page.on("console", (m) => quiet.test(m.text()) || console.log(`[${label(threads)}] ${m.text()}`));
  await page.goto(origin);
  await page.waitForFunction(() => window.ready);
  try {
    return await page.evaluate(({ fn, args }) => window[fn](args), { fn, args });
  } finally {
    await page.close();
  }
};

const browser = await chromium.launch({ executablePath: opts.chrome, headless: true });
await mkdir(opts["out-dir"], { recursive: true });
try {
  const threadCounts = opts.threads.split(",").map(Number);
  if (opts.bench) {
    const results = [];
    for (const threads of threadCounts) {
      const args = { threads, count: modelPaths.length, rounds: Number(opts.rounds), runs: Number(opts["runs-per-round"]) };
      const result = await onPage(browser, threads, "bench", args);
      const base = quantile(result.models[0].times, 0.5);
      result.models.forEach((m, k) => {
        const median = quantile(m.times, 0.5);
        results.push({
          runtime: label(threads),
          threads,
          model: basename(modelPaths[k]),
          median_ms: median,
          q1_ms: quantile(m.times, 0.25),
          q3_ms: quantile(m.times, 0.75),
          vs_baseline: median / base - 1,
          outputs: m.outputs,
          times_ms: m.times,
          jspi: result.jspi,
          user_agent: result.userAgent,
        });
      });
    }
    console.log("\n| Model | Runtime | Median (ms) | IQR (ms) | vs baseline |\n| :--- | :--- | ---: | ---: | ---: |");
    for (const r of results) {
      const vs = r.vs_baseline === 0 ? "—" : `${(100 * r.vs_baseline).toFixed(1)}%`;
      console.log(`| ${r.model} | ${r.runtime} | ${r.median_ms.toFixed(1)} | ${r.q1_ms.toFixed(1)}–${r.q3_ms.toFixed(1)} | ${vs} |`);
    }
    const out = join(opts["out-dir"], `bench-wasm-${basename(modelPaths.at(-1), ".tflite")}.json`);
    await writeFile(out, JSON.stringify({ litert_js: litertVersion, models: modelPaths, results }, null, 1));
    console.log(`\nwrote ${out}`);
  } else {
    const ops = JSON.parse(await readFile(join(opsDir, "ops.json"), "utf8"));
    for (const threads of threadCounts) {
      const args = { threads, fullRuns: Number(opts["full-runs"]), opRuns: Number(opts["op-runs"]), ops };
      const result = await onPage(browser, threads, "profile", args);
      const total = result.rows.reduce((a, r) => a + r.ms, 0);
      console.log(`${label(threads)}: full model ${result.fullMs.toFixed(2)} ms, sum of ${result.rows.length} ops ${total.toFixed(2)} ms`);
      const profile = {
        label: label(threads),
        threads,
        full_ms: result.fullMs,
        full_ms_first: result.fullMsFirst,
        rows: result.rows,
        runtime: { litert_js: litertVersion, jspi: result.jspi, user_agent: result.userAgent },
      };
      const out = join(opts["out-dir"], `${basename(modelPaths[0], ".tflite")}-wasm-t${threads}.json`);
      await writeFile(out, JSON.stringify(profile));
      console.log(`wrote ${out}`);
    }
  }
} finally {
  await browser.close();
  server.close();
}
