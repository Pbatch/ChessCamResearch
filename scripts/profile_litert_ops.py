# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "ai-edge-litert==2.4.1",
#   "numpy",
#   "loguru",
# ]
# ///
"""Per-op CPU latency of a ChessQueries LiteRT (.tflite) model, as markdown tables (see docs/PROFILING.md).

The Python LiteRT interpreter has no op profiler, so each compute op is cut out of the flatbuffer into a
one-op model (with the DEQUANTIZE ops turning its constant FP16 weights into FP32, which XNNPACK folds at
load time as it does in the full model) and timed on its own with random inputs. Each thread count's per-op
times should add up to within a few percent of the full model's time; both are printed as a check.

Sections and roles are read from the tensor names litert-torch gives a ChessQueries export (timm
MobileNetV4 encoder, QueryDecoderLayer decoder), so other models get only the op-type and top-op tables
filled in meaningfully.

Runs outside the project venv via its PEP 723 inline metadata:
    uv run --no-project scripts/profile_litert_ops.py \\
        ../ChessCam/public/models/chesscam-mobilenetv4-320-v5-cal-fp16.tflite \\
        --threads 1 4 --json-dir outputs/profiling
"""

import argparse
import collections
import copy
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter
from ai_edge_litert.tools import flatbuffer_utils
from loguru import logger

OP_NAMES = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}

SECTIONS = [
    "Input normalize (cast, RGBA slice, sub, mul)",
    "Stem conv (pad + 3×3 s2)",
    "Encoder stage 0 (EdgeResidual, 80×80)",
    "Encoder stage 1 (80×80 → 40×40)",
    "Encoder stage 2 (40×40 → 20×20)",
    "Encoder stage 3 (20×20 → 10×10)",
    "Encoder stage 4 (1×1 conv to 960)",
    "Projections + FPN + pos",
    "Decoder layer 0 (self-attention precomputed)",
    "Decoder layer 1",
    "Decoder layer 2",
    "Decoder layer 3",
    "Final norm + heads",
]
INPUT, STEM, STAGE0, PROJ, DEC0, HEADS = (SECTIONS[i] for i in (0, 1, 2, 7, 8, 12))
ENCODER_ROLES = [
    ("pw_exp", "UIB expand 1×1"),
    ("dw_mid", "UIB mid depthwise"),
    ("pw_proj", "UIB project 1×1"),
    ("dw_start", "UIB start depthwise"),
    ("conv_exp", "EdgeResidual 3×3 expand (stage 0)"),
    ("conv_pwl", "EdgeResidual project 1×1"),
    ("ConvBnAct", "Final 1×1 conv (stage 4)"),
]


class OpProfiler:
    """Times a .tflite model whole and op by op on the XNNPACK CPU delegate."""

    def __init__(self, path: Path) -> None:
        self.content = path.read_bytes()
        self.model = flatbuffer_utils.read_model(str(path))
        self.graph = self.model.subgraphs[0]
        self.producer = {t: op for op in self.graph.operators for t in op.outputs}

    def op_name(self, op: Any) -> str:
        code = self.model.operatorCodes[op.opcodeIndex]
        return OP_NAMES[max(code.builtinCode, code.deprecatedBuiltinCode)]

    def is_constant(self, tensor: int) -> bool:
        data = self.model.buffers[self.graph.tensors[tensor].buffer].data
        return data is not None and len(data) > 0

    def is_weight_dequantize(self, op: Any) -> bool:
        return self.op_name(op) == "DEQUANTIZE" and all(self.is_constant(t) for t in op.inputs if t >= 0)

    def one_op_model(self, op: Any) -> bytes:
        """The op alone, with the DEQUANTIZE ops of its constant weights; its other inputs become model inputs."""
        feeders = [p for t in op.inputs if (p := self.producer.get(t)) is not None and self.is_weight_dequantize(p)]
        ops = [*feeders, op]
        used = sorted({t for o in ops for t in [*o.inputs, *o.outputs] if t >= 0})
        remap = {t: j for j, t in enumerate(used)}
        model = schema.ModelT()
        model.version = self.model.version
        model.operatorCodes = self.model.operatorCodes
        model.buffers = [schema.BufferT()]
        graph = schema.SubGraphT()
        graph.tensors = []
        for t in used:
            tensor = copy.copy(self.graph.tensors[t])
            if self.is_constant(t):
                model.buffers.append(self.model.buffers[tensor.buffer])
                tensor.buffer = len(model.buffers) - 1
            else:
                tensor.buffer = 0
            graph.tensors.append(tensor)
        graph.operators = []
        for o in ops:
            new = copy.copy(o)
            new.inputs = [remap[t] if t >= 0 else -1 for t in o.inputs]
            new.outputs = [remap[t] for t in o.outputs]
            new.intermediates = None
            graph.operators.append(new)
        fed = {t for o in feeders for t in o.outputs}
        graph.inputs = [remap[t] for t in op.inputs if t >= 0 and not self.is_constant(t) and t not in fed]
        graph.outputs = [remap[t] for t in op.outputs]
        model.subgraphs = [graph]
        return bytes(flatbuffer_utils.convert_object_to_bytearray(model))

    @staticmethod
    def time_model(content: bytes, threads: int, runs: int, rng: np.random.Generator) -> float:
        """Median seconds per invoke, after 5 warm-up runs."""
        interpreter = Interpreter(model_content=content, num_threads=threads)
        interpreter.allocate_tensors()
        for detail in interpreter.get_input_details():
            shape, dtype = detail["shape"], detail["dtype"]
            if dtype == np.uint8:
                x = rng.integers(0, 256, shape, dtype=np.uint8)
            elif np.issubdtype(dtype, np.integer):
                x = np.zeros(shape, dtype)
            else:  # kept away from 0, for RSQRT and DIV
                x = (rng.random(shape) + 0.5).astype(dtype)
            interpreter.set_tensor(detail["index"], x)
        for _ in range(5):
            interpreter.invoke()
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            interpreter.invoke()
            times.append(time.perf_counter() - start)
        return float(np.median(times))

    def compute_ops(self) -> list[tuple[int, Any]]:
        """(graph index, op) of every op but the weight DEQUANTIZE ops."""
        return [(i, op) for i, op in enumerate(self.graph.operators) if not self.is_weight_dequantize(op)]

    def describe(self, i: int, op: Any) -> dict[str, Any]:
        out = self.graph.tensors[op.outputs[0]]
        return {"i": i, "op": self.op_name(op), "out": (out.name or b"").decode(), "shape": [int(s) for s in out.shape]}

    def export_ops(self, out_dir: Path) -> None:
        """Each one-op model as op_<index>.tflite, and ops.json describing them, for timing in another runtime."""
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, op in self.compute_ops():
            (out_dir / f"op_{i}.tflite").write_bytes(self.one_op_model(op))
            rows.append(self.describe(i, op))
        (out_dir / "ops.json").write_text(json.dumps(rows))
        logger.info(f"wrote {len(rows)} one-op models and ops.json to {out_dir}")

    def profile(self, threads: int, full_runs: int, op_runs: int) -> dict[str, Any]:
        rng = np.random.default_rng(0)
        full_ms = 1e3 * self.time_model(self.content, threads, full_runs, rng)
        logger.info(f"{threads} thread(s): full model {full_ms:.2f} ms")
        rows = []
        ops = self.compute_ops()
        for n, (i, op) in enumerate(ops):
            try:
                ms = 1e3 * self.time_model(self.one_op_model(op), threads, op_runs, rng)
            except Exception as e:  # noqa: BLE001 - an op that won't run alone is reported, not fatal
                logger.warning(f"op {i} {self.op_name(op)} could not be timed alone: {e}")
                continue
            rows.append({**self.describe(i, op), "ms": ms})
            if n % 50 == 0:
                logger.info(f"  {n}/{len(ops)} ops")
        total = sum(r["ms"] for r in rows)
        logger.info(f"{threads} thread(s): sum of {len(rows)} ops {total:.2f} ms (full model {full_ms:.2f} ms)")
        return {"label": f"{threads} thread{'s' * (threads > 1)}", "threads": threads, "full_ms": full_ms, "rows": rows}


def classify(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(section, role) for each op, walking the graph in order; untagged ops stay in the current section."""
    out, section = [], INPUT
    for r in rows:
        name, op = r["out"], r["op"]
        layers = [int(x) for x in re.findall(r"QueryDecoderLayer_(\d+)", name)]
        stage = re.search(r"MobileNetV3Features_encoder/[\w.]*?Sequential_(\d)", name)
        if "RGBANormalize" in name:
            section = INPUT
        elif stage:
            section = SECTIONS[STAGE0_INDEX + int(stage.group(1))]
        elif "MobileNetV3Features_encoder" in name:
            section = STEM
        elif layers:
            section = SECTIONS[DEC0_INDEX + max(layers)]
        elif re.search(r"(^|/|\.)Conv2d_[01];", name) and section.startswith("Encoder"):
            section = PROJ
        elif op == "FULLY_CONNECTED" and section == PROJ:
            section = DEC0
        elif re.search(r"(^|[./])LayerNorm_norm;", name):
            section = HEADS

        role = "Other"
        if section.startswith("Encoder") or section == STEM:
            if op == "PAD":
                role = "`PAD` (before stride-2 convs)"
            elif section == STEM and op == "CONV_2D":
                role = "Stem 3×3 conv"
            elif op in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                # A fused op's name lists the layers fused into it (the previous block's activation, say), so the
                # role comes from the name of the conv module itself
                conv = next((part for part in name.split(";") if "torch.nn.modules.conv.Conv2d" in part), name)
                role = next((label for key, label in ENCODER_ROLES if key in conv), role)
            elif op == "ADD":
                role = "Other (residual adds)"
        elif section.startswith("Decoder"):
            if op == "FULLY_CONNECTED":
                role = (
                    "`FULLY_CONNECTED` on the 400 memory tokens (K/V projections)"
                    if r["shape"][0] == 400
                    else "`FULLY_CONNECTED` on the 64 queries (Q, out-proj, FFN)"
                )
            elif op in ("BATCH_MATMUL", "SOFTMAX"):
                role = "Attention (`BATCH_MATMUL` + `SOFTMAX`)"
            elif "LayerNorm" in name:
                role = "LayerNorm (decomposed into mean, sub, rsqrt, …)"
            elif op in ("RESHAPE", "TRANSPOSE"):
                role = "`RESHAPE` / `TRANSPOSE`"
        out.append((section, role))
    return out


STAGE0_INDEX = SECTIONS.index(STAGE0)
DEC0_INDEX = SECTIONS.index(DEC0)


def subtract_floor(profile: dict[str, Any]) -> dict[str, Any]:
    """The profile with its cheapest op's time taken off every op: an upper bound on the fixed cost of one call into
    the runtime, which a lone op pays and an op inside the full model does not (about 20 µs in LiteRT.js's wasm)."""
    floor = min(r["ms"] for r in profile["rows"])
    rows = [{**r, "ms": r["ms"] - floor} for r in profile["rows"]]
    return {**profile, "rows": rows, "floor_ms": floor}


def markdown(profiles: list[dict[str, Any]], top: int, min_share: float) -> str:
    """Tables by section, op type, encoder role, decoder role, and the most expensive single ops."""
    for p in profiles:
        p["classes"] = classify(p["rows"])
        p["total"] = sum(r["ms"] for r in p["rows"])
    first = profiles[0]
    floors = any("floor_ms" in p for p in profiles)
    lines: list[str] = [
        "| Runtime | Full model | Sum of ops |" + " Per-call floor subtracted |" * floors,
        "| :--- | ---: | ---: |" + " ---: |" * floors,
    ]
    lines += [
        f"| {p['label']} | {p['full_ms']:.1f} ms | {p['total']:.1f} ms |"
        + f" {1e3 * p.get('floor_ms', 0):.1f} µs × {len(p['rows'])} |" * floors
        for p in profiles
    ]
    lines.append("")

    def table(title: str, key: Any, order: list[str] | None = None, op_type: bool = False) -> None:
        sums = [collections.defaultdict(float) for _ in profiles]
        counts: collections.Counter[str] = collections.Counter()
        for p, s in zip(profiles, sums):
            for r, c in zip(p["rows"], p["classes"]):
                if (k := key(r, c)) is not None:
                    s[k] += r["ms"]
                    counts[k] += p is first
        keys = [k for k in (order or sorted(sums[0], key=lambda k: -sums[0][k])) if k in sums[0]]
        if min_share:
            keys = [k for k in keys if any(s[k] / p["total"] >= min_share for p, s in zip(profiles, sums))]
        header = "".join(f" {p['label']} (ms) | Share |" for p in profiles)
        lines.extend([f"| {title} | Ops |{header}", "| :--- | ---: |" + " ---: | ---: |" * len(profiles)])
        for k in keys:
            label = f"`{k}`" if op_type else k
            cells = "".join(f" {s[k]:.2f} | {100 * s[k] / p['total']:.1f}% |" for p, s in zip(profiles, sums))
            lines.append(f"| {label} | {counts[k]} |{cells}")
        lines.append("")

    def encoder(c: tuple[str, str]) -> bool:
        return c[0].startswith("Encoder") or c[0] == STEM

    table("Section", lambda r, c: c[0], SECTIONS)
    table("Op type", lambda r, c: r["op"], op_type=True)
    table("Role", lambda r, c: c[1] if encoder(c) else None)
    table("Role", lambda r, c: c[1] if c[0].startswith("Decoder") else None)

    others = [{r["i"]: r["ms"] for r in p["rows"]} for p in profiles[1:]]
    header = "".join(f" {p['label']} (ms) |" for p in profiles)
    lines.extend(
        [
            f"| Op index | Op | Section | Role | Output |{header}",
            "| ---: | :--- | :--- | :--- | :--- |" + " ---: |" * len(profiles),
        ]
    )
    for r, (section, role) in sorted(zip(first["rows"], first["classes"]), key=lambda x: -x[0]["ms"])[:top]:
        shape = r["shape"][1:] if r["shape"][0] == 1 else r["shape"]
        cells = f" {r['ms']:.2f} |" + "".join(f" {o.get(r['i'], float('nan')):.2f} |" for o in others)
        lines.append(
            f"| {r['i']} | `{r['op']}` | {section.split(' (')[0]} | {role} | {'×'.join(map(str, shape))} |{cells}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path, nargs="?", help=".tflite model to profile")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4], help="thread counts, profiled in turn")
    parser.add_argument("--full-runs", type=int, default=100, help="timed runs of the whole model")
    parser.add_argument("--op-runs", type=int, default=30, help="timed runs of each one-op model")
    parser.add_argument("--top", type=int, default=15, help="rows in the most-expensive-ops table")
    parser.add_argument("--min-share", type=float, default=0.001, help="drop table rows below this share everywhere")
    parser.add_argument("--json-dir", type=Path, help="also write the raw per-op times here, one JSON per thread count")
    parser.add_argument("-o", "--output", type=Path, help="write the markdown tables here instead of stdout")
    parser.add_argument(
        "--export-ops",
        type=Path,
        metavar="DIR",
        help="only write the one-op models to DIR (for profile_litert_wasm.mjs)",
    )
    parser.add_argument(
        "--from-json", type=Path, nargs="+", metavar="JSON", help="make the tables from saved profiles, timing nothing"
    )
    parser.add_argument(
        "--subtract-floor",
        action="store_true",
        help="take each profile's cheapest op time (the fixed per-call cost) off every op, for wasm profiles",
    )
    args = parser.parse_args()
    if args.from_json:
        profiles = [json.loads(path.read_text()) for path in args.from_json]
        for p in profiles:  # profiles saved before labels were added
            p.setdefault("label", f"{p['threads']} thread{'s' * (p['threads'] > 1)}")
    else:
        if args.model is None:
            parser.error("a model is needed unless --from-json is given")
        profiler = OpProfiler(args.model)
        if args.export_ops:
            profiler.export_ops(args.export_ops)
            return
        profiles = [profiler.profile(t, args.full_runs, args.op_runs) for t in args.threads]
        if args.json_dir:
            args.json_dir.mkdir(parents=True, exist_ok=True)
            for p in profiles:
                path = args.json_dir / f"{args.model.stem}-t{p['threads']}.json"
                path.write_text(json.dumps(p))
                logger.info(f"wrote {path}")
    if args.subtract_floor:
        profiles = [subtract_floor(p) for p in profiles]
    tables = markdown(profiles, args.top, args.min_share)
    if args.output:
        args.output.write_text(tables)
        logger.info(f"wrote {args.output}")
    else:
        print(tables)


if __name__ == "__main__":
    main()
