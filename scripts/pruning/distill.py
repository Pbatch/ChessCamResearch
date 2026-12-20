"""Prune a located model (recognizer + position head, e.g. v5) and distil it back from the unpruned one.

Pruning, applied before training:
  - `drop` / `extra_drop`: residual encoder blocks ("stage.index") replaced by identities, before and after loading
    `student_init` (a previous run's weights, which still have the `extra_drop` blocks).
  - `prune`: hidden channels of UIB / EdgeResidual blocks removed, e.g. "2=0.25" for a quarter of every stage-2
    block's expansion channels. Each channel is scored by its mean absolute activation times the norm of its column
    in the block's projection conv, on TRAIN batches; each block keeps the top-scoring channels, a multiple of 8.

Distillation: teacher and student see the same augmented batch. The loss is the KL divergence from the piece teacher
(`piece_teacher`, at `teacher_res`, or else the unpruned model) at temperature 2, plus 0.5 x the cross-entropy with
the labels, plus the L1 distance to the unpruned model's square positions and log-uncertainties. All datasets, TRAIN
splits only; VAL images only for scoring. Each epoch saves located_ep{N}.pt and the run's slim.json (dropped blocks
and pruned widths), which `load_slim` and `scripts/pruning/to_safetensors.py` read.

Run on Modal with scripts/pruning/distill_modal.py. v6 was made in two runs from v5: --drop 3.3,3.4,3.5,3.6,3.8,3.9,3.10;
then --student-init <that run>/located_ep2.pt --extra-drop 3.1,3.2,3.7 --prune 2=0.25 (3 epochs each, DINOv3-B piece
teacher at 512 px)."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from camera_chess.chessqueries.core import Split
from camera_chess.chessqueries.data import DatasetName, get_dataset
from camera_chess.chessqueries.data.gpu_augment import colour_jitter, sample_homographies, square_uint8, warp
from camera_chess.chessqueries.data.transforms import IMAGENET_MEAN, IMAGENET_STD, Augment, build_transform
from camera_chess.chessqueries.train.training_job import ALL_TRAIN_DATASETS
from scripts.position.train import build_model


def val_cache(per_dataset: int = 150) -> dict:
    """Up to `per_dataset` VAL images per dataset (seed 0)"""
    tf = build_transform(320, train=False)
    xs, ys, tags = [], [], []
    for name in DatasetName:
        try:
            ds = get_dataset(name).torch_dataset(Split.VAL, transform=tf, allow_partial=True)
        except Exception:  # noqa: BLE001, S112 - test-only datasets have no VAL split
            continue
        idx = list(range(len(ds)))
        random.Random(0).shuffle(idx)
        for i in idx[:per_dataset]:
            x, y = ds[i]
            xs.append(x.half())
            ys.append(y)
            tags.append(name.value)
    return {"x": torch.stack(xs), "y": torch.stack(ys), "tag": tags}


@torch.no_grad()
def run(model, C, bs=48):
    outs = [[], [], []]
    for i in range(0, len(C["x"]), bs):
        lo, xy, ls = model(C["x"][i : i + bs].cuda().float())
        for o, t in zip(outs, (lo, xy, ls)):
            o.append(t.float().cpu())
    return [torch.cat(o) for o in outs]


def score(out, C, base) -> dict:
    lo, xy, ls = out
    sq = (lo.argmax(-1) == C["y"]).float()
    board = sq.min(1).values
    tags = np.array(C["tag"])
    blo, bxy, bls = base
    d = (xy - bxy).norm(dim=-1) * 8
    return {
        "sq_acc": sq.mean().item(),
        "board": board.mean().item(),
        "macro_board": float(np.mean([board[tags == t].mean() for t in sorted(set(tags))])),
        "agree": (lo.argmax(-1) == blo.argmax(-1)).float().mean().item(),
        "dxy_med": d.median().item(),
        "dxy_p99": d.quantile(0.99).item(),
        "dlogsig": (ls - bls).abs().mean().item(),
    }


def _hidden(block: Any) -> tuple[nn.Module, list[nn.Conv2d], list[nn.modules.batchnorm._BatchNorm], nn.Conv2d]:
    """A block's hidden channels: (module whose output is the post-activation hidden tensor, convs whose
    outputs are those channels, their BatchNorms, the conv that reads them)"""
    kind = type(block).__name__
    if kind == "UniversalInvertedResidual":
        assert isinstance(block.layer_scale, nn.Identity), "layer scale is not handled"
        mid = not isinstance(block.dw_mid, nn.Identity)
        outs = [block.pw_exp.conv] + ([block.dw_mid.conv] if mid else [])
        bns = [block.pw_exp.bn] + ([block.dw_mid.bn] if mid else [])
        return (block.dw_mid if mid else block.pw_exp), outs, bns, block.pw_proj.conv
    if kind == "EdgeResidual":
        assert isinstance(block.se, nn.Identity) and isinstance(block.aa, nn.Identity), "SE / anti-aliasing not handled"
        return block.bn1, [block.conv_exp], [block.bn1], block.conv_pwl
    raise TypeError(kind)


def _cut_out(conv: nn.Conv2d, idx: torch.Tensor) -> None:
    depthwise = conv.groups > 1 and conv.groups == conv.in_channels == conv.out_channels
    conv.weight = nn.Parameter(conv.weight.data[idx].clone())
    if conv.bias is not None:
        conv.bias = nn.Parameter(conv.bias.data[idx].clone())
    conv.out_channels = len(idx)
    if depthwise:
        conv.in_channels = conv.groups = len(idx)


def _cut_bn(bn: nn.modules.batchnorm._BatchNorm, idx: torch.Tensor) -> None:
    bn.weight = nn.Parameter(bn.weight.data[idx].clone())
    bn.bias = nn.Parameter(bn.bias.data[idx].clone())
    bn.running_mean = cast(torch.Tensor, bn.running_mean)[idx].clone()
    bn.running_var = cast(torch.Tensor, bn.running_var)[idx].clone()
    bn.num_features = len(idx)


def parse_prune(spec: str) -> dict[str, float]:
    """'2=0.25,0.0=0.25' -> block-name prefix ('2' is all of stage 2, '0.0' one block) -> fraction to remove"""
    return {k: float(v) for k, v in (p.split("=") for p in filter(None, spec.split(",")))}


def target_blocks(encoder: Any, spec: dict[str, float]) -> dict[str, tuple[nn.Module, float]]:
    out = {}
    for si, stage in enumerate(encoder.blocks):
        for bi, block in enumerate(stage):
            name = f"{si}.{bi}"
            hits = [f for p, f in spec.items() if name == p or name.startswith(p + ".")]
            if hits and not isinstance(block, nn.Identity):
                out[name] = (block, hits[-1])
    return out


@torch.no_grad()
def hidden_importance(model: nn.Module, blocks: dict, batches) -> dict[str, torch.Tensor]:
    """E|a| of each hidden channel (after its activation) times the norm of the reading conv's column:
    the activation-aware score that beat weight magnitude and random in the one-shot tests"""
    sums, hooks = {}, []
    for name, (block, _) in blocks.items():
        tap = _hidden(block)[0]
        hooks.append(
            tap.register_forward_hook(
                lambda m, i, o, n=name: sums.__setitem__(n, sums.get(n, 0) + o.float().abs().mean((0, 2, 3)))
            )
        )
    was = model.training
    model.eval()
    n = 0
    for x in batches:
        model(x)
        n += 1
    model.train(was)
    for h in hooks:
        h.remove()
    return {k: (sums[k] / n) * _hidden(blocks[k][0])[3].weight.flatten(1).norm(dim=0) for k in blocks}


def prune_hidden(model: nn.Module, blocks: dict, importance: dict[str, torch.Tensor], round_to: int = 8) -> dict:
    """Remove the lowest-scoring fraction of each block's hidden channels, keeping a multiple of `round_to`"""
    widths = {}
    for name, (block, frac) in blocks.items():
        _, outs, bns, reader = _hidden(block)
        c = outs[0].out_channels
        keep_n = max(round_to, round(c * (1 - frac) / round_to) * round_to)
        idx = importance[name].argsort(descending=True)[:keep_n].sort().values
        for conv in outs:
            _cut_out(conv, idx)
        for bn in bns:
            _cut_bn(bn, idx)
        assert reader.groups == 1
        reader.weight = nn.Parameter(reader.weight.data[:, idx].clone())
        reader.in_channels = keep_n
        widths[name] = [c, keep_n]
    return widths


def fit_widths(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Resize convs and BatchNorms to the shapes in a pruned state dict, so a strict load then works"""
    for name, m in model.named_modules():
        w = state.get(f"{name}.weight")
        if w is None or not isinstance(m, nn.Conv2d | nn.modules.batchnorm._BatchNorm) or w.shape == m.weight.shape:
            continue
        idx = torch.arange(w.shape[0], device=m.weight.device)
        if isinstance(m, nn.Conv2d):
            _cut_out(m, idx)
            m.in_channels = w.shape[1] * m.groups
            m.weight = nn.Parameter(torch.empty(w.shape, device=m.weight.device))
        else:
            _cut_bn(m, idx)


def load_slim(init: str, located: str, run_dir: Path, ckpt: str, device: str = "cuda") -> nn.Module:
    """Rebuild a student saved by `train` (its slim.json says which blocks were dropped)"""
    cfg = json.loads((run_dir / "slim.json").read_text())
    model = build_model(Path(init), device=device, resume_path=Path(located))[0]
    for s in cfg["drop"]:
        si, bi = map(int, s.split("."))
        model.rec.encoder.blocks[si][bi] = nn.Identity()
    state = torch.load(run_dir / ckpt, map_location=device, weights_only=True)
    fit_widths(model, state)
    model.load_state_dict(state, strict=True)
    return model.eval()


def train(
    init: str,
    located: str,
    out_dir: Path,
    *,
    drop: str,
    epochs: int,
    bs: int = 32,
    lr: float = 1e-4,
    ce_weight: float = 0.5,
    pos_weight: float = 1.0,
    workers: int = 8,
    piece_teacher: str | None = None,
    teacher_res: int = 320,
    max_steps: int = 0,
    student_init: str | None = None,
    extra_drop: str = "",
    prune: str = "",
    importance_batches: int = 64,
    wandb_run=None,
    commit=lambda: None,
) -> list[dict]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = [
        get_dataset(d).torch_dataset(Split.TRAIN, transform=square_uint8(teacher_res), uint8=True)
        for d in ALL_TRAIN_DATASETS
    ]
    sizes = [len(d) for d in parts]
    ds = torch.utils.data.ConcatDataset(parts)
    weights = torch.cat([torch.full((n,), n**-0.5) for n in sizes])
    sampler = torch.utils.data.WeightedRandomSampler(weights.tolist(), num_samples=len(ds), replacement=True)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=bs,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    print(
        f"{len(ds)} train images from {len(parts)} datasets ({dict(zip([d.value for d in ALL_TRAIN_DATASETS], sizes))}), "
        f"{len(dl)} steps/epoch",
        flush=True,
    )

    teacher = build_model(Path(init), device="cuda", resume_path=Path(located))[0].eval()
    # Optional separate piece teacher (e.g. the DINOv3 model v5 was distilled from), run at its own size
    ptm = None
    if piece_teacher:
        from camera_chess.chessqueries.models.checkpoint import load_safetensors_model

        ptm = load_safetensors_model(Path(piece_teacher), device="cuda").float().eval()
        for q in ptm.parameters():
            q.requires_grad = False
        print(f"piece teacher {piece_teacher} at {teacher_res}px", flush=True)
    for q in teacher.parameters():
        q.requires_grad = False
    student = build_model(Path(init), device="cuda", resume_path=Path(located))[0]
    for s in filter(None, drop.split(",")):
        si, bi = map(int, s.split("."))
        student.rec.encoder.blocks[si][bi] = nn.Identity()
    if student_init:  # an already slimmed student's weights, e.g. a previous run's located_ep*.pt
        student.load_state_dict(torch.load(student_init, map_location="cuda", weights_only=True), strict=True)
        print(f"student initialised from {student_init}", flush=True)
    # Blocks dropped after loading the student's weights (the student checkpoint still has them)
    for s in filter(None, extra_drop.split(",")):
        si, bi = map(int, s.split("."))
        assert getattr(student.rec.encoder.blocks[si][bi], "has_skip", False), f"block {s} has no residual"
        student.rec.encoder.blocks[si][bi] = nn.Identity()
    mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)

    @torch.no_grad()
    def prep(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Augmented, normalised batch at 320px for the student and v5, and at teacher_res for the piece teacher"""
        x = x.cuda(non_blocking=True).float() / 255.0
        x = colour_jitter(
            warp(x, sample_homographies(x.shape[0], teacher_res, teacher_res, Augment.GEOMETRIC_MILD, x.device))
        )
        big = (x - mean) / std
        if teacher_res == 320:
            return big, big
        return F.interpolate(big, size=(320, 320), mode="bilinear", antialias=True, align_corners=False), big

    widths = {}
    if prune:
        blocks = target_blocks(student.rec.encoder, parse_prune(prune))
        it = iter(dl)
        imp = hidden_importance(student, blocks, (prep(next(it)[0])[0] for _ in range(importance_batches)))
        widths = prune_hidden(student, blocks, imp)
        print(f"pruned hidden widths (from {importance_batches} TRAIN batches): {json.dumps(widths)}", flush=True)
    dropped = [s for s in drop.split(",") + extra_drop.split(",") if s]
    (out_dir / "slim.json").write_text(json.dumps({"drop": dropped, "pruned_widths": widths}, indent=1) + "\n")
    n_params = sum(q.numel() for q in student.parameters())
    print(f"student: {n_params / 1e6:.2f}M params, dropped {dropped}", flush=True)
    if wandb_run is not None:
        wandb_run.summary.update({"student_params": n_params, "pruned_widths": widths, "dropped_blocks": dropped})
    student.set_encoder_trainable(True)
    student.train()
    params = [q for q in student.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    total = epochs * len(dl)
    warm = min(300, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    )
    C = val_cache()
    teacher.eval()
    base = run(teacher, C)
    print(f"VAL cache: {len(C['y'])} images", flush=True)

    def evaluate(step: int, tag: str, epoch: int | None = None) -> dict:
        student.eval()
        r = score(run(student, C), C, base)
        student.train()
        print(tag, json.dumps({k: round(v, 5) for k, v in r.items()}), flush=True)
        if wandb_run is not None:
            wandb_run.log(
                {f"val/{k}": v for k, v in r.items()} | ({"epoch": epoch} if epoch is not None else {}), step=step
            )
        return {"step": step, "epoch": epoch, **r}

    log = [evaluate(0, "before training")]
    step, t0, T = 0, time.time(), 2.0
    for ep in range(epochs):
        for x, y in dl:
            x, big = prep(x)
            y = y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    tl, txy, tls = teacher(x)
                    if ptm is not None:
                        tl = ptm(big)
                sl, sxy, sls = student(x)
            sl, sxy, sls, tl, txy, tls = (t.float() for t in (sl, sxy, sls, tl, txy, tls))
            kd = (
                F.kl_div(F.log_softmax(sl / T, -1), F.log_softmax(tl / T, -1), log_target=True, reduction="none")
                .sum(-1)
                .mean()
                * T
                * T
            )
            ce = F.cross_entropy(sl.reshape(-1, 13), y.reshape(-1))
            pos = (sxy - txy).abs().sum(-1).mean() * 8 + 0.1 * (sls - tls).abs().mean()
            loss = kd + ce_weight * ce + pos_weight * pos
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0 and wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": loss.item(),
                        "train/kd": kd.item(),
                        "train/ce": ce.item(),
                        "train/pos": pos.item(),
                        "train/lr": sched.get_last_lr()[0],
                    },
                    step=step,
                )
            if step % 100 == 0:
                el = time.time() - t0
                print(
                    f"ep {ep} step {step}/{total} loss {loss.item():.4f} | {el / step * 1e3:.0f} ms/step, "
                    f"eta {(total - step) * el / step / 60:.0f} min",
                    flush=True,
                )
            if max_steps and step >= max_steps:
                break
        torch.save(student.state_dict(), out_dir / f"located_ep{ep}.pt")
        log.append(evaluate(step, f"after epoch {ep}", ep))
        (out_dir / "log.json").write_text(json.dumps(log, indent=1) + "\n")
        commit()
    return log
