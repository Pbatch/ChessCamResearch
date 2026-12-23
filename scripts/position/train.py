"""Stage 2 training: attach and train a per-square position head on a Stage 1 ChessQueries model.

Teaches each decoded square query where its square centre `(x, y)` sits in `[0, 1]` input coordinates plus its
uncertainty `log sigma` via isotropic 2D Gaussian NLL, while preserving piece recognition with cross-entropy +
self-distillation (`KD=teacher`: distill only on tight/exact board crops, pure CE on wide/full frames).

One command runs the full two-phase recipe with optimal defaults:
  Phase 1 (frozen encoder):   12 epochs, decoder 1e-4, position head 1e-3
  Phase 2 (unfrozen encoder):  1 epoch,  0.5x LR, encoder at 0.1x decoder LR (BatchNorm stays frozen)

Usage:
    uv run python -m scripts.position.train \\
        --init models/chessq-mnv4-conv-m-320-v3-fp32.safetensors \\
        --run-name pos-v4
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from camera_chess.chessqueries.core import PIECE_SYMBOLS
from camera_chess.chessqueries.data.gpu_augment import colour_jitter, sample_homographies, warp
from camera_chess.chessqueries.data.transforms import IMAGENET_MEAN, IMAGENET_STD, Augment
from camera_chess.chessqueries.models.checkpoint import load_safetensors_model, read_safetensors_metadata
from camera_chess.config import REPO_ROOT, get_config

CL = PIECE_SYMBOLS
BOARD = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float32)
CENTRES = np.array([[(i % 8) + 0.5, (i // 8) + 0.5] for i in range(64)], dtype=np.float32)

# Validation crop margins around the board's box: (left, right, above, below) in board widths / height.
CENTRE = (0.05, 0.05, 0.12, 0.05)

ENCODER_PARTS = ("rec.encoder.", "rec.memory_proj.", "rec.level_emb.")

FIXED_TRAIN_KEYS = (
    "corner",
    "chesscam",
    "chessflow_pos",
    "extra",
    "slcc",
    "chessred_pseudo",
    "madd_chess_club_pos",
    "charlotte_chess_pos",
    "chessbase_india_pos",
    "anna_cramling_pos",
    "coffeechess_pos",
)


@dataclass
class TrainConfig:
    init: Path
    run_name: str
    data: Path = REPO_ROOT / "dist" / "posdata-v3"
    out_dir: Path | None = None
    resolution: int | None = None
    frozen_epochs: int = 12
    unfreeze_epochs: int = 1
    batch_size: int = 32
    lr_decoder: float = 1e-4
    lr_pos: float = 1e-3
    unfreeze_lr_scale: float = 0.5
    enc_lr_mult: float = 0.1
    pos_weight: float = 0.1
    kd: str = "teacher"  # "teacher" (tight crops only) or "all"
    rotate: bool = True
    yunker_per_epoch: int = 10000
    crops_per_epoch: int = 10000
    workers: int = 12
    seed: int = 0
    resume: Path | None = None
    wandb_project: str = "chessqueries-position"
    wandb_mode: Literal["online", "offline", "disabled"] = "offline"


def resolve_resolution(init_path: Path, resolution: int | None) -> int:
    if resolution is not None:
        return resolution
    meta = read_safetensors_metadata(init_path)
    return int(meta.get("resolution", 320))


def crop_exact(img: np.ndarray, corners: list | np.ndarray, res: int) -> tuple[np.ndarray, np.ndarray]:
    """The board's axis-aligned box, exactly (no margin), resized to `res x res`; and square centres in its pixels."""
    c = np.asarray(corners, dtype=np.float32)
    x0, y0 = np.floor(c.min(0)).astype(int)
    x1, y1 = np.ceil(c.max(0)).astype(int)
    h, w = img.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    Hm = cv2.getPerspectiveTransform(BOARD, c)
    pts = cv2.perspectiveTransform(CENTRES[None], Hm)[0]
    pts = (pts - [x0, y0]) * [res / (x1 - x0), res / (y1 - y0)]
    return cv2.resize(out, (res, res), interpolation=cv2.INTER_AREA), pts.astype(np.float32)


def crop_box(
    img: np.ndarray, corners: list | np.ndarray, box: tuple[float, float, float, float], res: int
) -> tuple[np.ndarray, np.ndarray]:
    """`box` (x0, y0, x1, y1) of the image, zero-filled outside it as in the app, resized to `res x res`."""
    c = np.asarray(corners, dtype=np.float32)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(np.floor(box[0])), int(np.floor(box[1])), int(np.ceil(box[2])), int(np.ceil(box[3]))
    out = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    Hm = cv2.getPerspectiveTransform(BOARD, c)
    pts = cv2.perspectiveTransform(CENTRES[None], Hm)[0]
    pts = (pts - [x0, y0]) * [res / (x1 - x0), res / (y1 - y0)]
    return cv2.resize(out, (res, res), interpolation=cv2.INTER_AREA), pts.astype(np.float32)


def margin_box(
    corners: list | np.ndarray, margins: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """The board's box with `margins` (left, right, above, below) as in CENTRE."""
    c = np.asarray(corners, dtype=np.float32)
    lo, hi = c.min(0), c.max(0)
    w, h = hi - lo
    left, right, above, below = margins
    return float(lo[0] - left * w), float(lo[1] - above * w), float(hi[0] + right * w), float(hi[1] + below * h)


def crop_centred(img: np.ndarray, corners: list | np.ndarray, res: int) -> tuple[np.ndarray, np.ndarray]:
    """The crop auto-crop reads (used for validation)."""
    return crop_box(img, corners, margin_box(corners, CENTRE), res)


def crop_loose(
    img: np.ndarray, corners: list | np.ndarray, res: int, u: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """A random box around the board: 25% exact, 15% the whole image, else 1-3x the board's box shifted at random."""
    c = np.asarray(corners, dtype=np.float32)
    h, w = img.shape[:2]
    lo, hi = c.min(0), c.max(0)
    size = hi - lo
    u = random.random() if u is None else u
    if u < 0.25:
        box = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    elif u < 0.40:
        box = (0.0, 0.0, float(w), float(h))
    else:
        s = random.uniform(1.0, 3.0)
        sw = max(size[0] * s, size[0] * 0.95)
        sh = max(size[1] * s * random.uniform(0.8, 1.25), size[1] * 0.95)
        cx = (lo[0] + hi[0]) / 2 + random.uniform(-0.5, 0.5) * (sw - size[0] + 0.1 * size[0])
        cy = (lo[1] + hi[1]) / 2 + random.uniform(-0.5, 0.5) * (sh - size[1] + 0.1 * size[1])
        box = (float(cx - sw / 2), float(cy - sh / 2), float(cx + sw / 2), float(cy + sh / 2))
    return crop_box(img, c, box, res)


class PositionDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[dict], data_root: Path, res: int, kd: str) -> None:
        self.items = items
        self.data_root = data_root
        self.res = res
        self.kd = kd

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        it = self.items[index]
        path = Path(it["image"]) if Path(it["image"]).is_absolute() else self.data_root / it["image"]
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        kd_w = 1.0
        if "corners" in it:
            u = random.random()
            img, pts = crop_loose(img, it["corners"], self.res, u)
            has = 1.0
            kd_w = 1.0 if self.kd == "all" or u < 0.25 else 0.0
        elif "centres" in it:
            h, w = img.shape[:2]
            pts = (np.asarray(it["centres"], dtype=np.float32) * [self.res / w, self.res / h]).astype(np.float32)
            has = 1.0
            img = cv2.resize(img, (self.res, self.res), interpolation=cv2.INTER_AREA)
        else:
            img = cv2.resize(img, (self.res, self.res), interpolation=cv2.INTER_AREA)
            pts = np.zeros((64, 2), np.float32)
            has = 0.0
        labels = torch.tensor([CL.index(ch) for ch in it["board"]])
        return (
            torch.from_numpy(img).permute(2, 0, 1),
            torch.from_numpy(pts),
            torch.tensor(has),
            labels,
            torch.tensor(kd_w),
        )


class Located(nn.Module):
    """The recognizer plus a per-square position head on the decoded (normed) square features."""

    def __init__(self, rec: Any) -> None:
        super().__init__()
        self.rec: Any = rec
        dim = rec.norm.normalized_shape[0]
        hidden, out = nn.Linear(dim, dim), nn.Linear(dim, 3)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        self.pos = nn.Sequential(hidden, nn.GELU(), out)
        self.encoder_unfrozen = False

    def set_encoder_trainable(self, trainable: bool) -> None:
        self.encoder_unfrozen = trainable
        for name, p in self.named_parameters():
            if name.startswith(ENCODER_PARTS):
                p.requires_grad = trainable

    def memory(self, x: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(self.encoder_unfrozen and torch.is_grad_enabled()):
            return self.rec.cnn_memory(self.rec.encoder(x))

    def decode(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, _ = self.rec.decoder(self.rec.queries(memory.shape[0]), memory)
        h = self.rec.norm(h)
        p = self.pos(h)
        return self.rec.head(h), p[..., :2] + 0.5, p[..., 2].clamp(-7, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.decode(self.memory(x))


def build_model(
    init_path: Path,
    device: str = "cuda",
    unfreeze: bool = False,
    resume_path: Path | None = None,
) -> tuple[Located, nn.Module]:
    rec = load_safetensors_model(init_path, device="cpu").float()
    teacher = copy.deepcopy(rec).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    model = Located(rec)
    model.set_encoder_trainable(unfreeze)
    if resume_path is not None:
        model.load_state_dict(torch.load(resume_path, map_location="cpu", weights_only=True))
    return model.to(device), teacher.to(device)


def rot90_batch(x: torch.Tensor, pts: torch.Tensor, has: torch.Tensor, res: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random quarter turns of each image with positions (anticlockwise k times), points turned with it."""
    k = torch.randint(0, 4, (x.shape[0],), device=x.device) * (has > 0).long()
    xs, ps = [], []
    for img, p, kk in zip(x, pts, k.tolist()):
        for _ in range(kk):
            img = torch.rot90(img, 1, dims=(1, 2))
            p = torch.stack([p[:, 1], res - p[:, 0]], -1)
        xs.append(img)
        ps.append(p)
    return torch.stack(xs), torch.stack(ps)


def augment_batch(
    img_u8: torch.Tensor,
    pts: torch.Tensor,
    has: torch.Tensor,
    res: int,
    rotate: bool,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = img_u8.float() / 255.0
    if rotate:
        x, pts = rot90_batch(x, pts, has, res)
    Hs = sample_homographies(x.shape[0], res, res, Augment.GEOMETRIC_MILD, x.device)
    x = warp(x, Hs)
    p = torch.cat([pts, torch.ones_like(pts[..., :1])], -1) @ Hs.transpose(1, 2)
    pts = p[..., :2] / p[..., 2:]
    x = colour_jitter(x)
    return (x - mean) / std, pts


def compute_losses(
    model: Located,
    teacher: Any,
    x: torch.Tensor,
    pts: torch.Tensor,
    has: torch.Tensor,
    labels: torch.Tensor,
    kdw: torch.Tensor,
    res: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    memory = model.memory(x)
    logits, xy, logs = model.decode(memory)
    with torch.no_grad():
        tmem = teacher.cnn_memory(teacher.encoder(x)) if model.encoder_unfrozen else memory
        th, _ = teacher.decoder(teacher.queries(x.shape[0]), tmem)
        tlog = teacher.head(teacher.norm(th))
    ce = F.cross_entropy(logits.reshape(-1, 13), labels.reshape(-1))
    t = 2.0
    kl = (
        F.kl_div(F.log_softmax(logits / t, -1), F.log_softmax(tlog / t, -1), log_target=True, reduction="none")
        .sum(-1)
        .mean(-1)
    )
    kd = (kl * kdw).sum() / kdw.sum().clamp_min(1) * t * t
    target = pts / res
    d2 = ((xy - target) ** 2).sum(-1)
    nll = d2 / (2 * torch.exp(2 * logs)) + 2 * logs
    inside = ((target > -0.1) & (target < 1.1)).all(-1).float()
    w = has[:, None].expand_as(nll) * inside
    pos = (nll * w).sum() / w.sum().clamp_min(1)
    err = (d2.sqrt() * w).sum() / w.sum().clamp_min(1)
    return ce, kd, pos, err


@torch.no_grad()
def validate(
    model: Located,
    val: dict[str, list[dict]],
    data_root: Path,
    res: int,
    device: str = "cuda",
) -> dict[str, float]:
    """Per source: median/p90 square-centre error in squares and reading accuracy (exact, centred, full)."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    model.eval()
    out: dict[str, float] = {}
    for src, items in val.items():
        modes = (
            ("exact",)
            + (("centred",) if all("corners" in it for it in items) else ())
            + (("full",) if src.endswith("_pos") else ())
        )
        for mode in modes:
            errs, accs = [], []
            for k in range(0, len(items), 64):
                batch = items[k : k + 64]
                xs, Hs, Ls = [], [], []
                for it in batch:
                    img = cv2.cvtColor(cv2.imread(str(data_root / it["image"])), cv2.COLOR_BGR2RGB)
                    h, w = img.shape[:2]
                    if "corners" in it and mode == "exact":
                        c_res, pts = crop_exact(img, it["corners"], res)
                    elif mode == "centred":
                        c_res, pts = crop_centred(img, it["corners"], res)
                    else:
                        c_res = cv2.resize(img, (res, res), interpolation=cv2.INTER_AREA)
                        if "corners" in it:
                            Hm = cv2.getPerspectiveTransform(BOARD, np.asarray(it["corners"], dtype=np.float32))
                            pts = cv2.perspectiveTransform(CENTRES[None], Hm)[0] * [res / w, res / h]
                        else:
                            pts = np.asarray(it["centres"], dtype=np.float32) * [res / w, res / h]
                    xs.append(torch.from_numpy(c_res).permute(2, 0, 1))
                    Hs.append(cv2.findHomography(CENTRES, np.asarray(pts, dtype=np.float32))[0])
                    Ls.append([CL.index(ch) for ch in it["board"]])
                x = (torch.stack(xs).to(device).float() / 255.0 - mean) / std
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    logits, xy, _ = model(x)
                xy_px = xy.float().cpu().numpy() * res
                pred = logits.argmax(-1).cpu().numpy()
                for p, Hb, L, pr in zip(xy_px, Hs, Ls, pred):
                    back = cv2.perspectiveTransform(np.float32(p)[None], np.linalg.inv(Hb))[0]
                    errs.append(np.linalg.norm(back - CENTRES, axis=1))
                    accs.append((pr == np.array(L)).mean())
            E = np.concatenate(errs)
            out[f"val/{src}/{mode}/median_err_sq"] = float(np.median(E))
            out[f"val/{src}/{mode}/p90_err_sq"] = float(np.percentile(E, 90))
            out[f"val/{src}/{mode}/acc"] = float(np.mean(accs))
    model.train()
    model.rec.encoder.eval()
    return out


def _position_sources(tr: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    """Training items used in full every epoch, and the Yunker ones sampled from"""
    return [x for k in FIXED_TRAIN_KEYS for x in tr.get(k, [])], tr["yunker_pos"] + tr.get("yunker_extra_pos", [])


def planned_items(tr: dict[str, list[dict]], cfg: TrainConfig) -> int:
    """How many items an epoch is planned to have, which sets the learning rate schedule's length"""
    fixed, yunker_pos = _position_sources(tr)
    return len(fixed) + min(cfg.yunker_per_epoch, len(yunker_pos)) + cfg.crops_per_epoch


def epoch_items(tr: dict[str, list[dict]], cfg: TrainConfig, rng: random.Random) -> list[dict]:
    """One epoch's items: the fixed sources, then samples of Yunker positions and of crops, half of the crops from
    the other channels when there are any"""
    fixed, yunker_pos = _position_sources(tr)
    yunker_crops = tr["yunker_crops"]
    other_crops = tr.get("extra_crops", []) + tr.get("anna_cramling_crops", [])
    n_other = min(cfg.crops_per_epoch // 2, len(other_crops))
    crops = rng.sample(yunker_crops, min(cfg.crops_per_epoch - n_other, len(yunker_crops)))
    if other_crops:
        crops += rng.sample(other_crops, n_other)
    return fixed + rng.sample(yunker_pos, min(cfg.yunker_per_epoch, len(yunker_pos))) + crops


def make_optimizer(
    model: Located, cfg: TrainConfig, lr_scale: float, total_steps: int
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """AdamW with separate rates for the decoder, position head and (when unfrozen) encoder, warmed up over 100 steps
    and then cosine-decayed"""
    decoder = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("pos.") and not n.startswith(ENCODER_PARTS)
    ]
    params: list[dict[str, Any]] = [
        {"params": decoder, "lr": cfg.lr_decoder * lr_scale},
        {"params": list(model.pos.parameters()), "lr": cfg.lr_pos * lr_scale},
    ]
    if model.encoder_unfrozen:
        encoder = [p for n, p in model.named_parameters() if n.startswith(ENCODER_PARTS)]
        params.append({"params": encoder, "lr": cfg.lr_decoder * lr_scale * cfg.enc_lr_mult})
    opt = torch.optim.AdamW(params, weight_decay=0.01)

    def factor(step: int) -> float:
        progress = min(step, total_steps) / max(1, total_steps)
        return min(1.0, step / 100.0) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def run_phase(
    phase_name: str,
    model: Located,
    teacher: Any,
    tr: dict[str, list[dict]],
    val: dict[str, list[dict]],
    cfg: TrainConfig,
    res: int,
    epochs: int,
    unfreeze: bool,
    lr_scale: float,
    out_ckpt: Path,
    device: str = "cuda",
) -> dict[str, float]:
    import wandb

    model.set_encoder_trainable(unfreeze)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    bs = cfg.batch_size
    steps_per = planned_items(tr, cfg) // bs
    total = epochs * steps_per

    opt, sched = make_optimizer(model, cfg, lr_scale, total)

    wb_cfg = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "phase": phase_name,
        "resolution": res,
        "epochs": epochs,
        "unfreeze": unfreeze,
        "lr_scale": lr_scale,
        "steps": total,
        "train_counts": {k: len(v) for k, v in tr.items()},
        "val_counts": {k: len(v) for k, v in val.items()},
    }
    run = wandb.init(
        project=cfg.wandb_project,
        name=f"{cfg.run_name}-{phase_name}",
        mode=cfg.wandb_mode,
        dir=str(out_ckpt.parent),
        config=wb_cfg,
        reinit="finish_previous",
    )
    print(f"[{phase_name}] {json.dumps(wb_cfg)}", flush=True)

    v = validate(model, val, cfg.data, res, device)
    wandb.log({**v, "epoch": 0}, step=0)
    print(f"[{phase_name}] ep 0 val: {v}", flush=True)

    step = 0
    t0 = time.time()
    for ep in range(epochs):
        items = epoch_items(tr, cfg, random.Random(cfg.seed * 1000 + ep + (500 if unfreeze else 0)))

        dl = torch.utils.data.DataLoader(
            PositionDataset(items, cfg.data, res, cfg.kd),
            batch_size=bs,
            shuffle=True,
            num_workers=cfg.workers,
            drop_last=True,
        )
        model.train()
        model.rec.encoder.eval()
        for img, pts, has, labels, kdw in dl:
            img = img.to(device)
            pts = pts.to(device)
            has = has.to(device)
            labels = labels.to(device)
            kdw = kdw.to(device)
            with torch.no_grad():
                x, pts = augment_batch(img, pts, has, res, cfg.rotate, mean, std)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                ce, kd, pos, err = compute_losses(model, teacher, x, pts, has, labels, kdw, res)
            loss = ce + kd + cfg.pos_weight * pos
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % max(1, 3200 // bs) == 0:
                wandb.log(
                    {
                        "train/loss": loss.item(),
                        "train/ce": ce.item(),
                        "train/kd": kd.item(),
                        "train/pos_nll": pos.item(),
                        "train/err_px": err.item() * res,
                        "train/grad_norm": gn.item(),
                        "lr/decoder": sched.get_last_lr()[0],
                        "lr/pos": sched.get_last_lr()[1],
                        "epoch": step / max(1, steps_per),
                    },
                    step=step,
                )
                if step % max(1, 16000 // bs) == 0:
                    print(
                        f"[{phase_name}] ep {ep} step {step}/{total} ce {ce.item():.3f} kd {kd.item():.3f} "
                        f"pos {pos.item():.2f} err {err.item() * res:.1f}px ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
        torch.save(model.state_dict(), out_ckpt)
        v = validate(model, val, cfg.data, res, device)
        wandb.log({**v, "epoch": ep + 1}, step=step)
        print(f"[{phase_name}] ep {ep + 1} val: {v}", flush=True)

    run.summary.update({"train_seconds": time.time() - t0})
    run.finish()
    print(f"[{phase_name}] done in {time.time() - t0:.1f}s -> {out_ckpt}", flush=True)
    return v


def parse_args() -> TrainConfig:
    default_init = get_config().MODELS_ROOT / "chessq-mnv4-conv-m-320-v3-fp32.safetensors"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", type=Path, default=default_init, help="Stage 1 .safetensors checkpoint")
    p.add_argument("--run-name", required=True, help="Run name (outputs written to outputs/position/runs/<run-name>)")
    p.add_argument("--data", type=Path, default=REPO_ROOT / "dist" / "posdata-v3", help="Packed posdata directory")
    p.add_argument("--out-dir", type=Path, default=None, help="Override output directory")
    p.add_argument("--resolution", type=int, default=None, help="Input size (auto-detected from --init metadata)")
    p.add_argument("--frozen-epochs", type=int, default=12, help="Phase 1 epochs with encoder frozen (0 to skip)")
    p.add_argument("--unfreeze-epochs", type=int, default=1, help="Phase 2 epochs with encoder unfrozen (0 to skip)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr-decoder", type=float, default=1e-4)
    p.add_argument("--lr-pos", type=float, default=1e-3)
    p.add_argument("--unfreeze-lr-scale", type=float, default=0.5, help="LR multiplier for Phase 2")
    p.add_argument("--enc-lr-mult", type=float, default=0.1, help="Encoder LR relative to decoder LR in Phase 2")
    p.add_argument("--pos-weight", type=float, default=0.1)
    p.add_argument("--kd", choices=("teacher", "all"), default="teacher")
    p.add_argument("--no-rotate", action="store_true", help="Disable 90-degree rotation augmentation")
    p.add_argument("--yunker-per-epoch", type=int, default=10000)
    p.add_argument("--crops-per-epoch", type=int, default=10000)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", type=Path, default=None, help="Resume weights from an existing located.pt")
    p.add_argument("--wandb-project", default="chessqueries-position")
    p.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default="offline")
    a = p.parse_args()
    return TrainConfig(
        init=a.init,
        run_name=a.run_name,
        data=a.data,
        out_dir=a.out_dir,
        resolution=a.resolution,
        frozen_epochs=a.frozen_epochs,
        unfreeze_epochs=a.unfreeze_epochs,
        batch_size=a.batch_size,
        lr_decoder=a.lr_decoder,
        lr_pos=a.lr_pos,
        unfreeze_lr_scale=a.unfreeze_lr_scale,
        enc_lr_mult=a.enc_lr_mult,
        pos_weight=a.pos_weight,
        kd=a.kd,
        rotate=not a.no_rotate,
        yunker_per_epoch=a.yunker_per_epoch,
        crops_per_epoch=a.crops_per_epoch,
        workers=a.workers,
        seed=a.seed,
        resume=a.resume,
        wandb_project=a.wandb_project,
        wandb_mode=a.wandb_mode,
    )


def main() -> None:
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    res = resolve_resolution(cfg.init, cfg.resolution)
    out_dir = cfg.out_dir or (REPO_ROOT / "outputs" / "position" / "runs" / cfg.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads((cfg.data / "items.json").read_text())
    tr, val = data["train"], data["val"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, teacher = build_model(cfg.init, device=device, unfreeze=False, resume_path=cfg.resume)

    base_lr_scale = math.sqrt(cfg.batch_size / 32.0)
    metrics: dict[str, dict[str, float]] = {}

    if cfg.frozen_epochs > 0:
        frozen_ckpt = out_dir / ("located.pt" if cfg.unfreeze_epochs == 0 else "frozen.pt")
        metrics["frozen"] = run_phase(
            phase_name="frozen",
            model=model,
            teacher=teacher,
            tr=tr,
            val=val,
            cfg=cfg,
            res=res,
            epochs=cfg.frozen_epochs,
            unfreeze=False,
            lr_scale=base_lr_scale,
            out_ckpt=frozen_ckpt,
            device=device,
        )

    if cfg.unfreeze_epochs > 0:
        metrics["unfreeze"] = run_phase(
            phase_name="unfreeze",
            model=model,
            teacher=teacher,
            tr=tr,
            val=val,
            cfg=cfg,
            res=res,
            epochs=cfg.unfreeze_epochs,
            unfreeze=True,
            lr_scale=base_lr_scale * cfg.unfreeze_lr_scale,
            out_ckpt=out_dir / "located.pt",
            device=device,
        )

    (out_dir / "val_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
