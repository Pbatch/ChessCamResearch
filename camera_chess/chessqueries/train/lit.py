"""Lightning module + data module for the ChessQueries model."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import cast

import pytorch_lightning as pl
import torch
from loguru import logger
from pytorch_lightning.utilities.parsing import AttributeDict
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from camera_chess.chessqueries.core import NUM_PIECES, Piece, Split
from camera_chess.chessqueries.data.base import BoardImageDataset, DatasetName, get_dataset
from camera_chess.chessqueries.data.gpu_augment import GpuAugment, square_uint8, warp_attention
from camera_chess.chessqueries.data.transforms import Augment, Normalization, build_transform
from camera_chess.chessqueries.metrics import aggregate
from camera_chess.chessqueries.models.chessqueries_model import DEFAULT_ENCODER, ChessQueriesModel, HeadType
from camera_chess.chessqueries.train.teacher_cache import CachedTeacherDataset
from camera_chess.config import get_config


class Schedule(str, Enum):
    NONE = "none"
    COSINE = "cosine"  # warmup, then a cosine anneal to a floor (see _warmup_cosine_factor)


# save_hyperparameters() pickles these str-enums into checkpoints; torch>=2.6
# loads with weights_only=True by default and rejects any non-allowlisted
# global, so checkpoints fail to load without registering them.
torch.serialization.add_safe_globals([Augment, DatasetName, HeadType, Normalization, Schedule])

NUM_CLASSES = NUM_PIECES
EMPTY_CLASS = int(Piece.EMPTY)


def _spatial_attention_map(model: nn.Module, weights: torch.Tensor, size: int | None = None) -> torch.Tensor:
    """Project a decoder's (B, 64, tokens) cross-attention weights onto a normalised (B, 64, S, S) 2D grid.

    For ViTs, drops prefix tokens and reshapes the patch grid. For CNNs (two stages at strides 16 and 32),
    spreads the coarser map evenly over its 2x2 cells and adds it to the finer map, preserving all mass.
    When ``size`` differs from the model's own grid, resamples with area pooling so teacher and student
    maps at different input resolutions compare on the same 2D grid."""
    b, q, n = weights.shape
    w = weights.float()
    if getattr(model, "is_vit", False):
        prefix = getattr(getattr(model, "encoder", None), "num_prefix_tokens", 0)
        w = w[:, :, prefix:]
        g = round(w.shape[-1] ** 0.5)
        spatial = w.reshape(b, q, g, g)
    elif getattr(model, "fpn_fuse", False):
        g = round(n**0.5)
        spatial = w.reshape(b, q, g, g)
    else:
        g2 = round((n / 5) ** 0.5)
        g1 = 2 * g2
        w1 = w[:, :, : g1 * g1].reshape(b, q, g1, g1)
        w2 = w[:, :, g1 * g1 :].reshape(b, q, g2, g2)
        w2_up = w2.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1) * 0.25
        spatial = w1 + w2_up
    if size is not None and spatial.shape[-1] != size:
        spatial = nn.functional.interpolate(spatial, size=(size, size), mode="area")
    spatial = spatial.clamp_min(1e-7)
    return spatial / spatial.sum(dim=(-2, -1), keepdim=True)


def _warmup_cosine_factor(step: int, *, start_step: int, warmup_steps: int, total_steps: int, floor: float) -> float:
    """Per-step LR multiplier in ``[floor, 1]`` for one param group.

    Zero until ``start_step`` (the group is frozen until then), then a linear
    warmup over ``warmup_steps``, then a cosine anneal to ``floor`` — a fraction
    of the peak LR — by ``total_steps``. ``start_step=0, warmup_steps=0,
    floor=0`` reproduces a plain cosine-to-zero schedule."""
    if step < start_step:
        return 0.0
    local = step - start_step
    if warmup_steps > 0 and local < warmup_steps:
        return (local + 1) / warmup_steps
    denom = max(1, total_steps - start_step - warmup_steps)
    progress = min(1.0, (local - warmup_steps) / denom)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


class _ValMetricsMixin(pl.LightningModule):
    """Shared validation loop for our LightningModules: accumulate per-square
    predictions/ground-truth, then report board/per-square accuracy via the
    project metrics. Subclasses provide ``_loss`` and a ``forward`` returning
    ``(B, 64, NUM_CLASSES)`` logits."""

    def _loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _reset_val_buffers(self) -> None:
        self._val_preds: list[torch.Tensor] = []
        self._val_gts: list[torch.Tensor] = []

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        self.log("val_loss", self._loss(logits, y), prog_bar=True, sync_dist=True)
        self._val_preds.append(logits.argmax(-1).detach())
        self._val_gts.append(y.detach())

    def on_validation_epoch_end(self):
        if not self._val_preds:
            return
        preds = torch.cat(self._val_preds).cpu().tolist()
        gts = torch.cat(self._val_gts).cpu().tolist()
        agg = aggregate(preds, gts)
        self.log("val_board_acc", agg["board_accuracy"], prog_bar=True)
        self.log("val_per_square_acc", agg["per_square_accuracy"], prog_bar=True)
        self.log("val_wrong_squares", agg["mean_wrong_squares"])
        self._val_preds.clear()
        self._val_gts.clear()


class JointDataModule(pl.LightningDataModule):
    """Train on the concatenation of several datasets' train splits; validate on
    the concatenation of their val splits (one combined `val_board_acc` drives
    checkpointing). Per-domain test numbers come from `eval_cross_dataset.py`.

    Sources must have an official TRAIN split; a VAL split is used when they have
    one (Yunker has none: its test is CameraChessWeb's tracker replay). Held-out
    distributions (e.g. CVChess) are deliberately excluded so they stay a clean
    zero-shot generalization target.

    With ``gpu_augment``, loader workers only decode and resize, and augmentation
    plus normalization run on the GPU per batch (`camera_chess.chessqueries.data.gpu_augment`)."""

    def __init__(
        self,
        sources: tuple[DatasetName, ...],
        resolution: int,
        batch_size: int,
        workers: int,
        augment: Augment | str = Augment.PHOTOMETRIC,
        normalization: Normalization = Normalization.IMAGENET,
        gpu_augment: bool = False,
        image_cache: Path | None = None,
        teacher_cache: Path | None = None,
        cache_attn: bool = False,
        expected_attn_size: int | None = None,
        dataset_balance_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.sources = tuple(sources)
        self.resolution = resolution
        self.batch_size = batch_size
        self.workers = workers
        self.augment = Augment(augment)  # unknown presets fail here, not mid-setup
        self.normalization = normalization
        if gpu_augment and normalization is not Normalization.IMAGENET:
            raise ValueError("GPU augmentation only implements ImageNet normalization")
        self.gpu_augment = GpuAugment(self.augment) if gpu_augment else None
        self.image_cache = Path(image_cache) if image_cache is not None else None
        self.teacher_cache = Path(teacher_cache) if teacher_cache is not None else None
        self.cache_attn = cache_attn
        self.expected_attn_size = expected_attn_size
        self.dataset_balance_alpha = dataset_balance_alpha
        self._train_part_lengths: list[int] = []

    def _apply_image_cache(self, parts: list[BoardImageDataset]) -> None:
        if self.image_cache is None:
            return
        data_root = get_config().DATA_ROOT.resolve()
        hits = 0
        total = 0
        for part in parts:
            for sample in part.samples:
                total += 1
                try:
                    rel = sample.image_path.resolve().relative_to(data_root)
                except ValueError:
                    continue
                cached = self.image_cache / rel.with_suffix(".jpg")
                if cached.is_file():
                    sample.image_path = cached
                    hits += 1
        logger.info(f"Pre-resized image cache {self.image_cache}: {hits}/{total} images matched")

    def setup(self, stage: str | None = None) -> None:
        train_parts, val_parts = [], []
        for name in self.sources:
            ds = get_dataset(name)
            if Split.TRAIN not in ds.splits:
                raise ValueError(f"{name.value} lacks a TRAIN split; cannot join-train on it.")
            has_val = Split.VAL in ds.splits and getattr(ds, "expected_samples", {}).get(Split.VAL, 1) > 0
            # Test splits are strictly held out and never loaded during training.
            if self.gpu_augment is not None:
                tf = square_uint8(self.resolution)
                train_parts.append(ds.torch_dataset(Split.TRAIN, transform=tf, uint8=True))
                if has_val:
                    val_parts.append(ds.torch_dataset(Split.VAL, transform=tf, uint8=True))
                continue
            train_tf = build_transform(
                self.resolution, train=True, augment=self.augment, normalization=self.normalization
            )
            val_tf = build_transform(self.resolution, train=False, normalization=self.normalization)
            train_parts.append(ds.torch_dataset(Split.TRAIN, transform=train_tf))
            if has_val:
                val_parts.append(ds.torch_dataset(Split.VAL, transform=val_tf))
        self._train_part_lengths = [len(p) for p in train_parts]
        if self.teacher_cache is not None:
            self.train_ds: ConcatDataset | CachedTeacherDataset = CachedTeacherDataset(
                train_parts,
                self.teacher_cache,
                require_attn=self.cache_attn,
                expected_attn_size=self.expected_attn_size,
            )
            self._apply_image_cache(train_parts + val_parts)
        else:
            self._apply_image_cache(train_parts + val_parts)
            self.train_ds = ConcatDataset(train_parts)
        if not val_parts:
            raise ValueError("No source has a VAL split, which checkpointing needs")
        self.val_ds = ConcatDataset(val_parts)

    def on_after_batch_transfer(self, batch, dataloader_idx: int):
        if self.gpu_augment is None:
            return batch
        assert self.trainer is not None
        if len(batch) == 2:
            x, y = batch
            return self.gpu_augment(x, train=self.trainer.training), y
        if len(batch) == 3:
            x, y, t_logits = batch
            return self.gpu_augment(x, train=self.trainer.training), y, t_logits
        x, y, t_logits, t_attn = batch
        x_aug, homographies = self.gpu_augment.forward_with_homography(x, train=self.trainer.training)
        if homographies is not None:
            t_attn = warp_attention(t_attn, homographies, (x.shape[-1], x.shape[-2]))
        return x_aug, y, t_logits, t_attn

    def train_dataloader(self) -> DataLoader:
        sampler = None
        if self.dataset_balance_alpha < 1.0 and len(self._train_part_lengths) > 1:
            weights = torch.cat(
                [
                    torch.full((n,), n ** (self.dataset_balance_alpha - 1.0), dtype=torch.double)
                    for n in self._train_part_lengths
                    if n > 0
                ]
            )
            sampler = WeightedRandomSampler(weights.tolist(), num_samples=len(weights), replacement=True)
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=self.workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=self.workers > 0,
            prefetch_factor=4 if self.workers > 0 else None,
        )

    def val_dataloader(self) -> DataLoader | list:
        if self.val_ds is None:
            return []
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size * 2,
            num_workers=self.workers,
            pin_memory=True,
            persistent_workers=self.workers > 0,
            prefetch_factor=4 if self.workers > 0 else None,
        )


class LitChessQueriesModel(_ValMetricsMixin, pl.LightningModule):
    """Per-square 13-class cross-entropy, with optional down-weighting of the
    dominant 'empty' class. Reports board/per-square accuracy on val/test using
    our shared metrics.

    Cold-start knobs mitigating the decoder's plateau/late-ignition failure mode:
    ``unfreeze_epoch`` keeps the encoder frozen for the first N epochs;
    ``warmup_epochs`` applies linear LR warmup at epoch 0 and again for the encoder
    group at the unfreeze boundary; ``lr_floor`` stops the cosine anneal at a
    fraction of the peak LR instead of 0."""

    class_weight: torch.Tensor

    def __init__(
        self,
        encoder_name: str = DEFAULT_ENCODER,
        freeze_encoder: bool = True,
        decoder_layers: int = 4,
        decoder_ff_mult: int = 4,
        fpn_fuse: bool = False,
        lr: float = 1e-4,
        encoder_lr: float = 1e-5,
        weight_decay: float = 0.05,
        empty_weight: float = 1.0,
        lr_schedule: str = Schedule.NONE,  # Schedule.NONE or Schedule.COSINE
        warmup_epochs: int = 0,  # linear LR warmup length (epochs)
        unfreeze_epoch: int = 0,  # staged unfreeze: encoder frozen until this epoch (0 = never freeze)
        lr_floor: float = 0.0,  # cosine floor as a fraction of peak LR
        aux_weight: float = 0.0,  # >0 enables piece-type + colour aux heads
        label_smoothing: float = 0.0,
        drop_path_rate: float = 0.0,  # encoder stochastic depth
        head_type: str = HeadType.QUERY,  # HeadType value; str accepted for ckpt hparams
        teacher: nn.Module | None = None,  # frozen model whose soft labels the student also learns
        distill_weight: float = 1.0,
        distill_temperature: float = 2.0,
        attn_distill_weight: float = 0.0,  # >0 matches student 2D cross-attention map to teacher's via KL
        # Batches come at the teacher's larger size when it takes one; the student sees them shrunk to this
        student_resolution: int | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["teacher"])
        # Kept in a list so it is not a submodule: it stays out of the state dict, checkpoints and
        # exports, and out of the optimizer
        self._teacher: list[nn.Module] = []
        if teacher is not None:
            for p in teacher.parameters():
                p.requires_grad = False
            self._teacher.append(teacher.eval())
        # The encoder starts frozen for a permanent probe (``freeze_encoder``) or
        # for the first phase of a staged unfreeze (``unfreeze_epoch > 0``).
        starts_frozen = freeze_encoder or unfreeze_epoch > 0
        self.model = ChessQueriesModel(
            encoder_name=encoder_name,
            freeze_encoder=starts_frozen,
            decoder_layers=decoder_layers,
            decoder_ff_mult=decoder_ff_mult,
            fpn_fuse=fpn_fuse,
            aux_heads=aux_weight > 0,
            drop_path_rate=drop_path_rate,
            head_type=head_type,
        )
        w = torch.ones(NUM_CLASSES)
        w[EMPTY_CLASS] = empty_weight
        self.register_buffer("class_weight", w)
        self._reset_val_buffers()

    @property
    def hparams(self) -> AttributeDict:
        # save_hyperparameters() stores an AttributeDict; narrow the base's MutableMapping for attribute access.
        return cast(AttributeDict, super().hparams)

    def _resize_for_student(self, x: torch.Tensor) -> torch.Tensor:
        size = self.hparams.get("student_resolution")
        if size is not None and x.shape[-1] != size:
            # Resizing commutes with the per-channel normalisation, so normalised batches resize as images would
            return nn.functional.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        return x

    def forward(self, x):
        return self.model(self._resize_for_student(x))

    def _loss(self, logits, labels):
        return nn.functional.cross_entropy(
            logits.reshape(-1, NUM_CLASSES),
            labels.reshape(-1),
            weight=self.class_weight,
            label_smoothing=self.hparams.label_smoothing,
        )

    def training_step(self, batch, batch_idx):
        if len(batch) > 2:
            x, y, teacher_logits = batch[0], batch[1], batch[2]
            attn_w = self.hparams.get("attn_distill_weight", 0.0)
            if attn_w > 0 and len(batch) == 4:
                teacher_attn = batch[3]
                logits, s_weights = self.model.forward_with_attention(self._resize_for_student(x))
                hard = self._loss(logits, y)
                distill = self._logit_kl(logits, teacher_logits)
                s_map = _spatial_attention_map(self.model, s_weights)
                t_map = teacher_attn.float().clamp_min(1e-7)
                t_map = t_map / t_map.sum(dim=(-2, -1), keepdim=True)
                cells = s_map.shape[-2] * s_map.shape[-1]
                attn_distill = nn.functional.kl_div(
                    s_map.log().reshape(-1, cells), t_map.reshape(-1, cells), reduction="batchmean"
                )
                loss = hard + self.hparams.distill_weight * distill + attn_w * attn_distill
                self.log("train_hard", hard)
                self.log("train_distill", distill)
                self.log("train_attn_distill", attn_distill)
            else:
                logits = self(x)
                hard = self._loss(logits, y)
                distill = self._logit_kl(logits, teacher_logits)
                loss = hard + self.hparams.distill_weight * distill
                self.log("train_hard", hard)
                self.log("train_distill", distill)
            self.log("train_loss", loss, prog_bar=True)
            return loss
        x, y = batch
        if self.hparams.aux_weight > 0:
            out = self.model.forward_aux(x)
            loss = self._loss(out["main"], y)
            type_t = self.model.label_to_type[y]
            color_t = self.model.label_to_color[y]
            aux = nn.functional.cross_entropy(
                out["type"].reshape(-1, out["type"].shape[-1]), type_t.reshape(-1)
            ) + nn.functional.cross_entropy(out["color"].reshape(-1, out["color"].shape[-1]), color_t.reshape(-1))
            loss = loss + self.hparams.aux_weight * aux
            self.log("train_aux", aux, prog_bar=False)
        elif self._teacher:
            attn_w = self.hparams.get("attn_distill_weight", 0.0)
            if attn_w > 0:
                logits, s_weights = self.model.forward_with_attention(self._resize_for_student(x))
                hard = self._loss(logits, y)
                distill, attn_distill = self._distill_with_attention(logits, s_weights, x)
                loss = hard + self.hparams.distill_weight * distill + attn_w * attn_distill
                self.log("train_hard", hard)
                self.log("train_distill", distill)
                self.log("train_attn_distill", attn_distill)
            else:
                logits = self(x)
                hard = self._loss(logits, y)
                distill = self._distill_loss(logits, x)
                loss = hard + self.hparams.distill_weight * distill
                self.log("train_hard", hard)
                self.log("train_distill", distill)
        else:
            loss = self._loss(self(x), y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def _logit_kl(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        t = self.hparams.distill_temperature
        target = nn.functional.log_softmax(teacher_logits.float() / t, dim=-1)
        student = nn.functional.log_softmax(student_logits.float() / t, dim=-1)
        kl = nn.functional.kl_div(
            student.reshape(-1, NUM_CLASSES), target.reshape(-1, NUM_CLASSES), log_target=True, reduction="batchmean"
        )
        return kl * t * t

    def _distill_loss(self, logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Per-square KL(teacher || student) at the distillation temperature, times its square
        (Hinton et al.) so its gradients keep the hard loss's scale"""
        teacher = self._teacher[0]
        teacher.eval()
        teacher_dtype = next(teacher.parameters()).dtype
        with torch.no_grad():
            teacher_logits = teacher(x.to(dtype=teacher_dtype))
        return self._logit_kl(logits, teacher_logits)

    def _distill_with_attention(
        self, logits: torch.Tensor, student_weights: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logit KL plus 2D spatial cross-attention KL(teacher || student) on the student's grid."""
        teacher = cast(ChessQueriesModel, self._teacher[0])
        teacher.eval()
        teacher_dtype = next(teacher.parameters()).dtype
        with torch.no_grad():
            teacher_logits, teacher_weights = teacher.forward_with_attention(x.to(dtype=teacher_dtype))
        logit_kl = self._logit_kl(logits, teacher_logits)
        s_map = _spatial_attention_map(self.model, student_weights)
        t_map = _spatial_attention_map(teacher, teacher_weights, size=s_map.shape[-1])
        cells = s_map.shape[-2] * s_map.shape[-1]
        attn_kl = nn.functional.kl_div(s_map.log().reshape(-1, cells), t_map.reshape(-1, cells), reduction="batchmean")
        return logit_kl, attn_kl

    def on_fit_start(self) -> None:
        if self._teacher:
            self._teacher[0].to(self.device)

    def _maybe_unfreeze(self, epoch: int) -> None:
        """Staged unfreeze: once ``epoch`` reaches ``unfreeze_epoch``, enable
        encoder grads so phase 2 fine-tunes the whole network. Idempotent, so it
        is safe to call every epoch and after a mid-run resume. Permanent
        ``freeze_encoder`` probes never unfreeze."""
        if self.hparams.freeze_encoder or self.hparams.unfreeze_epoch <= 0:
            return
        if epoch >= self.hparams.unfreeze_epoch and self.model.freeze_encoder:
            for p in self.model.encoder.parameters():
                p.requires_grad = True
            self.model.freeze_encoder = False
            self.model.encoder.train()
            logger.info(f"[staged-unfreeze] encoder unfrozen at epoch {epoch}")

    def on_train_epoch_start(self) -> None:
        self._maybe_unfreeze(self.current_epoch)

    def configure_optimizers(self):
        wd = self.hparams.weight_decay
        # Do not pass fused=True: PyTorch Lightning's AMP plugin rejects fused optimizers
        # whenever gradient_clip_val is set (even for bf16-mixed without a GradScaler).
        if self.hparams.freeze_encoder:
            params = [p for p in self.model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=self.hparams.lr, weight_decay=wd)
            group_starts = [0]
        else:
            # Differential LR: low for the pretrained encoder, higher for new
            # modules. Both groups are always present — even when the encoder
            # starts frozen for a staged unfreeze — so no param-group surgery is
            # needed later: the encoder group simply sits at LR 0 (multiplier 0)
            # until ``unfreeze_epoch``, then warms up and joins the cosine anneal.
            enc, new = [], []
            for n, p in self.model.named_parameters():
                (enc if n.startswith("encoder.") else new).append(p)
            opt = torch.optim.AdamW(
                [
                    {"params": enc, "lr": self.hparams.encoder_lr},
                    {"params": new, "lr": self.hparams.lr},
                ],
                weight_decay=wd,
            )
            group_starts = [self.hparams.unfreeze_epoch, 0]  # (encoder, new)
        schedule = Schedule(self.hparams.lr_schedule)
        if schedule is not Schedule.COSINE:
            return opt
        # Epoch settings become step counts, so warmups ramp per batch instead of jumping per epoch
        max_epochs = self.trainer.max_epochs
        assert max_epochs is not None
        steps_per_epoch = max(1, int(self.trainer.estimated_stepping_batches // max_epochs))
        total = max_epochs * steps_per_epoch
        warm, floor = self.hparams.warmup_epochs * steps_per_epoch, self.hparams.lr_floor
        lr_lambdas: list[Callable[[int], float]] = [
            functools.partial(
                _warmup_cosine_factor,
                start_step=e * steps_per_epoch,
                warmup_steps=warm,
                total_steps=total,
                floor=floor,
            )
            for e in group_starts
        ]
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambdas)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
