"""Class-based orchestration for ChessQueries training on a Modal volume, with logging and export.

The datasets arrive as one tar (scripts/pack_datasets.py) on the volume. It is extracted to the
container's local disk, since shuffled reads from a network volume are slow, and DATA_ROOT is
pointed at it. Runs write to <volume>/runs/<run_name>/, committing the volume on every checkpoint
so a preempted run can be resumed from its last.ckpt.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Literal, get_args

import pytorch_lightning as pl
import torch
from loguru import logger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from camera_chess.chessqueries.core import Split
from camera_chess.chessqueries.data.base import DatasetName, get_dataset
from camera_chess.chessqueries.data.transforms import Augment, build_transform
from camera_chess.chessqueries.metrics import aggregate
from camera_chess.chessqueries.models.base import predict_all
from camera_chess.chessqueries.models.checkpoint import (
    export_lightning_safetensors,
    load_safetensors_model,
    read_safetensors_metadata,
)
from camera_chess.chessqueries.models.chessqueries_model import ChessQueriesModel, HeadType, encoder_stride
from camera_chess.chessqueries.train.lit import JointDataModule, LitChessQueriesModel, Schedule
from camera_chess.chessqueries.train.teacher_cache import (
    build_teacher_cache,
    cache_is_complete,
    student_attention_grid_size,
)
from camera_chess.chessqueries.train.training_logging import create_wandb_logger
from camera_chess.config import get_config
from camera_chess.videos.sources import VIDEO_SOURCES

ALL_TRAIN_DATASETS: tuple[DatasetName, ...] = (
    DatasetName.CHESSRED,
    DatasetName.CHESSCOG,
    DatasetName.CHESSCAM,
    DatasetName.SLCC,
    DatasetName.SYNTHETIC,
    DatasetName.CVCHESS,
    DatasetName.DIGITIZER,
    DatasetName.FENIT,
    DatasetName.SAMRYAN,
    *(DatasetName(s.name) for s in VIDEO_SOURCES.values()),
)
DEFAULT_DATASETS = ",".join(d.value for d in ALL_TRAIN_DATASETS)

Precision = Literal["32-true", "16-mixed", "bf16-mixed"]
PRECISIONS = set(get_args(Precision))
TEACHER_DTYPE: dict[Precision, torch.dtype] = {
    "32-true": torch.float32,
    "16-mixed": torch.float16,
    "bf16-mixed": torch.bfloat16,
}
PAPER_BATCH_SIZE = 6


class LrScaling(str, Enum):
    """How the learning rates grow with the batch size, relative to the paper's batch of 6"""

    NONE = "none"
    SQRT = "sqrt"
    LINEAR = "linear"


# Settings that must not change when resuming: the checkpoint can't record them all, and a new
# batch size would rescale the learning rates mid-schedule
RESUME_FIXED = (
    "encoder",
    "resolution",
    "datasets",
    "head_type",
    "decoder_layers",
    "decoder_ff_mult",
    "fpn_fuse",
    "batch_size",
    "lr_scaling",
)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Defaults train the v4 Stage 1 recipe: MobileNetV4-Conv-M at 320px with FPN fusion and
    half-FFN decoder (ab2) + differential LR (3e-4 encoder / 1e-3 decoder, unfreeze at epoch 2,
    ab4) on all 12 datasets, with logit + spatial attention distillation."""

    dataset: str
    run_name: str
    epochs: int = 30
    batch_size: int = 64
    lr_scaling: LrScaling = LrScaling.NONE
    resume_checkpoint: str = ""
    precision: Precision = "bf16-mixed"
    resolution: int = 320
    encoder: str = "mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k"
    datasets: str = DEFAULT_DATASETS
    learning_rate: float = 1e-3
    encoder_learning_rate: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 3
    unfreeze_epoch: int = 2
    lr_floor: float = 0.001
    augment: Augment = Augment.GEOMETRIC_MILD
    # Augment on the GPU per batch; loader workers on CPU then only decode and resize
    gpu_augment: bool = True
    head_type: HeadType = HeadType.QUERY
    decoder_layers: int = 4
    decoder_ff_mult: int = 2
    fpn_fuse: bool = True
    seed: int = 1
    workers: int = 8
    # Start from released weights (a .safetensors on the volume) instead of DINOv2 alone
    init_weights: str = ""
    # Distil from released weights (a .safetensors on the volume, at the run's resolution or larger): the student
    # also learns the teacher's per-square probabilities on every training image, as it is augmented
    distill_from: str = ""
    # Pre-computed teacher cache directory on the volume (auto-built once from distill_from if missing)
    teacher_cache: str = ""
    distill_weight: float = 1.0
    distill_temperature: float = 2.0
    attn_distill_weight: float = 1.0
    # Temperature-balanced dataset sampling: 1.0 = uniform per image, 0.5 = sqrt-balanced, 0.0 = equal per dataset
    dataset_balance_alpha: float = 1.0
    # Test splits the last weights are scored on after training
    eval_datasets: str = "chesscam,chessred,chesscog,slcc"
    wandb_project: str = "chessqueries"
    wandb_entity: str = ""

    def __post_init__(self) -> None:
        # Settings arrive as plain strings from Modal and the CLI; each is checked and converted here, once. The enums
        # are strs, so config.json and the resume and weights checks still see the plain values
        for name, kind in (("lr_scaling", LrScaling), ("augment", Augment), ("head_type", HeadType)):
            try:
                object.__setattr__(self, name, kind(getattr(self, name)))
            except ValueError:
                raise ValueError(f"{name} must be one of {[k.value for k in kind]}") from None
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("Use positive epochs and batch size")
        if not self.run_name or Path(self.run_name).name != self.run_name:
            raise ValueError("Use a simple run name")
        if self.precision not in PRECISIONS:
            raise ValueError(f"Precision must be one of {sorted(PRECISIONS)}")
        if self.resolution % encoder_stride(self.encoder):
            raise ValueError(f"Resolution must be a multiple of the encoder's {encoder_stride(self.encoder)}px stride")
        if not 0 < self.learning_rate < float("inf") or not 0 < self.encoder_learning_rate < float("inf"):
            raise ValueError("Learning rates must be positive and finite")
        if not 0 <= self.unfreeze_epoch < self.epochs:
            raise ValueError("The encoder must unfreeze before the last epoch")
        if set(self.sources()) != set(ALL_TRAIN_DATASETS):
            missing = [d.value for d in ALL_TRAIN_DATASETS if d not in set(self.sources())]
            raise ValueError(f"Stage 1 must train on all datasets (missing: {missing})")
        self.eval_sources()
        if self.distill_weight < 0 or self.distill_temperature <= 0 or self.attn_distill_weight < 0:
            raise ValueError("Use non-negative distillation weights and a positive temperature")
        if not 0.0 <= self.dataset_balance_alpha <= 1.0:
            raise ValueError("dataset_balance_alpha must be in [0, 1]")
        if self.teacher_cache and self.attn_distill_weight > 0 and not self.gpu_augment:
            raise ValueError("teacher_cache with attention distillation requires gpu_augment=True")

    def sources(self) -> tuple[DatasetName, ...]:
        return tuple(DatasetName(name.strip()) for name in self.datasets.split(",") if name.strip())

    def eval_sources(self) -> tuple[DatasetName, ...]:
        return tuple(DatasetName(name.strip()) for name in self.eval_datasets.split(",") if name.strip())

    def lr_factor(self) -> float:
        """Multiplier on the learning rates, which are given for the paper's batch of 6"""
        ratio = self.batch_size / PAPER_BATCH_SIZE
        return {LrScaling.NONE: 1.0, LrScaling.SQRT: ratio**0.5, LrScaling.LINEAR: ratio}[self.lr_scaling]


def check_weights_match(path: Path, config: TrainingConfig) -> None:
    """Released weights only load into a model built the same way. Resolution may differ: the
    encoder interpolates its position embeddings to any input size (dynamic_img_size)"""
    metadata = read_safetensors_metadata(path)
    expected = {
        "encoder_name": config.encoder,
        "head_type": config.head_type.value,
        "decoder_layers": str(config.decoder_layers),
        "decoder_ff_mult": str(config.decoder_ff_mult),
        "fpn_fuse": str(config.fpn_fuse).lower(),
    }
    defaults = {"decoder_ff_mult": "4", "fpn_fuse": "false"}
    mismatched = {
        key: (metadata.get(key, defaults.get(key)), value)
        for key, value in expected.items()
        if metadata.get(key, defaults.get(key)) != value
    }
    if mismatched:
        raise ValueError(f"{path} doesn't match the run's settings (weights, run): {mismatched}")


@torch.no_grad()
def evaluate_on_test(model: ChessQueriesModel, config: TrainingConfig) -> dict[str, dict[str, float]]:
    """Exact-board and per-square accuracy of `model` on each eval dataset's test split"""
    model = model.to("cuda").eval()
    transform = build_transform(config.resolution, train=False)
    results = {}
    for name in config.eval_sources():
        dataset = get_dataset(name).torch_dataset(Split.TEST, transform=transform)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictions = predict_all(
                model,
                dataset,
                device="cuda",
                batch_size=32,
                workers=config.workers,
                desc=f"test {name.value}",
            )
        metrics = aggregate(predictions.preds, predictions.gts)
        results[name.value] = {key: metrics[key] for key in ("n_boards", "board_accuracy", "per_square_accuracy")}
        logger.info(f"{name.value} {results[name.value]}")
    return results


class VolumeCheckpoint(ModelCheckpoint):
    """Keeps the best (by validation board accuracy) and last checkpoints, batching volume commits.

    Saving `best` and `last` in the same epoch only commits once, and `last`-only saves wait until
    at least `min_commit_interval_s` has elapsed since the previous commit so fast epochs aren't
    stalled by back-to-back network-volume syncs.
    """

    def __init__(
        self,
        output: Path,
        commit: Callable[[], None],
        keep_best: bool = True,
        min_commit_interval_s: float = 300.0,
    ) -> None:
        super().__init__(
            dirpath=output / "checkpoints",
            filename="best",
            monitor="val_board_acc" if keep_best else None,
            mode="max",
            save_top_k=1 if keep_best else 0,
            save_last=True,
            enable_version_counter=False,
        )
        self.commit = commit
        self.min_commit_interval_s = min_commit_interval_s
        self._dirty = False
        self._best_dirty = False
        self._last_commit = time.monotonic()

    def _save_checkpoint(self, trainer: pl.Trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        self._dirty = True
        if Path(filepath).stem != "last":
            self._best_dirty = True

    def _flush_commit(self, *, force: bool = False) -> None:
        if not self._dirty:
            return
        now = time.monotonic()
        if not force and not self._best_dirty and (now - self._last_commit) < self.min_commit_interval_s:
            return
        self.commit()
        self._dirty = False
        self._best_dirty = False
        self._last_commit = now

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_validation_epoch_end(trainer, pl_module)
        self._flush_commit()

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_train_epoch_end(trainer, pl_module)
        self._flush_commit()

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_fit_end(trainer, pl_module)
        self._flush_commit(force=True)


@dataclass(slots=True)
class ChessQueriesTrainingJob:
    config: TrainingConfig
    root: Path
    commit: Callable[[], None]
    image_cache: Path | None = None

    def stage_datasets(self, directory: Path) -> Path:
        """Extract the dataset tar to local disk and point the dataset loaders at it"""
        tar_path = self.root / self.config.dataset.lstrip("/")
        if not tar_path.is_file():
            raise FileNotFoundError(tar_path)
        directory.mkdir(parents=True, exist_ok=True)
        if shutil.which("tar") is not None:
            # GNU tar is 2-3x faster than Python's tarfile.extractall on 100k+ small JPEGs
            subprocess.run(["tar", "-xf", str(tar_path), "-C", str(directory)], check=True)
        else:
            with tarfile.open(tar_path) as tar:
                tar.extractall(directory, filter="data")
        roots = [p for p in directory.iterdir() if p.is_dir()]
        if len(roots) != 1:
            raise ValueError(f"Expected one top-level directory in {tar_path}, found {roots}")
        os.environ["DATA_ROOT"] = str(roots[0])
        get_config.cache_clear()  # the loaders read DATA_ROOT through the cached settings
        return roots[0]

    def check_resume(self, checkpoint: Path, output: Path) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        saved_path = output / "config.json"
        if not saved_path.is_file():
            raise FileNotFoundError(f"{saved_path} is missing, so the run's settings can't be checked")
        saved = json.loads(saved_path.read_text())
        changed = [key for key in RESUME_FIXED if saved.get(key) != getattr(self.config, key)]
        if changed:
            raise ValueError(f"Resume must keep the original {', '.join(changed)}")
        # The LR schedule now steps per batch. A checkpoint from when it stepped per epoch counts
        # epochs, so resuming it would restart the warmup from near zero
        state = torch.load(checkpoint, map_location="cpu", mmap=True)
        schedulers = state.get("lr_schedulers") or []
        if schedulers and schedulers[0]["last_epoch"] != state["global_step"]:
            raise ValueError(f"{checkpoint} has a per-epoch LR schedule, so it can't be resumed per batch")

    def teacher(self) -> tuple[ChessQueriesModel, int] | None:
        """The frozen teacher and the input size it takes, which may be larger than the run's: the batches are then
        loaded and augmented at the teacher's size, and the student sees them shrunk to its own"""
        if not self.config.distill_from:
            return None
        path = self.root / self.config.distill_from.lstrip("/")
        if not path.is_file():
            raise FileNotFoundError(path)
        resolution = int(read_safetensors_metadata(path)["resolution"])
        if resolution < self.config.resolution:
            raise ValueError(
                f"The teacher takes {resolution}px images, smaller than the run's {self.config.resolution}px"
            )
        return load_safetensors_model(path).to(dtype=TEACHER_DTYPE[self.config.precision]), resolution

    def init_weights_path(self) -> Path | None:
        if not self.config.init_weights:
            return None
        path = self.root / self.config.init_weights.lstrip("/")
        if not path.is_file():
            raise FileNotFoundError(path)
        check_weights_match(path, self.config)
        return path

    def evaluate_only(self) -> dict[str, dict[str, float]]:
        """Score `init_weights` as they are, with the same test code as a trained run (a baseline)"""
        weights = self.init_weights_path()
        if weights is None:
            raise ValueError("Evaluation needs init_weights")
        output = self.root / "evals" / self.config.run_name
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as temporary:
            self.stage_datasets(Path(temporary))
            results = evaluate_on_test(load_safetensors_model(weights).float(), self.config)
        (output / "test_metrics.json").write_text(
            json.dumps({"weights": self.config.init_weights, **results}, indent=2) + "\n"
        )
        self.commit()
        return results

    def run(self) -> None:
        config = self.config
        if not os.environ.get("WANDB_API_KEY"):
            raise RuntimeError("wandb-secret must contain WANDB_API_KEY")
        output = self.root / "runs" / config.run_name
        checkpoint = self.root / config.resume_checkpoint.lstrip("/") if config.resume_checkpoint else None
        if checkpoint is not None:
            self.check_resume(checkpoint, output)
        # A resumed run takes its weights from the checkpoint instead
        weights = self.init_weights_path() if checkpoint is None else None
        use_cache = bool(config.teacher_cache)
        teacher, load_resolution = (
            (None, config.resolution) if use_cache else (self.teacher() or (None, config.resolution))
        )
        output.mkdir(parents=True, exist_ok=checkpoint is not None)
        (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
        pl.seed_everything(config.seed, workers=True)
        torch.set_float32_matmul_precision("high")

        with tempfile.TemporaryDirectory() as temporary:
            temp_path = Path(temporary)
            data_root = self.stage_datasets(temp_path / "data")
            local_cache: Path | None = None
            want_attn = config.attn_distill_weight > 0
            attn_grid = student_attention_grid_size(config.encoder, config.resolution) if want_attn else None
            if use_cache:
                vol_cache = self.root / config.teacher_cache.lstrip("/")
                local_cache = temp_path / "teacher_cache"
                if cache_is_complete(vol_cache, require_attn=want_attn):
                    logger.info(f"Staging teacher cache from {vol_cache} to {local_cache}")
                    shutil.copytree(vol_cache, local_cache)
                else:
                    live_teacher = self.teacher()
                    if live_teacher is None:
                        raise ValueError(f"Teacher cache {vol_cache} not found; pass distill_from so it can be built")
                    t_model, t_res = live_teacher
                    t_model.compile()
                    build_teacher_cache(
                        t_model,
                        t_res,
                        config.sources(),
                        local_cache,
                        teacher_name=config.distill_from,
                        attn_grid_size=attn_grid,
                        batch_size=config.batch_size,
                        workers=config.workers,
                        dtype=TEACHER_DTYPE[config.precision],
                    )
                    del t_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if vol_cache.exists():
                        shutil.rmtree(vol_cache)
                    shutil.copytree(local_cache, vol_cache)
                    self.commit()
            datamodule = JointDataModule(
                config.sources(),
                load_resolution,
                config.batch_size,
                config.workers,
                augment=config.augment,
                gpu_augment=config.gpu_augment,
                image_cache=self.image_cache,
                teacher_cache=local_cache,
                cache_attn=want_attn,
                expected_attn_size=attn_grid,
                dataset_balance_alpha=config.dataset_balance_alpha,
            )
            model = LitChessQueriesModel(
                encoder_name=config.encoder,
                freeze_encoder=False,
                decoder_layers=config.decoder_layers,
                decoder_ff_mult=config.decoder_ff_mult,
                fpn_fuse=config.fpn_fuse,
                lr=config.learning_rate * config.lr_factor(),
                encoder_lr=config.encoder_learning_rate * config.lr_factor(),
                weight_decay=config.weight_decay,
                lr_schedule=Schedule.COSINE,
                warmup_epochs=config.warmup_epochs,
                unfreeze_epoch=config.unfreeze_epoch,
                lr_floor=config.lr_floor,
                head_type=config.head_type,
                teacher=teacher,
                distill_weight=config.distill_weight,
                distill_temperature=config.distill_temperature,
                attn_distill_weight=config.attn_distill_weight,
                student_resolution=config.resolution if load_resolution != config.resolution else None,
            )
            if weights is not None:
                model.model.load_state_dict(load_safetensors_model(weights).float().state_dict())
            # About 1.2x faster steps after a compile of under a minute. In place, so state dict keys
            # (and so checkpoints and exports) stay unchanged
            model.model.compile()
            if teacher is not None:
                teacher.compile()
            callback = VolumeCheckpoint(output, self.commit, keep_best=True)
            wandb_logger = create_wandb_logger(
                output,
                run_name=config.run_name,
                project=config.wandb_project,
                entity=config.wandb_entity or None,
            )
            self.commit()
            trainer = pl.Trainer(
                accelerator="gpu",
                devices=1,
                max_epochs=config.epochs,
                precision=config.precision,
                gradient_clip_val=1.0,
                log_every_n_steps=20,
                callbacks=[callback, LearningRateMonitor(logging_interval="step")],
                logger=[CSVLogger(str(output), name="logs"), wandb_logger],
                default_root_dir=output,
            )
            with wandb_logger.experiment:
                wandb_logger.log_hyperparams(
                    {
                        **asdict(config),
                        "data_root": str(data_root),
                        "lr_factor": config.lr_factor(),
                        "effective_learning_rate": config.learning_rate * config.lr_factor(),
                        "effective_encoder_learning_rate": config.encoder_learning_rate * config.lr_factor(),
                    }
                )
                trainer.fit(model, datamodule, ckpt_path=str(checkpoint) if checkpoint is not None else None)
                # Tensor-only copies of the best and last weights, for scripts/eval_cross_dataset.py and the exporters
                for kind, path in (
                    ("best", callback.best_model_path),
                    ("last", callback.last_model_path),
                ):
                    if not path:  # no best without validation
                        continue
                    export_lightning_safetensors(
                        Path(path), output / f"{kind}.safetensors", resolution=config.resolution
                    )
                self.commit()
                # The last weights, not the best: best is picked on a validation set ChessReD dominates
                results = evaluate_on_test(model.model, config)
                (output / "test_metrics.json").write_text(json.dumps({"weights": "last", **results}, indent=2) + "\n")
                wandb_logger.experiment.summary.update(
                    {
                        f"test/{name}/{metric}": value
                        for name, metrics in results.items()
                        for metric, value in metrics.items()
                    }
                )
                self.commit()
