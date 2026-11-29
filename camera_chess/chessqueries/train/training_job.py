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
from camera_chess.chessqueries.train.training_logging import create_wandb_logger
from camera_chess.config import get_config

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
    "batch_size",
    "lr_scaling",
)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Defaults train DINOv3 ViT-S/16 at 448px, the browser model's size, on ChessReD, ChessCog,
    ChessCam, SLCC, our synthetic renders and the Yunker crops. The rest is the paper recipe (tuned for DINOv2 ViT-L/14 at 644px), except the batch:
    the paper's 6 leaves an A100-80GB mostly idle, so it is 16 here, with the paper's learning
    rates (given for batch 6) scaled by the square root of the batch ratio."""

    dataset: str
    run_name: str
    epochs: int = 45
    batch_size: int = 16
    lr_scaling: LrScaling = LrScaling.SQRT
    resume_checkpoint: str = ""
    precision: Precision = "bf16-mixed"
    resolution: int = 448
    encoder: str = "vit_small_patch16_dinov3.lvd1689m"
    datasets: str = "chessred,chesscog,chesscam,slcc,synthetic,yunker"
    learning_rate: float = 1.4e-4
    encoder_learning_rate: float = 1.4e-5
    weight_decay: float = 0.05
    warmup_epochs: int = 3
    unfreeze_epoch: int = 5
    lr_floor: float = 0.001
    augment: Augment = Augment.GEOMETRIC_MILD
    # Augment on the GPU per batch; loader workers on CPU then only decode and resize
    gpu_augment: bool = True
    # Train on every split (train, val and test) of `datasets`, with no validation; only the last
    # weights are kept, and the test scores only cover eval datasets that weren't trained on
    all_splits: bool = False
    head_type: HeadType = HeadType.QUERY
    decoder_layers: int = 4
    seed: int = 1
    workers: int = 8
    # Start from released weights (a .safetensors on the volume) instead of DINOv2 alone
    init_weights: str = ""
    # Distil from released weights (a .safetensors on the volume, at the run's resolution or larger): the student
    # also learns the teacher's per-square probabilities on every training image, as it is augmented
    distill_from: str = ""
    distill_weight: float = 1.0
    distill_temperature: float = 2.0
    attn_distill_weight: float = 0.0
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
        self.sources()
        self.eval_sources()
        if self.distill_weight < 0 or self.distill_temperature <= 0 or self.attn_distill_weight < 0:
            raise ValueError("Use non-negative distillation weights and a positive temperature")
        if self.all_splits and set(self.sources()) & set(self.eval_sources()):
            raise ValueError("With all_splits the test splits are trained on, so evaluate only on other datasets")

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
    }
    mismatched = {key: (metadata.get(key), value) for key, value in expected.items() if metadata.get(key) != value}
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
        teacher, load_resolution = self.teacher() or (None, config.resolution)
        output.mkdir(parents=True, exist_ok=checkpoint is not None)
        (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
        pl.seed_everything(config.seed, workers=True)
        torch.set_float32_matmul_precision("high")

        with tempfile.TemporaryDirectory() as temporary:
            data_root = self.stage_datasets(Path(temporary))
            datamodule = JointDataModule(
                config.sources(),
                load_resolution,
                config.batch_size,
                config.workers,
                augment=config.augment,
                gpu_augment=config.gpu_augment,
                all_splits=config.all_splits,
                image_cache=self.image_cache,
            )
            model = LitChessQueriesModel(
                encoder_name=config.encoder,
                freeze_encoder=False,
                decoder_layers=config.decoder_layers,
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
            callback = VolumeCheckpoint(output, self.commit, keep_best=not config.all_splits)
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
                limit_val_batches=0 if config.all_splits else None,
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
