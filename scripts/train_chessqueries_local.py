"""Train ChessQueries on this machine's GPU, with the same job as scripts/train_chessqueries_modal.py.

The datasets are read where they are (DATA_ROOT, as for evaluation) instead of from a packed tar, and the run is
written to outputs/local-training/runs/<run name>. Weights to start from or distil from are given as local paths.
Logs to W&B like a Modal run, with the API key from the environment or ~/.netrc.

Fine-tune the app model with ChessQ Lite V6 (scripts/tracking_benchmark/export_chessq_lite.py --version v6) as its
teacher, which fits a 6 GB GPU at batch 32:

    uv run python -m scripts.train_chessqueries_local --run-name mnv4-conv-m-320-kd-v5-ft-litev6 \
        --init-weights models/chessq-mnv4-conv-m-320-kd-v5-fp32.safetensors \
        --distill-from models/chessq-lite-v6-644-fp32.safetensors \
        --epochs 5 --batch-size 32 --learning-rate 1e-4 --warmup-epochs 1
"""

import argparse
import netrc
import os
from pathlib import Path
from typing import Any

from camera_chess.chessqueries.train.training_job import ChessQueriesTrainingJob, TrainingConfig
from camera_chess.config import get_config

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "outputs" / "local-training"
DEFAULT_IMAGE_CACHE = REPO_ROOT / "dist" / ".pack-cache" / "644-q95"
# The app model's recipe (data/modal-runs, run mnv4-conv-m-320-kd-v5), less what a fine-tune changes
RECIPE: dict[str, Any] = {
    "resolution": 320,
    "encoder": "mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k",
    "datasets": "chessred,chesscog,chesscam,slcc,synthetic,yunker,cvchess,digitizer,fenit,samryan",
    "lr_scaling": "sqrt",
    "weight_decay": 0.05,
    "unfreeze_epoch": 0,
    "lr_floor": 0.001,
    "augment": "geometric_mild",
    "gpu_augment": True,
    "head_type": "query",
    "seed": 1,
    "eval_datasets": "",
}


class LocalTrainingJob(ChessQueriesTrainingJob):
    def stage_datasets(self, directory: Path) -> Path:
        """The datasets are already unpacked under DATA_ROOT"""
        return get_config().DATA_ROOT


def link(path: str) -> str:
    """The job reads weights relative to its root, so each is linked into it"""
    if not path:
        return ""
    source = (REPO_ROOT / path).resolve(strict=True)
    target = ROOT / "weights" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        if target.resolve() != source:
            raise FileExistsError(f"{target} already links to {target.resolve()}")
    else:
        target.symlink_to(source)
    return f"/weights/{source.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--init-weights", default="")
    parser.add_argument("--distill-from", default="")
    parser.add_argument("--distill-weight", type=float, default=1.0)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--attn-distill-weight", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--decoder-layers", type=int, default=3)
    parser.add_argument("--decoder-ff-mult", type=int, default=2)
    parser.add_argument("--fpn-fuse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--precision", default="bf16-mixed", choices=["32-true", "16-mixed", "bf16-mixed"])
    parser.add_argument(
        "--image-cache",
        default=str(DEFAULT_IMAGE_CACHE) if DEFAULT_IMAGE_CACHE.is_dir() else "",
        help="Pre-resized JPEG cache from scripts/pack_datasets.py (pass '' to read raw DATA_ROOT)",
    )
    args = parser.parse_args()
    if not os.environ.get("WANDB_API_KEY"):
        auth = netrc.netrc().authenticators("api.wandb.ai")
        if auth is None:
            raise SystemExit("No W&B key: set WANDB_API_KEY or run `wandb login`")
        os.environ["WANDB_API_KEY"] = auth[2]
    config = TrainingConfig(
        dataset="local",
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        precision=args.precision,
        learning_rate=args.learning_rate,
        encoder_learning_rate=args.learning_rate,
        warmup_epochs=args.warmup_epochs,
        workers=args.workers,
        decoder_layers=args.decoder_layers,
        decoder_ff_mult=args.decoder_ff_mult,
        fpn_fuse=args.fpn_fuse,
        init_weights=link(args.init_weights),
        distill_from=link(args.distill_from),
        distill_weight=args.distill_weight,
        distill_temperature=args.distill_temperature,
        attn_distill_weight=args.attn_distill_weight,
        **RECIPE,
    )
    image_cache = Path(args.image_cache) if args.image_cache else None
    LocalTrainingJob(config, ROOT, lambda: None, image_cache=image_cache).run()


if __name__ == "__main__":
    main()
