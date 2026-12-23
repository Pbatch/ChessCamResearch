"""Modal launcher for scripts/pruning/distill.py: the packages, volume and W&B secret of
scripts/train_chessqueries_modal.py. Paths are on the volume. The second v6 run, from the repo root:

    .venv/bin/modal run --detach -m scripts.pruning.distill_modal --run-name slim-drop10-s2w25-distill-dinov3b \
        --piece-teacher /runs/dinov3-b16-512-clean-15ep-v14/last.safetensors --teacher-res 512 \
        --student-init /runs/slim-drop7-distill-dinov3b/located_ep2.pt --extra-drop 3.1,3.2,3.7 --prune 2=0.25
"""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2]
RECORDS = REPO / "data/modal-runs"
# The container imports this module too, where .python-version isn't there and the image is already built
_python_version_file = REPO / ".python-version"
PYTHON_VERSION = _python_version_file.read_text().strip() if _python_version_file.is_file() else "3.13"

app = modal.App("chessqueries-slim-prune-distill")
volume = modal.Volume.from_name("chessqueries-training")
image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .apt_install("libgl1", "libglib2.0-0")
    # Every package at its uv.lock version, as in scripts/train_chessqueries_modal.py
    .uv_sync(str(REPO), groups=["modal"], extra_options="--no-default-groups")
    .add_local_python_source("camera_chess")
    .add_local_dir(
        str(REPO / "camera_chess/chessqueries/data/resources"), "/root/camera_chess/chessqueries/data/resources"
    )
    .add_local_dir(str(REPO / "scripts/position"), "/root/scripts/position", ignore=["__pycache__"])
    .add_local_dir(str(REPO / "scripts/pruning"), "/root/scripts/pruning", ignore=["__pycache__"])
)
ROOT = Path("/mnt/chessqueries")


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=32768,
    timeout=6 * 3600,
    volumes={str(ROOT): volume},
    secrets=[modal.Secret.from_name("wandb-secret")],
)
def distill(cfg: dict) -> list[dict]:
    import wandb

    from camera_chess.config import get_config

    data = Path("/tmp/data")
    data.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(ROOT / cfg["dataset"].lstrip("/")), "-C", str(data)], check=True)
    (root,) = [p for p in data.iterdir() if p.is_dir()]
    os.environ["DATA_ROOT"] = str(root)
    get_config.cache_clear()
    from scripts.pruning import distill as core

    out = ROOT / "runs" / cfg["run_name"]
    run = wandb.init(project="chessqueries", name=cfg["run_name"], config=cfg, dir="/tmp")
    try:
        log = core.train(
            str(ROOT / cfg["init"].lstrip("/")),
            str(ROOT / cfg["located"].lstrip("/")),
            out,
            drop=cfg["drop"],
            epochs=cfg["epochs"],
            bs=cfg["bs"],
            lr=cfg["lr"],
            piece_teacher=str(ROOT / cfg["piece_teacher"].lstrip("/")) if cfg["piece_teacher"] else None,
            teacher_res=cfg["teacher_res"],
            student_init=str(ROOT / cfg["student_init"].lstrip("/")) if cfg["student_init"] else None,
            extra_drop=cfg["extra_drop"],
            prune=cfg["prune"],
            max_steps=cfg["max_steps"],
            wandb_run=run,
            commit=volume.commit,
        )
        run.summary.update({f"final/{k}": v for k, v in log[-1].items()})
    finally:
        run.finish()
    volume.commit()
    return log


@app.local_entrypoint()
def main(
    run_name: str,
    drop: str = "3.3,3.4,3.5,3.6,3.8,3.9,3.10",
    epochs: int = 3,
    bs: int = 32,
    lr: float = 1e-4,
    dataset: str = "/datasets/chessqueries-data-v14.tar",
    init: str = "/weights/chessq-mnv4-conv-m-320-v5-fp32.safetensors",
    located: str = "/weights/pos-v4-kd-dinov3b-v14-all-located.pt",
    piece_teacher: str = "",
    teacher_res: int = 320,
    student_init: str = "",
    extra_drop: str = "",
    prune: str = "",
    max_steps: int = 0,
) -> None:
    cfg = {
        "run_name": run_name,
        "drop": drop,
        "epochs": epochs,
        "bs": bs,
        "lr": lr,
        "dataset": dataset,
        "init": init,
        "located": located,
        "piece_teacher": piece_teacher,
        "teacher_res": teacher_res,
        "student_init": student_init,
        "extra_drop": extra_drop,
        "prune": prune,
        "max_steps": max_steps,
        "recipe": (
            "distill pruned model: piece KD T=2 from "
            + (piece_teacher or "v5")
            + " + 0.5 CE + position L1 from the unpruned model, "
            "all datasets TRAIN split"
            + (f"; student from {student_init}" if student_init else "")
            + (f"; then dropped {extra_drop}" if extra_drop else "")
            + (f"; hidden channels pruned {prune} (activation x proj-norm score)" if prune else "")
        ),
    }
    call = distill.spawn(cfg)
    rec = {
        "submitted_at": datetime.now(UTC).isoformat(),
        "app_id": app.app_id,
        "call_id": call.object_id,
        "dashboard_url": app.get_dashboard_url(),
        "mode": "slim-prune-distill",
        **cfg,
    }
    RECORDS.mkdir(parents=True, exist_ok=True)
    (RECORDS / f"{call.object_id}.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))
