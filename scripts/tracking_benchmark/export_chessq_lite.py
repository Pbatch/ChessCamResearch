"""Makes ChessQ Lite weights (v5, v6, or nano-v6 via --version) runnable by camera_chess.videos.chesscam_model for the
tracking benchmark: upcasts the released FP16 weights (joelseytre/chessq-lite) to FP32 without the auxiliary
orientation head, then exports to ONNX via scripts/export_tensorrt.py under models/.

The orientation head only predicts the viewing direction, from the encoder's output, in a method of its own;
ChessQueriesModel.forward, which gives the square probabilities, never uses it, so leaving it out changes no square
probability. The FP32 copy scores ChessQ Test as its card reports V5: 18/50 exact boards, 96.72% of squares.

Usage: uv run --group onnx python -m scripts.tracking_benchmark.export_chessq_lite [--version v6]
"""

import argparse
import subprocess
import sys

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from camera_chess.chessqueries.models.checkpoint import load_safetensors_model
from camera_chess.config import get_config

REPO = "joelseytre/chessq-lite"
# The commit that released each version's FP16 weights
REVISIONS = {
    "v5": (
        "fa83b74862c96c137f59ab4d11ed9431a8efbad5",
        "cq-vit-s-644-v5-seed1-safetensors-fp16-r1.safetensors",
        "chessq-lite-v5-644",
    ),
    "v6": (
        "a0393fdd5a7dfafd1a6d91e0d9b7c50aeacff025",
        "cq-vit-s-644-v6-seed1-safetensors-fp16-r1.safetensors",
        "chessq-lite-v6-644",
    ),
    "nano-v6": (
        "253a517920a3601a06f93b0bfb02b3fee96fc35f",
        "cq-nano-384-v6-safetensors-fp16-r1.safetensors",
        "chessq-nano-v6-384",
    ),
}


def main(version: str) -> None:
    revision, filename, name = REVISIONS[version]
    source = hf_hub_download(REPO, filename, revision=revision)
    models = get_config().MODELS_ROOT
    fp32 = models / f"{name}-fp32.safetensors"
    with safe_open(source, "pt") as handle:
        metadata = dict(handle.metadata())
    state = {k: v.float() for k, v in load_file(source).items() if not k.startswith("orientation_predictor.")}
    metadata.pop("orientation_mode", None)
    metadata["precision"] = "fp32"
    save_file(state, str(fp32), metadata=metadata)
    load_safetensors_model(fp32)  # loads strictly, so every other weight is used
    cmd = [sys.executable, "-m", "scripts.export_tensorrt", str(fp32), str(models / f"{name}.onnx")]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", choices=sorted(REVISIONS), default="v5")
    main(parser.parse_args().version)
