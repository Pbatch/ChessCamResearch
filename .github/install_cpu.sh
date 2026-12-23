#!/usr/bin/env bash
# Install a uv project's locked packages into its .venv with CPU-only torch, for CI, where no test needs a GPU.
# Leaves out about 3 GB of CUDA packages. Fails if uv.lock is out of date with pyproject.toml.
# Run Python with `uv run --no-sync` (or UV_NO_SYNC=1) afterwards, as a sync would install the CUDA packages again.
# Usage: .github/install_cpu.sh <project directory> [uv export options]
set -euo pipefail
cd "$1"
shift
requirements=$(mktemp)
uv export --quiet --locked --no-hashes --no-annotate --no-header "$@" |
    grep -vE '^(nvidia-|cuda-|triton=)' > "$requirements"
uv venv
# --no-deps: the list is complete but for the CUDA packages, which must not come back as dependencies
uv pip install --no-deps --torch-backend cpu -r "$requirements"
