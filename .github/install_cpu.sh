#!/usr/bin/env bash
# Install a uv project's locked packages into a new .venv with CPU-only torch, for CI, where no test needs a GPU.
# Leaves out about 3 GB of CUDA packages. Fails if uv.lock is out of date with pyproject.toml.
# Run Python with `uv run --no-sync` (or UV_NO_SYNC=1) afterwards, as a sync would install the CUDA packages again.
# Usage: .github/install_cpu.sh <project directory> [uv export options]
set -euo pipefail
cd "$1"
shift
venv=${UV_PROJECT_ENVIRONMENT:-.venv}
if [ -e "$venv" ]; then
    echo "$venv already exists, and is left as it is" >&2
    exit 1
fi
requirements=$(mktemp)
uv export --quiet --locked --no-hashes --no-annotate --no-header "$@" |
    grep -vE '^(nvidia-|cuda-|triton=)' > "$requirements"
uv venv "$venv"
# --no-deps: the list is complete but for the CUDA packages, which must not come back as dependencies
# --python: or uv would install into any environment that is active or on PATH
uv pip install --python "$venv" --no-deps --torch-backend cpu -r "$requirements"
