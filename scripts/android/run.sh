#!/usr/bin/env bash
# Runs litert_bench (built by build.sh) on an Android phone over adb.
#
# Pushes the benchmark, LiteRT's libraries and the model to /data/local/tmp/litert-bench, then runs it:
#     scripts/android/run.sh MODEL.tflite cpu|gpu [threads=4] [runs=50] [warmup=10] [fp16|fp32]
# With more than one device attached, pick one with ANDROID_SERIAL (see `adb devices`).
set -euo pipefail

[ $# -ge 2 ] || { sed -n '4,5p' "$0"; exit 2; }
model="$1"
shift
repo="$(cd "$(dirname "$0")/../.." && pwd)"
out="$repo/outputs/android-bench"
dir=/data/local/tmp/litert-bench

[ -x "$out/litert_bench" ] || { echo "Run scripts/android/build.sh first" >&2; exit 1; }
adb shell mkdir -p "$dir"
adb push "$out/litert_bench" "$out"/lib/*.so "$dir/" > /dev/null
adb push "$model" "$dir/" > /dev/null
adb shell "cd $dir && chmod +x litert_bench && LD_LIBRARY_PATH=. ./litert_bench $(basename "$model") $*"
