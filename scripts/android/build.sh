#!/usr/bin/env bash
# Builds litert_bench for Android arm64 against LiteRT's prebuilt Android libraries.
#
# Downloads LiteRT's C headers (litert_cc_sdk.zip from the GitHub release) and the litert and litert-gpu AARs from
# Google's Maven into outputs/android-bench, then compiles litert_bench.c with the NDK. Needs curl, unzip and an
# Android NDK (r28c used):
#     ANDROID_NDK=~/android/android-ndk-r28c scripts/android/build.sh
set -euo pipefail

LITERT_VERSION="${LITERT_VERSION:-2.5.0}"
API_LEVEL=29
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="$repo/outputs/android-bench"
ndk="${ANDROID_NDK:?Set ANDROID_NDK to the NDK root}"
cc="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android$API_LEVEL-clang"

mkdir -p "$out/lib"
cd "$out"

if [ ! -d "sdk-$LITERT_VERSION" ]; then
  curl -sSfL -o litert_cc_sdk.zip \
    "https://github.com/google-ai-edge/LiteRT/releases/download/v$LITERT_VERSION/litert_cc_sdk.zip"
  unzip -q -o litert_cc_sdk.zip -d "sdk-$LITERT_VERSION"
  rm litert_cc_sdk.zip
fi
sdk="$out/sdk-$LITERT_VERSION/litert_cc_sdk"

for aar in litert litert-gpu; do
  if [ ! -f "$aar-$LITERT_VERSION.aar" ]; then
    curl -sSfL -o "$aar-$LITERT_VERSION.aar" \
      "https://dl.google.com/android/maven2/com/google/ai/edge/litert/$aar/$LITERT_VERSION/$aar-$LITERT_VERSION.aar"
  fi
  unzip -q -o -j "$aar-$LITERT_VERSION.aar" 'jni/arm64-v8a/*.so' -d lib
done

# The SDK's CMake build generates this header; neither GPU nor NPU support is disabled
mkdir -p gen/litert/build_common
sed -e 's/#cmakedefine01 \([A-Z_]*\)/#define \1 0/' \
  "$sdk/litert/build_common/build_config.h.in" > gen/litert/build_common/build_config.h

"$cc" -O2 -std=c11 -Wall -I gen -I "$sdk" "$here/litert_bench.c" -L lib -lLiteRt -o litert_bench
echo "Built $out/litert_bench with LiteRT $LITERT_VERSION ($(ls lib | tr '\n' ' '))"
