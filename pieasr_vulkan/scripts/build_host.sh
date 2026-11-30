#!/bin/sh
# build_host.sh - builds pieasr_vulkan on Linux/WSL (x86-64) to check the GPU path on a PC
# (e.g. lavapipe, the CPU Vulkan driver) before running on the phone.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#   NDK=<Android NDK folder seen from WSL>  (default: newest NDK in the Windows %LOCALAPPDATA%\Android\Sdk)
#   VK_INCLUDE=<dir with vulkan/vulkan.h>   (default: the NDK's copy)
#   GLSLC=<glslc>                           (default: the NDK's glslc.exe)
#   sh scripts/build_host.sh && sh scripts/build_host.sh test
set -e
PROJ=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(dirname "$PROJ")
OUT=$REPO/build/pieasr_vulkan_host
if [ -z "$NDK" ]; then
    # the Windows Android SDK, seen from WSL; take the newest NDK version
    LAD=$(wslpath "$(cmd.exe /c 'echo %LOCALAPPDATA%' 2>/dev/null | tr -d '\r')")
    NDK=$(ls -d "$LAD"/Android/Sdk/ndk/* | sort -V | tail -1)
fi
VK_INCLUDE=${VK_INCLUDE:-$NDK/toolchains/llvm/prebuilt/windows-x86_64/sysroot/usr/include}
GLSLC=${GLSLC:-$NDK/shader-tools/windows-x86_64/glslc.exe}

if [ "$1" = "test" ]; then
    echo "== GPU (lavapipe) =="; PIEASR_GPU_STATS=1 "$OUT/test_golden" "$PROJ/models/kroko-en-q24-v1.bin" "$PROJ/tests/data"
    exit $?
fi
mkdir -p "$OUT"
"$GLSLC" --target-env=vulkan1.1 -O "$(wslpath -w "$PROJ/gpu/shaders/cq_tiles.comp")" -o "$(wslpath -w "$OUT/cq_tiles.spv")"
# the same shader as the plain int8 product (dense_int8.c on the GPU)
"$GLSLC" --target-env=vulkan1.1 -O -DDENSE "$(wslpath -w "$PROJ/gpu/shaders/cq_tiles.comp")" -o "$(wslpath -w "$OUT/dense_tiles.spv")"
# the NDK header dir also has Android libc headers: copy only vulkan/ and vk_video/ next to the outputs
mkdir -p "$OUT/inc" && cp -r "$VK_INCLUDE/vulkan" "$VK_INCLUDE/vk_video" "$OUT/inc/" 2>/dev/null || true
SRCS=$(find "$PROJ/engine/src" -name '*.c')
for app in transcribe test_golden; do
    gcc -O2 -Wall -Wno-unused-function -ffp-contract=off -std=gnu11 -I"$PROJ/engine/include" -I"$PROJ/engine/src" \
        -I"$REPO/vkcore/include" -I"$OUT/inc" "$PROJ/apps/$app.c" $SRCS "$REPO/vkcore/src/vkcore.c" \
        "$PROJ/gpu/gpu_tiles.c" -o "$OUT/$app" -l:libvulkan.so.1 -lm -lpthread
done
echo "built -> $OUT"
