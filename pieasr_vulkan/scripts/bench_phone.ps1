# bench_phone.ps1 - build, push and time the GPU shader alone on the phone (PIEASR_GPU_BENCH=1).
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
# Prints: cost of an empty job (sleep vs spin wait) and GMAC/s of a 1024x1024 int8 product (shader v6) at T = 1, 16, 64.
# Usage:  .\scripts\bench_phone.ps1            (build + push + run)
#         .\scripts\bench_phone.ps1 -NoBuild   (push + run)
param([switch]$NoBuild)
$ErrorActionPreference = "Continue"   # adb prints progress on stderr: not an error
. "$PSScriptRoot\..\..\scripts\android_env.ps1"          # $NDK $CC $GLSLC $ADB
$dir = "/data/local/tmp/pieasr_vulkan"
$bin = "$PSScriptRoot\..\..\build\pieasr_vulkan\bin"
if (-not $NoBuild) { & "$PSScriptRoot\build_android.ps1" | Select-Object -Last 1 }
& $ADB push "$bin\test_golden" "$bin\cq_tiles.spv" "$bin\dense_tiles.spv" "$dir/" | Out-Null
& $ADB shell "cd $dir && chmod +x test_golden && PIEASR_GPU_BENCH=1 ./test_golden kroko-en-q24-v1.bin data15 2>&1 | grep bench"
