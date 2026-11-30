# build_android.ps1 - builds Needle 3 (CPU + Vulkan) for an Android phone (arm64) with the NDK.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
# Output (nothing is written next to the sources):
#   <repo>/build/needle/obj/   object files
#   <repo>/build/needle/bin/   test_golden, needle_cli, *.spv
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\..\..\scripts\android_env.ps1"          # $NDK $CC $GLSLC $ADB

$proj = Split-Path $PSScriptRoot -Parent            # needle/
$repo = Split-Path $proj -Parent                    # vulkan-edge-ai/
$obj  = "$repo\build\needle\obj"
$bin  = "$repo\build\needle\bin"
New-Item -ItemType Directory -Force $obj, $bin | Out-Null

# -ffp-contract=off: no fused multiply-add, so the CPU rounds like the reference
$flags = @("-O2", "-Wall", "-Wno-unused-function", "-ffp-contract=off", "-std=gnu11", "-DND_GPU",
           "-I$proj\engine\include", "-I$proj\gpu", "-I$proj\agent", "-I$repo\vkcore\include")

# 1) shaders -> SPIR-V (they include common.glsl, reduce.glsl and needle_gpu_layout.h)
foreach ($s in Get-ChildItem "$proj\gpu\shaders" -Filter *.comp) {
    & $GLSLC --target-env=vulkan1.1 -O -I "$proj\gpu" -I "$proj\gpu\shaders" $s.FullName -o "$bin\$($s.BaseName).spv"
    if ($LASTEXITCODE) { throw "glslc failed: $($s.Name)" }
}

# 2) C sources -> objects (engine + vkcore + gpu host code + agent)
$srcs  = Get-ChildItem "$proj\engine\src" -Filter *.c
$srcs += Get-Item "$repo\vkcore\src\vkcore.c", "$proj\gpu\needle_gpu.c", "$proj\agent\needle_agent.c"
$objs = @()
foreach ($s in $srcs) {
    $o = "$obj\" + ($s.FullName.Substring($repo.Length + 1) -replace '[\\/]', '_') + ".o"
    & $CC @flags -c $s.FullName -o $o
    if ($LASTEXITCODE) { throw "compile failed: $($s.Name)" }
    $objs += $o
}

# 3) programs
foreach ($app in Get-ChildItem "$proj\apps" -Filter *.c) {
    & $CC @flags $app.FullName @objs -o "$bin\$($app.BaseName)" -lvulkan -lm
    if ($LASTEXITCODE) { throw "link failed: $($app.Name)" }
}
Write-Host "built -> $bin"
