# build_android.ps1 - builds pieasr_vulkan for an Android phone (arm64) with the NDK.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
# Output (nothing is written next to the sources):
#   <repo>/build/pieasr_vulkan/obj/   object files
#   <repo>/build/pieasr_vulkan/bin/   transcribe, test_golden, cq_tiles.spv, dense_tiles.spv
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\..\..\scripts\android_env.ps1"          # $NDK $CC $GLSLC $ADB

$proj = Split-Path $PSScriptRoot -Parent            # pieasr_vulkan/
$repo = Split-Path $proj -Parent                    # vulkan-edge-ai/
$obj  = "$repo\build\pieasr_vulkan\obj"
$bin  = "$repo\build\pieasr_vulkan\bin"
New-Item -ItemType Directory -Force $obj, $bin | Out-Null

# -ffp-contract=off: no fused multiply-add, so the float parts round exactly like the reference
$flags = @("-O2", "-Wall", "-Wno-unused-function", "-ffp-contract=off", "-std=gnu11",
           "-I$proj\engine\include", "-I$proj\engine\src", "-I$repo\vkcore\include")

# 1) shader -> SPIR-V
& $GLSLC --target-env=vulkan1.1 -O "$proj\gpu\shaders\cq_tiles.comp" -o "$bin\cq_tiles.spv"
if ($LASTEXITCODE) { throw "glslc failed" }
# the same shader as the plain int8 product (dense_int8.c on the GPU)
& $GLSLC --target-env=vulkan1.1 -O -DDENSE "$proj\gpu\shaders\cq_tiles.comp" -o "$bin\dense_tiles.spv"
if ($LASTEXITCODE) { throw "glslc failed (dense)" }

# 2) C sources -> objects (engine + vkcore + gpu hook)
$srcs  = Get-ChildItem -Recurse "$proj\engine\src" -Filter *.c
$srcs += Get-Item "$repo\vkcore\src\vkcore.c", "$proj\gpu\gpu_tiles.c"
$objs = @()
foreach ($s in $srcs) {
    $o = "$obj\" + ($s.FullName.Substring($repo.Length + 1) -replace '[\\/]', '_') + ".o"
    if (-not (Test-Path $o) -or (Get-Item $o).LastWriteTime -lt $s.LastWriteTime) {
        & $CC @flags -c $s.FullName -o $o
        if ($LASTEXITCODE) { throw "compile failed: $($s.Name)" }
    }
    $objs += $o
}

# 3) the two programs
foreach ($app in "transcribe", "test_golden") {
    & $CC @flags "$proj\apps\$app.c" @objs -o "$bin\$app" -lvulkan -lm
    if ($LASTEXITCODE) { throw "link failed: $app" }
}
Write-Host "built -> $bin"
