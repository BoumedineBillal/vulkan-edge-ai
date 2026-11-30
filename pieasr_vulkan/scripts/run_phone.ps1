# run_phone.ps1 - pushes pieasr_vulkan to the phone and runs the golden test (GPU, then CPU to compare).
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#   .\run_phone.ps1                  push everything, run GPU + CPU on the 15 s set (tests/data15)
#   .\run_phone.ps1 -Data data       the full set (tests/data, 55 s)
#   .\run_phone.ps1 -NoPush          run only (the files are already on the phone)
#   .\run_phone.ps1 -Frac 0.3        share of the rows on the GPU (the CPU does the rest at the same time)
#   .\run_phone.ps1 -NoCpu           skip the CPU-only run
param([switch]$NoPush, [string]$Data = "data15", [string]$Frac = "", [switch]$NoCpu)
$ErrorActionPreference = "Continue"   # adb prints progress on stderr: not an error
. "$PSScriptRoot\..\..\scripts\android_env.ps1"          # $NDK $CC $GLSLC $ADB
$proj  = Split-Path $PSScriptRoot -Parent
$bin   = "$(Split-Path $proj -Parent)\build\pieasr_vulkan\bin"
$onPhone = "/data/local/tmp/pieasr_vulkan"

if (-not $NoPush) {
    & $ADB shell "mkdir -p $onPhone/$Data"
    & $ADB push "$bin\transcribe" "$bin\test_golden" "$bin\cq_tiles.spv" "$bin\dense_tiles.spv" "$onPhone/" | Out-Null
    & $ADB push "$proj\models\kroko-en-q24-v1.bin" "$onPhone/" | Out-Null
    & $ADB push (Get-ChildItem "$proj\tests\$Data\*").FullName "$onPhone/$Data/" | Out-Null
    & $ADB shell "chmod +x $onPhone/transcribe $onPhone/test_golden"
}
$fracEnv = if ($Frac) { "PIEASR_GPU_FRAC=$Frac " } else { "" }
Write-Host "== GPU (Vulkan) + CPU, $Data =="
& $ADB shell "cd $onPhone && ${fracEnv}PIEASR_GPU_STATS=1 time ./test_golden kroko-en-q24-v1.bin $Data"
if (-not $NoCpu) {
    Write-Host "== CPU only, $Data =="
    & $ADB shell "cd $onPhone && PIEASR_GPU=0 time ./test_golden kroko-en-q24-v1.bin $Data"
}
