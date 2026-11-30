# run_phone.ps1 - push needle_cli + shaders + model to the phone and run some queries on CPU and GPU.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
#   .\run_phone.ps1                       # default 5 queries, cpu then gpu
#   .\run_phone.ps1 gpu "open youtube"    # one backend, own queries
param([string]$backend = "both", [Parameter(ValueFromRemainingArguments)][string[]]$queries)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\..\..\scripts\android_env.ps1"          # $NDK $CC $GLSLC $ADB
$proj = Split-Path $PSScriptRoot -Parent            # needle/
$repo = Split-Path $proj -Parent
$bin  = "$repo\build\needle\bin"
$dst  = "/data/local/tmp/needle"

if (-not $queries) {
    $queries = @("turn on the flashlight", "wake me up at 7:30", "open youtube", "set the volume to 40", "call mom")
}

# push only what changed is not worth the trouble: the model is pushed once (skip if already there)
& $ADB shell mkdir -p $dst | Out-Null
& $ADB push "$bin\needle_cli" "$dst/" | Out-Null
foreach ($s in Get-ChildItem $bin -Filter *.spv) { & $ADB push $s.FullName "$dst/" | Out-Null }
& $ADB push "$proj\tools\phone_tools.json" "$dst/" | Out-Null
$has = & $ADB shell "ls $dst/needle3-q8.bin 2>/dev/null"
if (-not $has) { & $ADB push "$proj\models\needle3-q8.bin" "$dst/" | Out-Null }
& $ADB shell chmod 755 "$dst/needle_cli"

# queries are quoted for the phone shell
$q = ($queries | ForEach-Object { "'" + ($_ -replace "'", "") + "'" }) -join " "
$list = if ($backend -eq "both") { @("cpu", "gpu") } else { @($backend) }
foreach ($b in $list) {
    Write-Host "---- $b"
    & $ADB shell "cd $dst && ./needle_cli needle3-q8.bin phone_tools.json $b . $q"
}
