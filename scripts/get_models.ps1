# get_models.ps1 - downloads the weights (not in git) and builds the Needle 3 file the C engine reads.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
#   .\scripts\get_models.ps1
#
# 1. Kroko ASR, 2/4-bit, from my esp32-pie-asr project (CC-BY-SA 4.0, Kroko by Banafo)  26.6 MB
# 2. Needle 3 from Cactus-Compute (Apache-2.0)                                            242 MB
# 3. tools/export.py: safetensors -> needle3-q8.bin (int8, one scale per row)              125 MB
#    needs Python with numpy, safetensors, sentencepiece
# Revisions are pinned, and each file is checked with its SHA-256.
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent

$HF_KROKO  = "https://huggingface.co/BoumedineBillal/esp32-pie-asr-kroko-en/resolve/d97c28a8"
$HF_NEEDLE = "https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8"

# download url -> file, skip if it is already there with the right hash
function Get-Checked($url, $file, $sha) {
    if ((Test-Path $file) -and (-not $sha -or (Get-FileHash $file -Algorithm SHA256).Hash -eq $sha)) {
        Write-Host "have  $(Split-Path $file -Leaf)"
        return
    }
    Write-Host "get   $(Split-Path $file -Leaf)"
    Invoke-WebRequest $url -OutFile $file -UseBasicParsing
    if ($sha -and (Get-FileHash $file -Algorithm SHA256).Hash -ne $sha) { throw "bad SHA-256: $file" }
}

$asr = "$repo\pieasr_vulkan\models"
$ndl = "$repo\needle\models"
New-Item -ItemType Directory -Force $asr, $ndl | Out-Null

Get-Checked "$HF_KROKO/kroko-en-q24-v1.bin" "$asr\kroko-en-q24-v1.bin" `
    "52673E74BE9B44948640C6652CE8FD5B2B1B1FAA4A66F3F8E43105405A38CE9F"
Get-Checked "$HF_NEEDLE/checkpoints/needle3.safetensors" "$ndl\needle3.safetensors" `
    "C234C70DCCC7A9115E7C41AC2E41D3655FEA3B85C245DD898B46179FB90C6C0C"
Get-Checked "$HF_NEEDLE/tokenizer/tokenizer.model" "$ndl\tokenizer.model" $null

# the int8 file for the C engine
if (-not (Test-Path "$ndl\needle3-q8.bin")) {
    Write-Host "export needle3-q8.bin"
    python "$repo\needle\tools\export.py" "$ndl\needle3.safetensors" "$ndl\tokenizer.model" "$ndl\needle3-q8.bin"
    if ($LASTEXITCODE) { throw "export.py failed (pip install numpy safetensors sentencepiece)" }
}
Write-Host "models ok"
