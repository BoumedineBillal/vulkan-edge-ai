# build_apk.ps1 - builds the Needle 3 voice agent APK without Gradle, then installs it on the phone.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
#   .\build_apk.ps1              build + install
#   .\build_apk.ps1 -NoInstall   build only
# Steps: native lib (NDK clang) -> shaders (glslc) -> javac -> d8 -> aapt2 -> add dex + lib -> zipalign -> apksigner
# Output: <repo>/build/voice_agent/needle-voice.apk
param([switch]$NoInstall)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\..\..\scripts\android_env.ps1"          # $SDK $NDK $CC $GLSLC $ADB $BT $JAR_A $JDK
if (-not $JDK -or -not (Test-Path "$JDK\bin\javac.exe")) { throw "set JAVA_HOME to a JDK 17" }
$env:JAVA_HOME = $JDK                                # d8 and apksigner are java programs
$env:PATH = "$JDK\bin;$env:PATH"

$app   = $PSScriptRoot                                # needle/android
$proj  = Split-Path $app -Parent                      # needle/
$repo  = Split-Path $proj -Parent                     # vulkan-edge-ai/
$asr   = "$repo\pieasr_vulkan"
$out   = "$repo\build\voice_agent"
$obj   = "$out\obj"
$assets = "$out\assets"
$libdir = "$out\apk_extra\lib\arm64-v8a"
New-Item -ItemType Directory -Force $obj, $assets, $libdir, "$out\classes", "$out\dex" | Out-Null

# ---------------------------------------------------------------- 1) native library libvoiceagent.so
$common = @("-O2", "-Wall", "-Wno-unused-function", "-ffp-contract=off", "-std=gnu11", "-fPIC")
$fNeedle = $common + @("-DND_GPU", "-I$proj\engine\include", "-I$proj\gpu", "-I$proj\agent", "-I$repo\vkcore\include")
$fAsr    = $common + @("-I$asr\engine\include", "-I$asr\engine\src", "-I$repo\vkcore\include")
$fJni    = $common + @("-I$asr\engine\include", "-I$proj\agent")

# (source, flags) pairs; each source is compiled only when it changed
$jobs = @()
foreach ($s in Get-ChildItem -Recurse "$asr\engine\src" -Filter *.c) { $jobs += ,@($s, $fAsr) }
$jobs += ,@((Get-Item "$asr\gpu\gpu_tiles.c"), $fAsr)
foreach ($s in Get-ChildItem "$proj\engine\src" -Filter *.c) { $jobs += ,@($s, $fNeedle) }
$jobs += ,@((Get-Item "$proj\gpu\needle_gpu.c"), $fNeedle)
$jobs += ,@((Get-Item "$proj\agent\needle_agent.c"), $fNeedle)
$jobs += ,@((Get-Item "$repo\vkcore\src\vkcore.c"), $fNeedle)        # one vkcore for both
$jobs += ,@((Get-Item "$app\jni\voice_agent_jni.c"), $fJni)
$objs = @()
foreach ($j in $jobs) {
    $s = $j[0]
    $o = "$obj\" + ($s.FullName.Substring($repo.Length + 1) -replace '[\\/]', '_') + ".o"
    if (-not (Test-Path $o) -or (Get-Item $o).LastWriteTime -lt $s.LastWriteTime) {
        & $CC @($j[1]) -c $s.FullName -o $o
        if ($LASTEXITCODE) { throw "compile failed: $($s.Name)" }
    }
    $objs += $o
}
& $CC -shared -o "$libdir\libvoiceagent.so" @objs -lvulkan -llog -lm
if ($LASTEXITCODE) { throw "link failed: libvoiceagent.so" }
Write-Host "native lib ok"

# ---------------------------------------------------------------- 2) assets: shaders, models, tools
foreach ($s in Get-ChildItem "$proj\gpu\shaders" -Filter *.comp) {
    & $GLSLC --target-env=vulkan1.1 -O -I "$proj\gpu" -I "$proj\gpu\shaders" $s.FullName -o "$assets\$($s.BaseName).spv"
    if ($LASTEXITCODE) { throw "glslc failed: $($s.Name)" }
}
& $GLSLC --target-env=vulkan1.1 -O "$asr\gpu\shaders\cq_tiles.comp" -o "$assets\cq_tiles.spv"
& $GLSLC --target-env=vulkan1.1 -O -DDENSE "$asr\gpu\shaders\cq_tiles.comp" -o "$assets\dense_tiles.spv"
if ($LASTEXITCODE) { throw "glslc failed: cq_tiles" }
# big files: copy only when missing or changed
foreach ($f in "$proj\models\needle3-q8.bin", "$asr\models\kroko-en-q24-v1.bin", "$proj\tools\phone_tools.json") {
    $d = "$assets\" + (Split-Path $f -Leaf)
    if (-not (Test-Path $d) -or (Get-Item $d).Length -ne (Get-Item $f).Length -or
        (Get-Item $d).LastWriteTime -lt (Get-Item $f).LastWriteTime) { Copy-Item $f $d -Force }
}

# ---------------------------------------------------------------- 3) java -> dex
Remove-Item -Recurse -Force "$out\classes\*", "$out\dex\*" -ErrorAction SilentlyContinue
$java = (Get-ChildItem -Recurse "$app\src" -Filter *.java).FullName
& "$JDK\bin\javac.exe" -source 8 -target 8 -nowarn -Xlint:-options -bootclasspath "$JAR_A;$BT\core-lambda-stubs.jar" -d "$out\classes" @java
if ($LASTEXITCODE) { throw "javac failed" }
$classes = (Get-ChildItem -Recurse "$out\classes" -Filter *.class).FullName
& "$BT\d8.bat" --release --min-api 29 --lib $JAR_A --output "$out\dex" @classes
if ($LASTEXITCODE) { throw "d8 failed" }

# ---------------------------------------------------------------- 4) package: manifest + assets (stored, not zipped)
$unsigned = "$out\needle-voice.unsigned.apk"
& "$BT\aapt2.exe" link -o $unsigned -I $JAR_A --manifest "$app\AndroidManifest.xml" -A $assets `
    -0 bin -0 spv -0 json --min-sdk-version 29 --target-sdk-version 33
if ($LASTEXITCODE) { throw "aapt2 link failed" }
# classes.dex and the .so go in with jar (-0 = stored, M = no jar manifest)
Copy-Item "$out\dex\classes.dex" "$out\apk_extra\classes.dex" -Force
Push-Location "$out\apk_extra"
& "$JDK\bin\jar.exe" -u -0 -M -f $unsigned classes.dex lib/arm64-v8a/libvoiceagent.so
$rc = $LASTEXITCODE
Pop-Location
if ($rc) { throw "jar update failed" }

# ---------------------------------------------------------------- 5) align + sign (debug key, made once)
$aligned = "$out\needle-voice.aligned.apk"
$apk = "$out\needle-voice.apk"
& "$BT\zipalign.exe" -p -f 4 $unsigned $aligned
if ($LASTEXITCODE) { throw "zipalign failed" }
$ks = "$out\debug.keystore"
if (-not (Test-Path $ks)) {
    & "$JDK\bin\keytool.exe" -genkeypair -keystore $ks -storepass android -keypass android -alias debug `
        -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Needle Voice Debug" | Out-Null
}
& "$BT\apksigner.bat" sign --ks $ks --ks-pass pass:android --key-pass pass:android --out $apk $aligned
if ($LASTEXITCODE) { throw "apksigner failed" }
Write-Host ("apk ok -> $apk ({0:N1} MB)" -f ((Get-Item $apk).Length / 1MB))

# ---------------------------------------------------------------- 6) install
if (-not $NoInstall) {
    & $ADB install -r --no-incremental $apk
    if ($LASTEXITCODE) { throw "adb install failed" }
}
