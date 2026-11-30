# android_env.ps1 - finds the Android tools once, for every build/run script of the repo.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
# Dot-source it:   . "$PSScriptRoot\..\..\scripts\android_env.ps1"
# It sets:  $SDK  $NDK  $CC  $GLSLC  $ADB  $BT (build-tools)  $JAR_A (android.jar)  $JDK
#
# Override with the usual variables if your setup is different:
#   ANDROID_HOME (or ANDROID_SDK_ROOT)   default: %LOCALAPPDATA%\Android\Sdk (Android Studio's place)
#   ANDROID_NDK_HOME                     default: the newest NDK inside the SDK
#   JAVA_HOME                            a JDK 17 (only the APK build needs it)

# newest sub-folder of a folder (by version name), or $null
function Get-Newest($dir, $filter = "*") {
    if (-not (Test-Path $dir)) { return $null }
    # "27.0.12077973" / "35.0.0" / "android-33" -> a [version] to sort on
    $d = Get-ChildItem $dir -Directory -Filter $filter | Sort-Object {
        $v = ($_.Name -replace '^[^0-9]*', '') -replace '[^0-9.].*$', ''
        if ($v -notmatch '\.') { $v += '.0' }
        [version]$v
    } | Select-Object -Last 1
    if ($d) { return $d.FullName } else { return $null }
}

$SDK = $env:ANDROID_HOME
if (-not $SDK) { $SDK = $env:ANDROID_SDK_ROOT }
if (-not $SDK) { $SDK = "$env:LOCALAPPDATA\Android\Sdk" }
if (-not (Test-Path $SDK)) { throw "Android SDK not found: set ANDROID_HOME" }

$NDK = $env:ANDROID_NDK_HOME
if (-not $NDK) { $NDK = Get-Newest "$SDK\ndk" }
if (-not $NDK) { throw "Android NDK not found: install it from the SDK manager or set ANDROID_NDK_HOME" }

# API 29 = Android 10, the lowest version the code is tested on
$CC    = "$NDK\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android29-clang.cmd"
$GLSLC = "$NDK\shader-tools\windows-x86_64\glslc.exe"
$ADB   = "$SDK\platform-tools\adb.exe"
$BT    = Get-Newest "$SDK\build-tools"
$JAR_A = "$(Get-Newest "$SDK\platforms" "android-*")\android.jar"
$JDK   = $env:JAVA_HOME
