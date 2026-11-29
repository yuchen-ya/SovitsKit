param(
    [string]$GgmlBinDir = "",
    [string]$BuildDir = "",
    [switch]$NoInstallToBinDir
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
$IsNodeModulesInstall = ($ScriptDir -match '(^|[\\/])node_modules([\\/]|$)')
$CallerCwd = (Get-Location).Path

if (-not $GgmlBinDir) {
    if ($env:SOVITSKIT_GGML_BIN_DIR) {
        $GgmlBinDir = $env:SOVITSKIT_GGML_BIN_DIR
    } elseif (Test-Path (Join-Path $CallerCwd ".sovitskit\runtimes\ggml-vulkan\bin")) {
        $GgmlBinDir = Join-Path $CallerCwd ".sovitskit\runtimes\ggml-vulkan\bin"
    } elseif (Test-Path (Join-Path $RepoRoot ".sovitskit\runtimes\ggml-vulkan\bin")) {
        $GgmlBinDir = Join-Path $RepoRoot ".sovitskit\runtimes\ggml-vulkan\bin"
    } else {
        $GgmlBinDir = Join-Path $RepoRoot ".sovitskit\igpu-bakeoff\llama-vulkan\bin"
    }
}
if (-not $BuildDir) {
    if ($IsNodeModulesInstall) {
        $BuildDir = Join-Path $CallerCwd ".sovitskit\build\ggml-gpt"
    } else {
        $BuildDir = Join-Path $ScriptDir "build"
    }
}

$GgmlBinDir = (Resolve-Path $GgmlBinDir).Path
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
$BuildDir = (Resolve-Path $BuildDir).Path

$GgmlDll = Join-Path $GgmlBinDir "ggml.dll"
$GgmlBaseDll = Join-Path $GgmlBinDir "ggml-base.dll"
if (-not (Test-Path $GgmlDll) -or -not (Test-Path $GgmlBaseDll)) {
    throw "Missing ggml.dll or ggml-base.dll in $GgmlBinDir"
}

# Locate MSVC vcvars64.bat
$pf = $env:ProgramFiles
$pf86 = ${env:ProgramFiles(x86)}
$vcvarsCandidates = @(
    (Join-Path $pf "Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"),
    (Join-Path $pf "Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
    (Join-Path $pf "Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    (Join-Path $pf86 "Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")
)
$vcvars = $vcvarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) {
    throw "Could not find vcvars64.bat"
}

# Import MSVC environment into current PowerShell session
$envDump = cmd /c "`"$vcvars`" >nul 2>&1 && set"
foreach ($line in $envDump) {
    if ($line -match "^([^=]+)=(.*)$") {
        Set-Item -Path "Env:$($matches[1])" -Value $matches[2]
    }
}

function New-ImportLibFromDll {
    param([string]$DllPath, [string]$OutDir)
    $baseName = [System.IO.Path]::GetFileNameWithoutExtension($DllPath)
    $defPath = Join-Path $OutDir "$baseName.def"
    $libPath = Join-Path $OutDir "$baseName.lib"

    $exports = & dumpbin /nologo /exports $DllPath
    if ($LASTEXITCODE -ne 0) { throw "dumpbin failed on $DllPath" }

    $names = New-Object System.Collections.Generic.List[string]
    $inTable = $false
    foreach ($line in $exports) {
        if ($line -match "^\s*ordinal\s+hint\s+RVA\s+name") {
            $inTable = $true
            continue
        }
        if ($inTable) {
            if ($line -match "^\s*Summary") { break }
            if ($line -match "^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)") {
                $sym = $matches[1]
                if ($sym -and $sym -ne "[NONAME]") {
                    $names.Add($sym)
                }
            }
        }
    }
    if ($names.Count -eq 0) { throw "No exported symbols found in $DllPath" }

    $defLines = @("LIBRARY $baseName.dll", "EXPORTS") + ($names | ForEach-Object { "    $_" })
    Set-Content -Path $defPath -Value $defLines -Encoding ASCII

    & lib /nologo /def:$defPath /out:$libPath /machine:x64 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "lib.exe failed generating $libPath" }
    return $libPath
}

Write-Host "[build] Generating import libs from $GgmlBinDir ..."
$ggmlLib = New-ImportLibFromDll -DllPath $GgmlDll -OutDir $BuildDir
$ggmlBaseLib = New-ImportLibFromDll -DllPath $GgmlBaseDll -OutDir $BuildDir

$srcFile = Join-Path $ScriptDir "sovitskit_ggml_gpt.cpp"
$incDir = Join-Path $ScriptDir "third_party\ggml"
$outDll = Join-Path $BuildDir "sovitskit_ggml_gpt.dll"
$tmpDll = Join-Path $BuildDir "sovitskit_ggml_gpt.new.dll"
$objFile = Join-Path $BuildDir "sovitskit_ggml_gpt.obj"

# Best-effort cleanup of any previously rotated unlocked DLLs
Get-ChildItem -Path $BuildDir -Filter "sovitskit_ggml_gpt.prev.*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
    Remove-Item -Force $_.FullName -ErrorAction SilentlyContinue
}
if (Test-Path $tmpDll) { Remove-Item -Force $tmpDll -ErrorAction SilentlyContinue }

Write-Host "[build] Compiling $srcFile -> $outDll ..."
& cl /nologo /O2 /arch:AVX2 /MD /EHsc /std:c++17 /W3 /LD `
    /DGSV_GPT_BUILD /DGGML_SHARED /D_CRT_SECURE_NO_WARNINGS `
    /I"$ScriptDir" /I"$incDir" `
    "$srcFile" /Fo"$objFile" /Fe"$tmpDll" `
    /link "$ggmlLib" "$ggmlBaseLib"
if ($LASTEXITCODE -ne 0) {
    throw "cl.exe compilation failed with exit code $LASTEXITCODE"
}

if (Test-Path $outDll) {
    try {
        Remove-Item -Force $outDll -ErrorAction Stop
    } catch {
        $prevDll = Join-Path $BuildDir "sovitskit_ggml_gpt.prev.$PID.dll"
        Move-Item -Force $outDll $prevDll
        Write-Host "[build] Existing DLL in use; rotated to $(Split-Path -Leaf $prevDll)"
    }
}
Move-Item -Force $tmpDll $outDll

Write-Host "[build] Built $outDll ($((Get-Item $outDll).Length) bytes)"

if (-not $NoInstallToBinDir) {
    $normBuild = [System.IO.Path]::GetFullPath($BuildDir).TrimEnd('\', '/')
    $normBin = [System.IO.Path]::GetFullPath($GgmlBinDir).TrimEnd('\', '/')
    if (-not $normBuild.Equals($normBin, [System.StringComparison]::OrdinalIgnoreCase)) {
        $installedDll = Join-Path $GgmlBinDir "sovitskit_ggml_gpt.dll"
        Get-ChildItem -Path $GgmlBinDir -Filter "sovitskit_ggml_gpt.prev.*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
            Remove-Item -Force $_.FullName -ErrorAction SilentlyContinue
        }
        if (Test-Path $installedDll) {
            try {
                Remove-Item -Force $installedDll -ErrorAction Stop
            } catch {
                $prevInstalled = Join-Path $GgmlBinDir "sovitskit_ggml_gpt.prev.$PID.dll"
                Move-Item -Force $installedDll $prevInstalled
                Write-Host "[build] Existing installed DLL in use; rotated to $(Split-Path -Leaf $prevInstalled)"
            }
        }
        Copy-Item -Force $outDll $installedDll
        Write-Host "[build] Installed $installedDll"
    }
}
