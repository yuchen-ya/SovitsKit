param(
    [Parameter(Mandatory=$true)]
    [string]$Python311,
    [string]$SourceDirectory = $PSScriptRoot,
    [string]$WorkDirectory = (Join-Path $PWD 'soxr-local-build'),
    [string]$CMake = 'cmake',
    [string]$Ninja = 'ninja'
)

# Run in an x64 Visual Studio Developer PowerShell. CMake 3.31.10 and
# Ninja 1.13.1 were used for the release; no upstream source patch is applied.
$ErrorActionPreference = 'Stop'
$version = & $Python311 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'
if ($LASTEXITCODE -ne 0 -or $version -ne '3.11') { throw 'CPython 3.11 is required' }
$cmakePath = (Get-Command $CMake -ErrorAction Stop).Source
$ninjaPath = (Get-Command $Ninja -ErrorAction Stop).Source
$env:PATH = "$(Split-Path $cmakePath);$(Split-Path $ninjaPath);$env:PATH"
$env:CC = 'cl'
$env:CXX = 'cl'
$env:CMAKE_GENERATOR = 'Ninja'
$env:CMAKE_BUILD_PARALLEL_LEVEL = '4'
New-Item -ItemType Directory -Force $WorkDirectory | Out-Null
$WorkDirectory = (Resolve-Path -LiteralPath $WorkDirectory).Path
& $Python311 -m venv (Join-Path $WorkDirectory 'venv')
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
$python = Join-Path $WorkDirectory 'venv/Scripts/python.exe'
& $python -m pip install --no-deps pip==24.0 scikit-build-core==0.11.6 `
    setuptools==80.9.0 setuptools-scm==9.2.0 packaging==25.0 `
    pathspec==0.12.1 typing-extensions==4.15.0
if ($LASTEXITCODE -ne 0) { throw 'Build tool installation failed' }
& $python -m pip install --no-deps --no-build-isolation `
    (Join-Path $SourceDirectory 'nanobind-2.9.2.tar.gz')
if ($LASTEXITCODE -ne 0) { throw 'Local nanobind source installation failed' }
& $python -m pip wheel --no-deps --no-build-isolation `
    (Join-Path $SourceDirectory 'soxr-1.0.0.tar.gz') `
    -w (Join-Path $WorkDirectory 'wheel')
if ($LASTEXITCODE -ne 0) { throw 'SoXR wheel build failed' }
Write-Output (Join-Path $WorkDirectory 'wheel/soxr-1.0.0-cp311-cp311-win_amd64.whl')
