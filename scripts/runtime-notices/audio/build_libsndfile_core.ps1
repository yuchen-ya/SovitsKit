param(
    [Parameter(Mandatory=$true)]
    [string]$SourceArchive,
    [string]$WorkDirectory = (Join-Path $PWD 'libsndfile-core-build'),
    [string]$CMake = 'cmake',
    [string]$Ninja = 'ninja'
)

# Run in an x64 Visual Studio Developer PowerShell with CMake and Ninja available.
# The source files are unchanged; only build options differ from the PyPI DLL.
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $WorkDirectory | Out-Null
$WorkDirectory = (Resolve-Path -LiteralPath $WorkDirectory).Path
tar.exe -xf $SourceArchive -C $WorkDirectory
if ($LASTEXITCODE -ne 0) { throw 'Source extraction failed' }
$source = Join-Path $WorkDirectory 'libsndfile-1.2.2'
$build = Join-Path $WorkDirectory 'build'
& $CMake -S $source -B $build -G Ninja "-DCMAKE_MAKE_PROGRAM=$Ninja" `
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON `
    -DENABLE_EXTERNAL_LIBS=OFF -DENABLE_MPEG=OFF `
    -DBUILD_PROGRAMS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF `
    -DENABLE_CPACK=OFF -DENABLE_PACKAGE_CONFIG=OFF
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
& $CMake --build $build --parallel 4
if ($LASTEXITCODE -ne 0) { throw 'DLL build failed' }
Copy-Item -LiteralPath (Join-Path $build 'sndfile.dll') `
    -Destination (Join-Path $WorkDirectory 'libsndfile_x64.dll')
Write-Output (Join-Path $WorkDirectory 'libsndfile_x64.dll')
