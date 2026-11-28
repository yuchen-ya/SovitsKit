param(
  [Parameter(Mandatory=$true)][string]$CudaRoot,
  [Parameter(Mandatory=$true)][string]$VisualStudioRoot,
  [Parameter(Mandatory=$true)][string]$TensorRtRoot,
  [Parameter(Mandatory=$true)][string]$OutDir
)
$ErrorActionPreference='Stop'
$out=[IO.Path]::GetFullPath($OutDir)
if(Test-Path -LiteralPath $out){throw 'Refusing existing probe directory'}
New-Item -ItemType Directory -Path $out | Out-Null
$vcvars=Join-Path $VisualStudioRoot 'VC\Auxiliary\Build\vcvars64.bat'
$envCmd=Join-Path $out 'read-msvc-env.cmd'
@('@echo off',('call "'+$vcvars+'" >nul'),'if errorlevel 1 exit /b 1','set') | Set-Content -LiteralPath $envCmd -Encoding ascii
$lines=& cmd.exe /d /c $envCmd
if($LASTEXITCODE -ne 0){throw 'Could not initialize existing MSVC tools'}
foreach($line in $lines){$eq=$line.IndexOf('='); if($eq -gt 0){[Environment]::SetEnvironmentVariable($line.Substring(0,$eq),$line.Substring($eq+1),'Process')}}
$cu=Join-Path $out 'sm120.cu'
'__global__ void sovitskit_probe(float* x) { x[0] += 1.0f; }' | Set-Content -LiteralPath $cu -Encoding ascii
& (Join-Path $CudaRoot 'bin\nvcc.exe') -arch=sm_120 -c $cu -o (Join-Path $out 'sm120.obj') 2>&1 | Out-File -LiteralPath (Join-Path $out 'nvcc.log') -Encoding utf8
$nvccExit=$LASTEXITCODE
$cpp=Join-Path $out 'trt-header.cpp'
'#include <NvInfer.h>' | Set-Content -LiteralPath $cpp -Encoding ascii
'int main() { return NV_TENSORRT_MAJOR; }' | Add-Content -LiteralPath $cpp -Encoding ascii
& cl.exe /nologo /std:c++17 /c $cpp ('/I'+(Join-Path $TensorRtRoot 'include')) ('/I'+(Join-Path $CudaRoot 'include')) ('/Fo'+(Join-Path $out 'trt-header.obj')) 2>&1 | Out-File -LiteralPath (Join-Path $out 'trt-header.log') -Encoding utf8
$headerExit=$LASTEXITCODE
$cmake=Get-Command cmake -ErrorAction SilentlyContinue
$report=[ordered]@{kind='native-static-compatibility-probe';cudaRoot=$CudaRoot;visualStudioRoot=$VisualStudioRoot;tensorRtRoot=$TensorRtRoot;cmake=if($cmake){$cmake.Source}else{$null};sm120NvccExit=$nvccExit;tensorRtHeaderCompileExit=$headerExit;trtImportLibraries=@(Get-ChildItem -LiteralPath (Join-Path $TensorRtRoot 'lib') -Filter '*.lib' | Select-Object -ExpandProperty Name);note='Compile probes only, no GPU inference. Full C++ project and submodules have not been built.'}
$report | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $out 'report.json') -Encoding utf8
$report | ConvertTo-Json -Depth 4
