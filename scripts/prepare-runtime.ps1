param(
  [Parameter(Mandatory=$true)][string]$SourceCheckout,
  [Parameter(Mandatory=$true)][string]$AssetsRoot,
  [string]$StateDir = (Join-Path (Get-Location) '.sovitskit'),
  [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
$pin = 'e91506f1fba265e1841617c3042a1573206a7351'
$source = (Resolve-Path -LiteralPath $SourceCheckout).Path
$assets = (Resolve-Path -LiteralPath $AssetsRoot).Path
$state = [IO.Path]::GetFullPath($StateDir)
$destination = Join-Path $state 'runtimes\gpt-sovits\source'
if (Test-Path -LiteralPath $destination) { throw "Refusing to overwrite runtime: $destination" }
$actual = & git -C $source rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $actual -ne $pin) { throw "Source checkout must be exactly $pin" }
# git archive reads the committed snapshot; uncommitted changes are not copied.
foreach ($required in @('LICENSE','GPT_SoVITS\TTS_infer_pack\TTS.py')) {
  if (-not (Test-Path -LiteralPath (Join-Path $source $required))) { throw "Missing upstream $required" }
}
$g2pw = Join-Path $assets 'GPT_SoVITS\text\G2PWModel'
$speaker = Join-Path $assets 'GPT_SoVITS\pretrained_models\sv\pretrained_eres2netv2w24s4ep4.ckpt'
$lid = Join-Path $assets 'GPT_SoVITS\pretrained_models\fast_langdetect\lid.176.bin'
if (-not (Test-Path -LiteralPath (Join-Path $g2pw 'g2pW.onnx')) -or -not (Test-Path -LiteralPath $speaker)) { throw 'AssetsRoot must contain G2PWModel and the ERes2NetV2 checkpoint; no automatic downloads.' }
if (-not (Test-Path -LiteralPath $lid)) { throw 'Missing fastText lid.176.bin (CC BY-SA 3.0); no automatic downloads.' }
New-Item -ItemType Directory -Path $destination -Force | Out-Null
$archive = Join-Path $state 'source-snapshot.tar'
if (Test-Path -LiteralPath $archive) { throw "Archive already exists: $archive" }
& git -C $source archive --format=tar "--output=$archive" $pin
if ($LASTEXITCODE -ne 0) { throw 'git archive failed' }
& tar -xf $archive -C $destination
if ($LASTEXITCODE -ne 0) { throw 'tar extraction failed' }
Remove-Item -LiteralPath $archive
$repoRoot = Split-Path -Parent $PSScriptRoot
$patchFile = Join-Path $repoRoot 'patches\gpt-sovits-e91506f1.patch'
$patchApplier = Join-Path $repoRoot 'scripts\apply-upstream-patch.py'
if (-not (Test-Path -LiteralPath $patchFile) -or -not (Test-Path -LiteralPath $patchApplier)) {
  throw 'Missing SovitsKit upstream patch files (patches/gpt-sovits-e91506f1.patch and scripts/apply-upstream-patch.py).'
}
$pythonCmd = $null
if ($Python) {
  $pythonCmd = @($Python)
} else {
  foreach ($candidate in @('python', 'python3')) {
    if (Get-Command $candidate -ErrorAction SilentlyContinue) { $pythonCmd = @($candidate); break }
  }
  if (-not $pythonCmd -and (Get-Command 'py' -ErrorAction SilentlyContinue)) { $pythonCmd = @('py', '-3') }
}
if ($pythonCmd) {
  $exe = $pythonCmd[0]
  $prefixArgs = if ($pythonCmd.Count -gt 1) { $pythonCmd[1..($pythonCmd.Count - 1)] } else { @() }
  & $exe @prefixArgs -B $patchApplier $destination --patch $patchFile
  if ($LASTEXITCODE -ne 0) { throw 'Failed to apply SovitsKit upstream runtime patch' }
} else {
  $patchFullPath = [IO.Path]::GetFullPath($patchFile)
  & git -C $destination apply --unsafe-paths --whitespace=nowarn $patchFullPath
  if ($LASTEXITCODE -ne 0) { throw 'Failed to apply SovitsKit upstream runtime patch via git apply' }
}
$g2pwDest = Join-Path $destination 'GPT_SoVITS\text\G2PWModel'
New-Item -ItemType Directory -Path $g2pwDest -Force | Out-Null
Get-ChildItem -LiteralPath $g2pw -File | Where-Object { $_.Extension -in '.onnx','.json','.txt','.py' -or $_.Name -eq 'version' } | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $g2pwDest }
$svDest = Join-Path $destination 'GPT_SoVITS\pretrained_models\sv'
New-Item -ItemType Directory -Path $svDest -Force | Out-Null
Copy-Item -LiteralPath $speaker -Destination $svDest
$lidDest = Join-Path $destination 'GPT_SoVITS\pretrained_models\fast_langdetect'
New-Item -ItemType Directory -Path $lidDest -Force | Out-Null
Copy-Item -LiteralPath $lid -Destination $lidDest
@{source='https://github.com/RVC-Boss/GPT-SoVITS';commit=$pin;license='MIT';patch='patches/gpt-sovits-e91506f1.patch';patchSha256=(Get-FileHash -LiteralPath $patchFile -Algorithm SHA256).Hash;preparedAt=(Get-Date).ToUniversalTime().ToString('o');g2pwSha256=(Get-FileHash -LiteralPath (Join-Path $g2pwDest 'g2pW.onnx') -Algorithm SHA256).Hash;svSha256=(Get-FileHash -LiteralPath (Join-Path $svDest 'pretrained_eres2netv2w24s4ep4.ckpt') -Algorithm SHA256).Hash} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $state 'runtime-provenance.json') -Encoding utf8
Write-Output "Prepared private runtime source: $destination"
Write-Output 'Configure your independent Python interpreter and model paths in sovitskit.local.json. Python and models were not installed.'
