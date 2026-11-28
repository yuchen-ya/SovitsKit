param(
  [Parameter(Mandatory=$true)][string]$Config,
  [Parameter(Mandatory=$true)][string]$Out,
  [Parameter(Mandatory=$true)][string]$Text,
  [int]$Runs = 6,
  [switch]$Stream,
  [switch]$PrepareSpeaker,
  [switch]$CheckCancel
)
$ErrorActionPreference = 'Stop'
$prefix = [IO.Path]::GetFullPath($Out)
foreach ($suffix in @('.json','.gpu.csv','.gpu.json','.stdout.log','.stderr.log')) {
  if(Test-Path -LiteralPath ($prefix + $suffix)) { throw "Refusing to overwrite $prefix$suffix" }
}
$parent = Split-Path $prefix -Parent
New-Item -ItemType Directory -Path $parent -Force | Out-Null
$c = Get-Content -Raw -Encoding utf8 -LiteralPath $Config | ConvertFrom-Json
if ($c.device -ne 'cuda') { throw 'GPU measurement requires an explicit CUDA config' }
$beforeApps = & nvidia-smi --query-compute-apps=pid --format=csv,noheader
$gpu = & nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
$sampler = $null
try {
  $stopFile = $prefix + '.sampler-stop'
  if(Test-Path -LiteralPath $stopFile){throw 'Sampler stop sentinel already exists'}
  $samplerArgs = @(('"'+(Join-Path $PSScriptRoot 'gpu-sampler.mjs')+'"'),('"'+$prefix+'.gpu.csv"'),('"'+$stopFile+'"'))
  $sampler = Start-Process -FilePath (Get-Command node).Source -ArgumentList $samplerArgs -WindowStyle Hidden -PassThru
  Start-Sleep -Milliseconds 1000
  if ($sampler.HasExited) { throw 'GPU sampler failed to start' }
  $runStart = Get-Date
  $cliArgs = @((Join-Path $PSScriptRoot '..\dist\cli.js'),'bench','--config',$Config,'--text',$Text,'--out',$prefix,'--runs',"$Runs")
  if($PrepareSpeaker){$cliArgs=@((Join-Path $PSScriptRoot '..\dist\cli.js'),'prepare-trt-speaker','--config',$Config,'--out',($prefix+'.plan'))}
  if($Stream) { $cliArgs += '--stream' }
  if($CheckCancel) { $cliArgs += '--check-cancel' }
  & node @cliArgs 1> ($prefix + '.stdout.log') 2> ($prefix + '.stderr.log')
  $benchExit = $LASTEXITCODE
  $runEnd = Get-Date
  Start-Sleep -Milliseconds 1000
} finally {
  # This is our own telemetry child, not a model or another user's service.
  if ($sampler -and -not $sampler.HasExited) { New-Item -ItemType File -Path $stopFile | Out-Null; if(-not $sampler.WaitForExit(6000)){Stop-Process -Id $sampler.Id}; Remove-Item -LiteralPath $stopFile }
}
$samples = @(Get-Content -LiteralPath ($prefix + '.gpu.csv') | ForEach-Object {
  $parts = $_.Split(',') | ForEach-Object { $_.Trim() }
  if($parts.Length -eq 4) { [pscustomobject]@{ time=[datetime]::ParseExact($parts[0],'yyyy/MM/dd HH:mm:ss.fff',[cultureinfo]::InvariantCulture); memoryMiB=[int]$parts[2]; utilization=[int]$parts[3] } }
})
function Median($values) { $v=@($values | Sort-Object); if(!$v.Count){return $null}; if($v.Count % 2){return $v[[int][math]::Floor($v.Count/2)]}; return ($v[$v.Count/2-1]+$v[$v.Count/2])/2 }
$pre=@($samples | Where-Object time -lt $runStart)
$active=@($samples | Where-Object { $_.time -ge $runStart -and $_.time -le $runEnd })
$post=@($samples | Where-Object time -gt $runEnd)
$baseline=Median @($pre.memoryMiB)
$postMedian=Median @($post.memoryMiB)
$peak=($active | Measure-Object memoryMiB -Maximum).Maximum
$workerPid=$null; $workerExited=$null
if(Test-Path -LiteralPath ($prefix+'.json')) { $report=Get-Content -Raw -Encoding utf8 -LiteralPath ($prefix+'.json') | ConvertFrom-Json; $workerPid=$report.runtime.pid; if($workerPid){ $workerExited= -not [bool](Get-Process -Id $workerPid -ErrorAction SilentlyContinue) } }
if(-not $workerPid -and (Test-Path -LiteralPath ($prefix+'.start.json'))){$report=Get-Content -Raw -Encoding utf8 -LiteralPath ($prefix+'.start.json') | ConvertFrom-Json; $workerPid=$report.runtime.pid; $workerExited= -not [bool](Get-Process -Id $workerPid -ErrorAction SilentlyContinue)}
$afterApps = & nvidia-smi --query-compute-apps=pid --format=csv,noheader
$intervals=@(for($i=1;$i -lt $samples.Count;$i++){($samples[$i].time-$samples[$i-1].time).TotalMilliseconds})
$summary=[ordered]@{scope='device-wide-WDDM';targetSampleIntervalMs=100;actualMedianSampleIntervalMs=(Median $intervals);gpu=$gpu;runStartUtc=$runStart.ToUniversalTime().ToString('o');runEndUtc=$runEnd.ToUniversalTime().ToString('o');preSamples=$pre.Count;activeSamples=$active.Count;postSamples=$post.Count;idleMedianMiB=$baseline;peakMiB=$peak;peakDeltaMiB=if($null -ne $baseline){$peak-$baseline}else{$null};postMedianMiB=$postMedian;postDeltaMiB=if($null -ne $baseline -and $null -ne $postMedian){$postMedian-$baseline}else{$null};workerPid=$workerPid;workerExited=$workerExited;benchmarkExitCode=$benchExit;beforeComputePids=$beforeApps;afterComputePids=$afterApps;note='Device-wide sampled memory includes background graphics. Per-process WDDM memory may be unavailable. Startup/requests included; engine build/capture is not excluded.'}
$summary | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath ($prefix+'.gpu.json') -Encoding utf8
$summary | ConvertTo-Json -Depth 6
if($benchExit -ne 0){ throw "Benchmark failed ($benchExit); see stderr log. GPU samples were preserved." }
if($workerExited -ne $true){ throw 'Worker exit could not be confirmed' }
