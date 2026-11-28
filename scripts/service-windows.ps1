<#
.SYNOPSIS
  Manage SovitsKit as a hidden, local resident Windows TTS background service (AtLogOn Scheduled Task).

.DESCRIPTION
  Installs, starts, stops, restarts, inspects, and views logs for a supervised SovitsKit local HTTP
  daemon running without a console window. Uses a named-pipe control file for clean graceful stops
  and queries GET /health on loopback for live readiness reporting.
#>
[CmdletBinding()]
param(
  [Parameter(Mandatory = $true, Position = 0)]
  [ValidateSet('install', 'uninstall', 'start', 'stop', 'restart', 'status', 'logs')]
  [string]$Action,

  [string]$TaskName = 'SovitsKitLocalTTS',
  [string]$ConfigPath = '',
  [string]$BindHost = '127.0.0.1',
  [ValidateRange(1, 65535)]
  [int]$Port = 9879,
  [ValidateSet('reject', 'queue', 'preempt')]
  [string]$BusyPolicy = 'preempt',
  [ValidateRange(0, 128)]
  [int]$QueueCapacity = 4,
  [ValidateRange(100, 3600000)]
  [int]$IdleTimeoutMs = 60000,
  [string]$NodePath = '',
  [string]$LogFile = '',
  [string]$ControlFile = '',
  [switch]$NoWarmup,
  [ValidateRange(1, 5000)]
  [int]$TailLines = 80
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$CliEntry = Join-Path $ProjectRoot 'dist\cli.js'
$StateRoot = Join-Path $ProjectRoot '.sovitskit'

if ([string]::IsNullOrWhiteSpace($ConfigPath)) {
  $ConfigPath = Join-Path $ProjectRoot 'sovitskit.local.json'
} else {
  $ConfigPath = [System.IO.Path]::GetFullPath($ConfigPath)
}

if ([string]::IsNullOrWhiteSpace($LogFile)) {
  $LogFile = Join-Path $StateRoot 'logs\service.log'
} else {
  $LogFile = [System.IO.Path]::GetFullPath($LogFile)
}

if ([string]::IsNullOrWhiteSpace($ControlFile)) {
  $ControlFile = Join-Path $StateRoot 'service.control.json'
} else {
  $ControlFile = [System.IO.Path]::GetFullPath($ControlFile)
}

$LauncherScript = Join-Path $StateRoot 'service-launcher.vbs'

function Resolve-NodeExe {
  if (-not [string]::IsNullOrWhiteSpace($NodePath)) {
    $resolved = [System.IO.Path]::GetFullPath($NodePath)
    if (-not (Test-Path -LiteralPath $resolved)) {
      throw "Node executable not found: $resolved"
    }
    return $resolved
  }
  $cmd = Get-Command node -ErrorAction SilentlyContinue
  if (-not $cmd) {
    throw 'node.exe not found in PATH; pass -NodePath explicitly.'
  }
  return $cmd.Source
}

function Build-ServeArguments {
  $argList = @(
    $CliEntry,
    'serve',
    '--config', $ConfigPath,
    '--host', $BindHost,
    '--port', [string]$Port,
    '--supervised',
    '--busy-policy', $BusyPolicy,
    '--idle-timeout-ms', [string]$IdleTimeoutMs,
    '--log-file', $LogFile,
    '--control-file', $ControlFile
  )
  if ($BusyPolicy -eq 'queue') {
    $argList += @('--queue-capacity', [string]$QueueCapacity)
  }
  if (-not $NoWarmup) {
    $argList += '--warmup'
  }
  return ,$argList
}

function Quote-Arg([string]$Value) {
  if ($Value -match '[\s"]') {
    return '"' + ($Value -replace '"', '\"') + '"'
  }
  return $Value
}

function Write-HiddenLauncher([string]$NodeExe) {
  New-Item -ItemType Directory -Path (Split-Path -Parent $LauncherScript) -Force | Out-Null
  New-Item -ItemType Directory -Path (Split-Path -Parent $LogFile) -Force | Out-Null
  $serveArgs = Build-ServeArguments
  $quotedArgs = ($serveArgs | ForEach-Object { Quote-Arg $_ }) -join ' '
  $cmdLine = (Quote-Arg $NodeExe) + ' ' + $quotedArgs
  $vbsEscaped = $cmdLine.Replace('"', '""')
  $dirEscaped = $ProjectRoot.Replace('"', '""')
  $vbs = @(
    "' Auto-generated SovitsKit windowless background service launcher",
    'Dim shell',
    'Set shell = CreateObject("WScript.Shell")',
    "shell.CurrentDirectory = ""$dirEscaped""",
    "shell.Run ""$vbsEscaped"", 0, False"
  ) -join "`r`n"
  Set-Content -LiteralPath $LauncherScript -Value $vbs -Encoding ASCII
}

function Get-HealthResponse {
  $urlHost = if ($BindHost -eq '::1') { '[::1]' } else { $BindHost }
  $url = "http://${urlHost}:${Port}/health"
  try {
    $resp = Invoke-WebRequest -Uri $url -Method GET -TimeoutSec 3 -UseBasicParsing
    return @{ reachable = $true; httpStatus = [int]$resp.StatusCode; body = ($resp.Content | ConvertFrom-Json) }
  } catch {
    $webResp = $_.Exception.Response
    if ($webResp) {
      try {
        $reader = New-Object System.IO.StreamReader($webResp.GetResponseStream())
        $raw = $reader.ReadToEnd()
        $reader.Close()
        return @{ reachable = $true; httpStatus = [int]$webResp.StatusCode; body = ($raw | ConvertFrom-Json) }
      } catch {
        return @{ reachable = $true; httpStatus = [int]$webResp.StatusCode; body = $null }
      }
    }
    return @{ reachable = $false; httpStatus = $null; body = $null }
  }
}

function Stop-SovitsKitService {
  if (-not (Test-Path -LiteralPath $ControlFile)) {
    Write-Output "Control file not found ($ControlFile); service may already be stopped."
    return
  }
  $nodeExe = Resolve-NodeExe
  & $nodeExe $CliEntry 'serve-stop' '--control-file' $ControlFile
  if ($LASTEXITCODE -ne 0) {
    throw "Graceful stop failed (exit code $LASTEXITCODE)."
  }
}

function Start-SovitsKitService {
  if (-not (Test-Path -LiteralPath $CliEntry)) {
    throw "Built CLI not found at $CliEntry; run 'npm run build' first."
  }
  if (-not (Test-Path -LiteralPath $ConfigPath)) {
    throw "Config file not found at $ConfigPath."
  }
  $nodeExe = Resolve-NodeExe
  Write-HiddenLauncher -NodeExe $nodeExe

  $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  if ($task) {
    Start-ScheduledTask -TaskName $TaskName
  } else {
    Start-Process -FilePath 'wscript.exe' -ArgumentList @('//B', '//NoLogo', $LauncherScript) -WorkingDirectory $ProjectRoot -WindowStyle Hidden
  }

  $deadline = (Get-Date).AddSeconds(60)
  $lastHealth = $null
  while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 750
    $lastHealth = Get-HealthResponse
    if ($lastHealth.reachable -and $lastHealth.httpStatus -eq 200) {
      Write-Output ($lastHealth | ConvertTo-Json -Depth 6)
      return
    }
  }
  Write-Warning 'Service started in background, but /health did not reach 200 ready within 60s. Check -Action status or -Action logs.'
  if ($lastHealth) {
    Write-Output ($lastHealth | ConvertTo-Json -Depth 6)
  }
}

switch ($Action) {
  'install' {
    if (-not (Test-Path -LiteralPath $CliEntry)) {
      throw "Built CLI not found at $CliEntry; run 'npm run build' first."
    }
    if (-not (Test-Path -LiteralPath $ConfigPath)) {
      throw "Config file not found at $ConfigPath."
    }
    $nodeExe = Resolve-NodeExe
    Write-HiddenLauncher -NodeExe $nodeExe

    $taskAction = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument ("//B //NoLogo " + (Quote-Arg $LauncherScript)) -WorkingDirectory $ProjectRoot
    $taskTrigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
    $taskSettings = New-ScheduledTaskSettingsSet `
      -AllowStartIfOnBatteries `
      -DontStopIfGoingOnBatteries `
      -StartWhenAvailable `
      -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
      -RestartCount 3 `
      -RestartInterval (New-TimeSpan -Minutes 1) `
      -MultipleInstances IgnoreNew
    $taskPrincipal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

    Register-ScheduledTask -TaskName $TaskName -Action $taskAction -Trigger $taskTrigger -Settings $taskSettings -Principal $taskPrincipal -Description 'SovitsKit supervised local TTS background service' -Force | Out-Null
    Write-Output ([ordered]@{
      installed = $true
      taskName = $TaskName
      launcher = $LauncherScript
      config = $ConfigPath
      logFile = $LogFile
      controlFile = $ControlFile
      endpoint = "http://${BindHost}:${Port}"
    } | ConvertTo-Json -Depth 4)
  }

  'uninstall' {
    if (Test-Path -LiteralPath $ControlFile) {
      try { Stop-SovitsKitService } catch { Write-Warning $_.Exception.Message }
    }
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($task) {
      Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    }
    if (Test-Path -LiteralPath $LauncherScript) {
      Remove-Item -LiteralPath $LauncherScript -Force -ErrorAction SilentlyContinue
    }
    Write-Output ([ordered]@{ uninstalled = $true; taskName = $TaskName } | ConvertTo-Json)
  }

  'start' {
    Start-SovitsKitService
  }

  'stop' {
    Stop-SovitsKitService
  }

  'restart' {
    if (Test-Path -LiteralPath $ControlFile) {
      try { Stop-SovitsKitService } catch { Write-Warning $_.Exception.Message }
    }
    Start-Sleep -Milliseconds 500
    Start-SovitsKitService
  }

  'status' {
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    $health = Get-HealthResponse
    $result = [ordered]@{
      taskInstalled = ($null -ne $task)
      taskState = if ($task) { [string]$task.State } else { $null }
      controlFileExists = (Test-Path -LiteralPath $ControlFile)
      endpoint = "http://${BindHost}:${Port}"
      health = $health
    }
    Write-Output ($result | ConvertTo-Json -Depth 6)
  }

  'logs' {
    if (-not (Test-Path -LiteralPath $LogFile)) {
      Write-Output "Log file not found: $LogFile"
      return
    }
    Get-Content -LiteralPath $LogFile -Tail $TailLines -Encoding UTF8
  }
}
