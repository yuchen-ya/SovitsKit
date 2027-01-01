<#
.SYNOPSIS
  Manage SovitsKit as a hidden, local resident Windows TTS background service.

.DESCRIPTION
  Installs, starts, stops, restarts, inspects, and views logs for a supervised SovitsKit local HTTP
  daemon running without a console window. Uses a named-pipe control file for clean graceful stops
  and queries GET /health on loopback for live readiness reporting.

  When invoked from an npm consumer (node_modules\sovitskit\scripts\service-windows.ps1), all
  runtime state (service-launcher.vbs, service-install.json, logs, and control file) is stored in
  the application's .sovitskit directory rather than inside node_modules. In -AutostartMode auto
  (default), install registers an AtLogOn Scheduled Task when elevated and automatically falls back
  to a per-user Windows Startup folder shortcut when running without administrator privileges.
#>
[CmdletBinding()]
param(
  [Parameter(Mandatory = $true, Position = 0)]
  [ValidateSet('install', 'uninstall', 'start', 'stop', 'restart', 'status', 'logs')]
  [string]$Action,

  [string]$TaskName = 'SovitsKitLocalTTS',
  [string]$ConfigPath = '',
  [string]$StateDir = '',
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
  [ValidateSet('auto', 'task', 'startup')]
  [string]$AutostartMode = 'auto',
  [string]$StartupDir = '',
  [switch]$NoWarmup,
  [ValidateRange(1, 5000)]
  [int]$TailLines = 80
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$PackageRoot = Split-Path -Parent $PSScriptRoot
$CliEntry = Join-Path $PackageRoot 'dist\cli.js'
$IsNodeModulesInstall = ($PackageRoot -match '(^|[\\/])node_modules([\\/]|$)')
$CallerCwd = (Get-Location).Path

if ($PSBoundParameters.ContainsKey('ConfigPath') -and -not [string]::IsNullOrWhiteSpace($ConfigPath)) {
  $AppRoot = Split-Path -Parent ([System.IO.Path]::GetFullPath($ConfigPath))
} elseif ($IsNodeModulesInstall) {
  $AppRoot = $CallerCwd
} elseif ((Test-Path -LiteralPath (Join-Path $CallerCwd 'sovitskit.local.json')) -or (Test-Path -LiteralPath (Join-Path $CallerCwd '.sovitskit\service-install.json'))) {
  $AppRoot = $CallerCwd
} else {
  $AppRoot = $PackageRoot
}

if ($PSBoundParameters.ContainsKey('StateDir') -and -not [string]::IsNullOrWhiteSpace($StateDir)) {
  $StateRoot = [System.IO.Path]::GetFullPath($StateDir)
} else {
  $StateRoot = Join-Path $AppRoot '.sovitskit'
}

$MetadataFile = Join-Path $StateRoot 'service-install.json'

function Get-OptionalProperty([object]$Obj, [string]$Name) {
  if ($null -eq $Obj) { return $null }
  $prop = $Obj.PSObject.Properties[$Name]
  if ($null -eq $prop) { return $null }
  return $prop.Value
}

if ($Action -ne 'install' -and (Test-Path -LiteralPath $MetadataFile)) {
  try {
    $saved = Get-Content -LiteralPath $MetadataFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $savedAppRoot = Get-OptionalProperty $saved 'appRoot'
    if (-not $PSBoundParameters.ContainsKey('ConfigPath') -and -not [string]::IsNullOrWhiteSpace($savedAppRoot)) {
      $AppRoot = [System.IO.Path]::GetFullPath($savedAppRoot)
    }
    $savedTaskName = Get-OptionalProperty $saved 'taskName'
    if (-not $PSBoundParameters.ContainsKey('TaskName') -and -not [string]::IsNullOrWhiteSpace($savedTaskName)) {
      $TaskName = [string]$savedTaskName
    }
    $savedConfigPath = Get-OptionalProperty $saved 'configPath'
    if (-not $PSBoundParameters.ContainsKey('ConfigPath') -and -not [string]::IsNullOrWhiteSpace($savedConfigPath)) {
      $ConfigPath = [string]$savedConfigPath
    }
    $savedBindHost = Get-OptionalProperty $saved 'bindHost'
    if (-not $PSBoundParameters.ContainsKey('BindHost') -and -not [string]::IsNullOrWhiteSpace($savedBindHost)) {
      $BindHost = [string]$savedBindHost
    }
    $savedPort = Get-OptionalProperty $saved 'port'
    if (-not $PSBoundParameters.ContainsKey('Port') -and $null -ne $savedPort) {
      $Port = [int]$savedPort
    }
    $savedBusyPolicy = Get-OptionalProperty $saved 'busyPolicy'
    if (-not $PSBoundParameters.ContainsKey('BusyPolicy') -and -not [string]::IsNullOrWhiteSpace($savedBusyPolicy)) {
      $BusyPolicy = [string]$savedBusyPolicy
    }
    $savedQueueCapacity = Get-OptionalProperty $saved 'queueCapacity'
    if (-not $PSBoundParameters.ContainsKey('QueueCapacity') -and $null -ne $savedQueueCapacity) {
      $QueueCapacity = [int]$savedQueueCapacity
    }
    $savedIdleTimeoutMs = Get-OptionalProperty $saved 'idleTimeoutMs'
    if (-not $PSBoundParameters.ContainsKey('IdleTimeoutMs') -and $null -ne $savedIdleTimeoutMs) {
      $IdleTimeoutMs = [int]$savedIdleTimeoutMs
    }
    $savedNodePath = Get-OptionalProperty $saved 'nodePath'
    if (-not $PSBoundParameters.ContainsKey('NodePath') -and -not [string]::IsNullOrWhiteSpace($savedNodePath)) {
      $NodePath = [string]$savedNodePath
    }
    $savedLogFile = Get-OptionalProperty $saved 'logFile'
    if (-not $PSBoundParameters.ContainsKey('LogFile') -and -not [string]::IsNullOrWhiteSpace($savedLogFile)) {
      $LogFile = [string]$savedLogFile
    }
    $savedControlFile = Get-OptionalProperty $saved 'controlFile'
    if (-not $PSBoundParameters.ContainsKey('ControlFile') -and -not [string]::IsNullOrWhiteSpace($savedControlFile)) {
      $ControlFile = [string]$savedControlFile
    }
    $savedStartupDir = Get-OptionalProperty $saved 'startupDir'
    if (-not $PSBoundParameters.ContainsKey('StartupDir') -and -not [string]::IsNullOrWhiteSpace($savedStartupDir)) {
      $StartupDir = [string]$savedStartupDir
    }
    $savedNoWarmup = Get-OptionalProperty $saved 'noWarmup'
    if (-not $PSBoundParameters.ContainsKey('NoWarmup') -and $null -ne $savedNoWarmup) {
      $NoWarmup = [bool]$savedNoWarmup
    }
  } catch {
    Write-Warning "Failed to read service metadata ($MetadataFile): $($_.Exception.Message)"
  }
}

if ([string]::IsNullOrWhiteSpace($ConfigPath)) {
  $ConfigPath = Join-Path $AppRoot 'sovitskit.local.json'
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

if ([string]::IsNullOrWhiteSpace($StartupDir)) {
  $ResolvedStartupDir = [Environment]::GetFolderPath('Startup')
} else {
  $ResolvedStartupDir = [System.IO.Path]::GetFullPath($StartupDir)
}

$LauncherScript = Join-Path $StateRoot 'service-launcher.vbs'
$StartupShortcut = Join-Path $ResolvedStartupDir "$TaskName.lnk"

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
  New-Item -ItemType Directory -Path (Split-Path -Parent $ControlFile) -Force | Out-Null
  $serveArgs = Build-ServeArguments
  $quotedArgs = ($serveArgs | ForEach-Object { Quote-Arg $_ }) -join ' '
  $cmdLine = (Quote-Arg $NodeExe) + ' ' + $quotedArgs
  $vbsEscaped = $cmdLine.Replace('"', '""')
  $dirEscaped = $AppRoot.Replace('"', '""')
  $vbs = @(
    "' Auto-generated SovitsKit windowless background service launcher",
    'Dim shell',
    'Set shell = CreateObject("WScript.Shell")',
    "shell.CurrentDirectory = ""$dirEscaped""",
    "shell.Run ""$vbsEscaped"", 0, False"
  ) -join "`r`n"
  Set-Content -LiteralPath $LauncherScript -Value $vbs -Encoding ASCII
}

function Save-ServiceMetadata([string]$AutostartMethod, [string]$NodeExe) {
  New-Item -ItemType Directory -Path $StateRoot -Force | Out-Null
  $meta = [ordered]@{
    schemaVersion = 1
    taskName = $TaskName
    appRoot = $AppRoot
    stateRoot = $StateRoot
    configPath = $ConfigPath
    bindHost = $BindHost
    port = $Port
    busyPolicy = $BusyPolicy
    queueCapacity = $QueueCapacity
    idleTimeoutMs = $IdleTimeoutMs
    nodePath = $NodeExe
    logFile = $LogFile
    controlFile = $ControlFile
    noWarmup = [bool]$NoWarmup
    autostartMethod = $AutostartMethod
    startupDir = $ResolvedStartupDir
    startupShortcut = if ($AutostartMethod -eq 'startup-shortcut') { $StartupShortcut } else { $null }
    launcherScript = $LauncherScript
  }
  $json = $meta | ConvertTo-Json -Depth 4
  [System.IO.File]::WriteAllText($MetadataFile, $json + "`n", (New-Object System.Text.UTF8Encoding($false)))
}

function Install-StartupShortcut {
  New-Item -ItemType Directory -Path $ResolvedStartupDir -Force | Out-Null
  $wsh = New-Object -ComObject WScript.Shell
  $shortcut = $wsh.CreateShortcut($StartupShortcut)
  $shortcut.TargetPath = Join-Path $env:SystemRoot 'System32\wscript.exe'
  $shortcut.Arguments = '//B //NoLogo ' + (Quote-Arg $LauncherScript)
  $shortcut.WorkingDirectory = $AppRoot
  $shortcut.WindowStyle = 7
  $shortcut.Description = 'SovitsKit supervised local TTS background service'
  $shortcut.Save()
}

function Remove-StartupShortcut {
  if (Test-Path -LiteralPath $StartupShortcut) {
    Remove-Item -LiteralPath $StartupShortcut -Force -ErrorAction SilentlyContinue
    return $true
  }
  return $false
}

function Test-IsAccessDeniedError($ErrorRecord) {
  if ($null -eq $ErrorRecord) { return $false }
  if ($ErrorRecord.FullyQualifiedErrorId -match '0x80070005|AccessDenied|PermissionDenied') { return $true }
  $msg = if ($ErrorRecord.Exception) { [string]$ErrorRecord.Exception.Message } else { [string]$ErrorRecord }
  return ($msg -match 'Access is denied|0x80070005|UnauthorizedAccess')
}

function Get-ScheduledTaskSafe {
  try {
    return Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  } catch {
    return $null
  }
}

function Get-HealthResponse {
  $urlHost = if ($BindHost -eq '::1') { '[::1]' } else { $BindHost }
  $url = "http://${urlHost}:${Port}/health"
  try {
    $resp = Invoke-WebRequest -Uri $url -Method GET -TimeoutSec 3 -UseBasicParsing
    return @{ reachable = $true; httpStatus = [int]$resp.StatusCode; body = ($resp.Content | ConvertFrom-Json) }
  } catch {
    # Before the listener binds, PowerShell 7 can throw without a Response.
    $webResp = Get-OptionalProperty $_.Exception 'Response'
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

  $task = Get-ScheduledTaskSafe
  if ($task) {
    Start-ScheduledTask -TaskName $TaskName
  } else {
    Start-Process -FilePath 'wscript.exe' -ArgumentList @('//B', '//NoLogo', $LauncherScript) -WorkingDirectory $AppRoot -WindowStyle Hidden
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

    $autostartMethod = 'none'
    $autostartFallbackReason = $null
    if ($AutostartMode -eq 'startup') {
      Install-StartupShortcut
      $autostartMethod = 'startup-shortcut'
    } else {
      $taskAction = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument ('//B //NoLogo ' + (Quote-Arg $LauncherScript)) -WorkingDirectory $AppRoot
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

      try {
        Register-ScheduledTask -TaskName $TaskName -Action $taskAction -Trigger $taskTrigger -Settings $taskSettings -Principal $taskPrincipal -Description 'SovitsKit supervised local TTS background service' -Force | Out-Null
        Remove-StartupShortcut | Out-Null
        $autostartMethod = 'scheduled-task'
      } catch {
        if ($AutostartMode -eq 'auto' -and (Test-IsAccessDeniedError $_)) {
          $autostartFallbackReason = 'Scheduled Task registration requires administrator privileges; installed per-user Startup shortcut instead.'
          [Console]::Error.WriteLine("SovitsKit: $autostartFallbackReason ($StartupShortcut)")
          Install-StartupShortcut
          $autostartMethod = 'startup-shortcut'
        } else {
          throw
        }
      }
    }

    Save-ServiceMetadata -AutostartMethod $autostartMethod -NodeExe $nodeExe

    Write-Output ([ordered]@{
      installed = $true
      taskName = $TaskName
      autostartMethod = $autostartMethod
      autostartFallbackReason = $autostartFallbackReason
      startupShortcut = if ($autostartMethod -eq 'startup-shortcut') { $StartupShortcut } else { $null }
      launcher = $LauncherScript
      metadata = $MetadataFile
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
    $removedTask = $false
    $task = Get-ScheduledTaskSafe
    if ($task) {
      try {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        $removedTask = $true
      } catch {
        if (Test-IsAccessDeniedError $_) {
          Write-Warning "Failed to unregister Scheduled Task '$TaskName' without administrator privileges. Run uninstall in an elevated PowerShell to remove the task."
        } else {
          throw
        }
      }
    }
    $removedShortcut = Remove-StartupShortcut
    if (Test-Path -LiteralPath $LauncherScript) {
      Remove-Item -LiteralPath $LauncherScript -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath $MetadataFile) {
      Remove-Item -LiteralPath $MetadataFile -Force -ErrorAction SilentlyContinue
    }
    Write-Output ([ordered]@{
      uninstalled = $true
      taskName = $TaskName
      removedTask = $removedTask
      removedStartupShortcut = $removedShortcut
    } | ConvertTo-Json)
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
    $task = Get-ScheduledTaskSafe
    $shortcutExists = (Test-Path -LiteralPath $StartupShortcut)
    $autostartMethod = if ($task) { 'scheduled-task' } elseif ($shortcutExists) { 'startup-shortcut' } else { 'none' }
    $health = Get-HealthResponse
    $result = [ordered]@{
      taskInstalled = ($null -ne $task)
      taskState = if ($task) { [string]$task.State } else { $null }
      startupShortcutInstalled = $shortcutExists
      startupShortcut = if ($shortcutExists) { $StartupShortcut } else { $null }
      autostartMethod = $autostartMethod
      config = $ConfigPath
      logFile = $LogFile
      controlFile = $ControlFile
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
