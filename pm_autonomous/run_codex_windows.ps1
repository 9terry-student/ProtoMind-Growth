param([string]$E0DevelopmentRoot, [switch]$E0Phase3, [switch]$E0Review, [switch]$E0Preserve, [switch]$LegacyE0Only)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$researchRoot = 'C:\pm-ag-workspace\research'
$driverPath = Join-Path $researchRoot 'state\CODEX_DRIVER_STATUS.json'
$statusPath = Join-Path $researchRoot 'state\STATUS.json'
if ($LegacyE0Only -and (Test-Path -LiteralPath $driverPath) -and (Test-Path -LiteralPath $statusPath)) {
    $driver = Get-Content -LiteralPath $driverPath -Raw | ConvertFrom-Json
    $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    $pending = $status.pending_slot
    if ($driver.status -eq 'CODEX_RESPONSE_INVALID' -and $pending -and
        $driver.pending_slot.slot_id -eq $pending.slot_id -and $pending.slot_id -match '^[a-f0-9]{32}$') {
        $run = Join-Path $researchRoot ('slots\' + $pending.slot_id + '\CODEX_CLI')
        if (-not (Get-ChildItem -Path "$run\attempt-*\RESPONSE_REPAIR_AUTHORIZATION.json" -File -ErrorAction SilentlyContinue)) {
            exit 0
        }
    }
}

$python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'ProtoMind Python 3.13 executable is unavailable'
}
$package = Get-AppxPackage -Name OpenAI.Codex | Select-Object -First 1
if ($package) {
    $resources = Join-Path $package.InstallLocation 'app\resources'
    if (Test-Path -LiteralPath (Join-Path $resources 'codex.exe')) {
        $env:Path = "$resources;$env:Path"
    }
}
Get-Command codex.exe -ErrorAction Stop | Out-Null
$env:GIT_TERMINAL_PROMPT = '0'
$env:PYTHONUTF8 = '1'
$logDir = Join-Path $researchRoot 'logs\codex-scheduled'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ((Get-Date -Format 'yyyy-MM-dd') + '.log')
Set-Location -LiteralPath $repo

# Call the worker synchronously so Task Scheduler tracks its lifetime and exit code.
# cmd.exe redirects native bytes without PowerShell converting stderr into exceptions.
$devArgs = ''
if ($LegacyE0Only) {
    if ($E0DevelopmentRoot) {
        if ($E0DevelopmentRoot -notmatch '^[A-Za-z]:\\[a-zA-Z0-9_\\-]+$') {
            throw 'Invalid E0 development directory'
        }
        $devArgs = ' --e0-development-root "' + $E0DevelopmentRoot + '"'
    }
    if ($E0Phase3) {
        $devArgs += ' --e0-phase3'
    }
    if ($E0Review) {
        $devArgs += ' --e0-review'
    }
    if ($E0Preserve) {
        $devArgs += ' --e0-publication'
    }
} else {
    # ContraMamba-style continuous isolated-CPU autonomous research under existing grant.
    # Official held E0 (ag-1acbffce20092ea8) and Cycle 15 remain untouched.
    $devArgs = ' --continuous-cpu-research'
}
$command = '""{0}" -B -u -m pm_autonomous.codex_orchestrator --continuous{2} >> "{1}" 2>&1"' -f $python, $log, $devArgs
& $env:ComSpec /d /s /c $command
exit $LASTEXITCODE
