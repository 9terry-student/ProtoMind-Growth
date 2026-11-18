$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$researchRoot = 'C:\pm-ag-workspace\research'
if (Test-Path -LiteralPath "$researchRoot\state\STOP_REQUEST.json") { exit 0 }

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
$command = '""{0}" -B -u -m pm_autonomous.codex_orchestrator --continuous >> "{1}" 2>&1"' -f $python, $log
& $env:ComSpec /d /s /c $command
exit $LASTEXITCODE
