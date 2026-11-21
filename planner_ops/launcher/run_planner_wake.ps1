param(
    [Parameter(Mandatory = $true)]
    [string]$PlannerRoot,

    [string]$ExternalCheckpoint = "",
    [ValidateSet("reconcile-only", "read-write")]
    [string]$CheckpointMode = "reconcile-only",
    [ValidateSet("wake", "status", "stop", "export")]
    [string]$Action = "wake",
    [switch]$RefreshBasis,
    [switch]$IncludeArchiveSummary,
    [int]$MaxCallsPerWake = 2,
    [int]$MaxCallsPerDay = 8,
    [int]$MaxTotalCalls = 40,
    [int]$MaxTotalTokensPerDay = 250000,
    [string]$PythonExe = "",
    [string]$CodexPath = ""
)

$ErrorActionPreference = 'Stop'

# Validate PlannerRoot path syntax and explicitly forbid official research/executor roots.
if ($PlannerRoot -notmatch '^[A-Za-z]:\\[A-Za-z0-9_\\.\-]+$') {
    throw "Invalid PlannerRoot path format: $PlannerRoot"
}
$resolvedRoot = [System.IO.Path]::GetFullPath($PlannerRoot).TrimEnd('\')
$forbidden = @(
    'C:\pm-ag-workspace\research',
    'C:\pm-ag-workspace\ProtoMind-Growth-worktree',
    'C:\pm-autonomous-research',
    'C:\pm-e0-development',
    'C:\pm-codex-orchestrator'
)
foreach ($f in $forbidden) {
    $normF = [System.IO.Path]::GetFullPath($f).TrimEnd('\')
    if ($resolvedRoot.Equals($normF, [System.StringComparison]::OrdinalIgnoreCase) -or
        $resolvedRoot.StartsWith($normF + '\', [System.StringComparison]::OrdinalIgnoreCase) -or
        $normF.StartsWith($resolvedRoot + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "PlannerRoot overlaps forbidden official root: $normF"
    }
}

function Assert-NoReparsePoint([string]$PathToCheck) {
    if (Test-Path -LiteralPath $PathToCheck) {
        $item = Get-Item -LiteralPath $PathToCheck -Force
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Reparse point / symlink rejected: $PathToCheck"
        }
    }
}

Assert-NoReparsePoint $resolvedRoot

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

# Resolve Python: explicit parameter -> machine-wide Program Files -> per-user LocalAppData -> PATH
$python = ""
$pythonCandidates = @()
if ($PythonExe) { $pythonCandidates += $PythonExe }
$pythonCandidates += @(
    'C:\Program Files\Python313\python.exe',
    (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe')
)
foreach ($cand in $pythonCandidates) {
    if ($cand -and (Test-Path -LiteralPath $cand)) {
        $python = $cand
        break
    }
}
if (-not $python) {
    $pyCmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pyCmd) { $python = $pyCmd.Source } else { throw 'Python 3.13 executable not found' }
}

# Resolve Codex: explicit parameter -> machine-wide pinned path -> AppxPackage
$resolvedCodex = ""
if ($CodexPath -and (Test-Path -LiteralPath $CodexPath)) {
    $resolvedCodex = $CodexPath
} else {
    $machineCodex = 'C:\ProgramData\ProtoMindPlanner\bin\codex.exe'
    if (Test-Path -LiteralPath $machineCodex) {
        $resolvedCodex = $machineCodex
    } else {
        $package = Get-AppxPackage -Name OpenAI.Codex -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($package) {
            $candidate = Join-Path $package.InstallLocation 'app\resources\codex.exe'
            if (Test-Path -LiteralPath $candidate) {
                $resolvedCodex = $candidate
            }
        }
    }
}

$env:GIT_TERMINAL_PROMPT = '0'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = $repoRoot

$logDir = Join-Path $resolvedRoot 'logs'
Assert-NoReparsePoint $logDir
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
Assert-NoReparsePoint $logDir
$logFile = Join-Path $logDir ((Get-Date -Format 'yyyy-MM-dd') + '.log')
Assert-NoReparsePoint $logFile

$pyArgs = @(
    '-B', '-u', '-m', 'planner_ops.orchestrator',
    '--root', $resolvedRoot,
    '--action', $Action,
    '--checkpoint-mode', $CheckpointMode,
    '--max-calls-per-wake', "$MaxCallsPerWake",
    '--max-calls-per-day', "$MaxCallsPerDay",
    '--max-total-calls', "$MaxTotalCalls",
    '--max-total-tokens-per-day', "$MaxTotalTokensPerDay"
)
if ($ExternalCheckpoint) {
    $pyArgs += @('--external-checkpoint', $ExternalCheckpoint)
}
if ($resolvedCodex) {
    $pyArgs += @('--codex-path', $resolvedCodex)
}
if ($RefreshBasis) {
    $pyArgs += '--refresh-basis'
}
if ($IncludeArchiveSummary) {
    $pyArgs += '--include-archive-summary'
}

Set-Location -LiteralPath $resolvedRoot
$timestamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
Add-Content -LiteralPath $logFile -Value "[$timestamp] START action=$Action root=$resolvedRoot checkpoint_mode=$CheckpointMode" -Encoding UTF8

$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$output = & $python @pyArgs 2>&1
$exitCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap

foreach ($line in $output) {
    Add-Content -LiteralPath $logFile -Value "$line" -Encoding UTF8
}
$endTs = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
Add-Content -LiteralPath $logFile -Value "[$endTs] END exit_code=$exitCode" -Encoding UTF8

exit $exitCode
