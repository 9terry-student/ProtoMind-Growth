param(
    [Parameter(Mandatory = $true)]
    [string]$PlannerRoot,

    [Parameter(Mandatory = $true)]
    [string]$CheckpointPath,

    [Parameter(Mandatory = $true)]
    [string]$EvidenceLogDir,

    [ValidateSet("verify", "write-checkpoint")]
    [string]$Action = "write-checkpoint",

    [string]$PythonExe = ""
)

$ErrorActionPreference = 'Stop'

function Assert-NoReparsePoint([string]$PathToCheck) {
    if (Test-Path -LiteralPath $PathToCheck) {
        $item = Get-Item -LiteralPath $PathToCheck -Force
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Reparse point / symlink rejected: $PathToCheck"
        }
    }
}

$resolvedPlanner = [System.IO.Path]::GetFullPath($PlannerRoot).TrimEnd('\')
$resolvedCp = [System.IO.Path]::GetFullPath($CheckpointPath)
$resolvedLogs = [System.IO.Path]::GetFullPath($EvidenceLogDir).TrimEnd('\')

$forbidden = @(
    'C:\pm-ag-workspace\research',
    'C:\pm-ag-workspace\ProtoMind-Growth-worktree',
    'C:\pm-autonomous-research',
    'C:\pm-e0-development',
    'C:\pm-codex-orchestrator'
)
foreach ($f in $forbidden) {
    $normF = [System.IO.Path]::GetFullPath($f).TrimEnd('\')
    foreach ($t in @($resolvedCp, $resolvedLogs)) {
        if ($t.Equals($normF, [System.StringComparison]::OrdinalIgnoreCase) -or
            $t.StartsWith($normF + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Evidence output path overlaps forbidden official root: $normF"
        }
    }
}

Assert-NoReparsePoint $resolvedPlanner
Assert-NoReparsePoint (Split-Path -Parent $resolvedCp)
Assert-NoReparsePoint $resolvedLogs
New-Item -ItemType Directory -Path $resolvedLogs -Force | Out-Null
Assert-NoReparsePoint $resolvedLogs

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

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

$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = $repoRoot

$logFile = Join-Path $resolvedLogs ((Get-Date -Format 'yyyy-MM-dd') + '.log')
Assert-NoReparsePoint $logFile

$ts = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
Add-Content -LiteralPath $logFile -Value "[$ts] START evidence action=$Action planner_root=$resolvedPlanner checkpoint=$resolvedCp" -Encoding UTF8

$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$output = & $python -B -u -m planner_ops.custody --planner-root $resolvedPlanner --checkpoint $resolvedCp --action $Action 2>&1
$exitCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap

foreach ($line in $output) {
    Add-Content -LiteralPath $logFile -Value "$line" -Encoding UTF8
}
$endTs = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
Add-Content -LiteralPath $logFile -Value "[$endTs] END exit_code=$exitCode" -Encoding UTF8

exit $exitCode
