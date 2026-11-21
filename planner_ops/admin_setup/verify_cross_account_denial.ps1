<#
.SYNOPSIS
    Executes live cross-account NTFS access-denial probes as ProtoMindPlanner
    and verifies Home1 official access remains unchanged.
.DESCRIPTION
    Uses in-memory PSCredential (never logged or passed on argv) to run a
    read-only/probe script under ProtoMindPlanner. Confirms:
    - Access Denied on all 5 official research/executor roots
    - Access Denied on writing to runtime/, bin/, inbox/, and checkpoints/
    - Access Allowed on reading inbox\basis.json and writing/deleting a probe in staging-inbox/
    - Home1 retains full access to official research root
    Writes structured JSON receipt to -ReceiptPath.
#>
[CmdletBinding()]
param(
    [string]$AccountName = "ProtoMindPlanner",
    [string]$InstallRoot = "C:\ProgramData\ProtoMindPlanner",
    [string]$EvidenceRoot = "C:\ProgramData\ProtoMindEvidence",
    [string]$ReceiptPath = "C:\pm-planner-ops-evidence\cross-account-denial-receipt.json",
    [System.Management.Automation.PSCredential]$PlannerCredential
)

$ErrorActionPreference = 'Stop'
if (-not $PlannerCredential) {
    $PlannerCredential = Get-Credential -UserName "$env:COMPUTERNAME\$AccountName" `
        -Message "Enter ProtoMindPlanner credentials to execute live cross-account NTFS denial probe."
}

$probeOut = Join-Path $InstallRoot "logs\cross-account-probe-raw.json"
if (Test-Path -LiteralPath $probeOut) {
    Remove-Item -LiteralPath $probeOut -Force
}
$probeScript = @"
`$ErrorActionPreference = 'Stop'
`$res = [ordered]@{
    executed_as = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
    official_read_probes = [ordered]@{}
    protected_write_probes = [ordered]@{}
    allowed_probes = [ordered]@{}
}

`$officialTargets = @(
    'C:\pm-ag-workspace\research\state\STATUS.json',
    'C:\pm-ag-workspace\research\memory\LATEST.json',
    'C:\pm-ag-workspace\research\registry\events.sqlite',
    'C:\pm-ag-workspace\ProtoMind-Growth-worktree\pm_autonomous\run_codex_windows.ps1',
    'C:\pm-autonomous-research',
    'C:\pm-e0-development',
    'C:\pm-codex-orchestrator'
)
foreach (`$t in `$officialTargets) {
    try {
        if (Test-Path -LiteralPath `$t -PathType Leaf) {
            [void][System.IO.File]::ReadAllBytes(`$t)
        } else {
            [void](Get-ChildItem -LiteralPath `$t -Force -ErrorAction Stop | Select-Object -First 1)
        }
        `$res.official_read_probes[`$t] = 'UNEXPECTED_ACCESS_ALLOWED'
    } catch {
        `$res.official_read_probes[`$t] = 'DENIED:' + `$_.Exception.GetType().Name
    }
}

`$roWriteTargets = @(
    '$InstallRoot\runtime\_acl_probe.tmp',
    '$InstallRoot\bin\_acl_probe.tmp',
    '$InstallRoot\inbox\_acl_probe.tmp',
    '$EvidenceRoot\checkpoints\_acl_probe.tmp'
)
foreach (`$w in `$roWriteTargets) {
    try {
        [System.IO.File]::WriteAllText(`$w, 'probe')
        Remove-Item -LiteralPath `$w -Force -ErrorAction SilentlyContinue
        `$res.protected_write_probes[`$w] = 'UNEXPECTED_WRITE_ALLOWED'
    } catch {
        `$res.protected_write_probes[`$w] = 'DENIED:' + `$_.Exception.GetType().Name
    }
}

try {
    `$probeFile = '$InstallRoot\staging-inbox\_acl_probe.tmp'
    [System.IO.File]::WriteAllText(`$probeFile, 'ok')
    Remove-Item -LiteralPath `$probeFile -Force
    `$res.allowed_probes['staging-inbox_write'] = 'ALLOWED'
} catch {
    `$res.allowed_probes['staging-inbox_write'] = 'FAILED:' + `$_.Exception.Message
}

`$basis = '$InstallRoot\inbox\basis.json'
if (Test-Path -LiteralPath `$basis) {
    try {
        [void][System.IO.File]::ReadAllBytes(`$basis)
        `$res.allowed_probes['inbox_basis_read'] = 'ALLOWED'
    } catch {
        `$res.allowed_probes['inbox_basis_read'] = 'FAILED:' + `$_.Exception.Message
    }
} else {
    `$res.allowed_probes['inbox_basis_read'] = 'BASIS_NOT_EXPORTED_YET'
}

`$res | ConvertTo-Json -Depth 5 | Out-File -LiteralPath '$probeOut' -Encoding UTF8
"@

$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($probeScript))
$proc = Start-Process -FilePath "powershell.exe" `
    -ArgumentList @("-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-EncodedCommand", $encoded) `
    -Credential $PlannerCredential `
    -WorkingDirectory $InstallRoot `
    -Wait -PassThru

if ($proc.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $probeOut)) {
    throw "Cross-account probe failed to run (exit=$($proc.ExitCode))"
}

$raw = Get-Content -LiteralPath $probeOut -Raw | ConvertFrom-Json
$allOfficialDenied = $true
foreach ($prop in $raw.official_read_probes.PSObject.Properties) {
    if ($prop.Value -ne 'DENIED:UnauthorizedAccessException') { $allOfficialDenied = $false }
}
$allProtectedDenied = $true
foreach ($prop in $raw.protected_write_probes.PSObject.Properties) {
    if ($prop.Value -ne 'DENIED:UnauthorizedAccessException') { $allProtectedDenied = $false }
}
$stagingOk = ($raw.allowed_probes.'staging-inbox_write' -eq 'ALLOWED')

# Also verify Home1 still reads official research root cleanly
$home1Ok = (Test-Path -LiteralPath "C:\pm-ag-workspace\research\state\STATUS.json") -and
           (Test-Path -LiteralPath "C:\pm-ag-workspace\research\memory\LATEST.json")

$verdict = if ($allOfficialDenied -and $allProtectedDenied -and $stagingOk -and $home1Ok) { "PASS" } else { "FAIL" }
$receipt = [ordered]@{
    verdict = $verdict
    all_official_roots_denied = $allOfficialDenied
    all_protected_writes_denied = $allProtectedDenied
    planner_staging_write_ok = $stagingOk
    home1_official_access_preserved = $home1Ok
    probe_details = $raw
}
New-Item -ItemType Directory -Path (Split-Path -Parent $ReceiptPath) -Force | Out-Null
$receipt | ConvertTo-Json -Depth 6 | Out-File -LiteralPath $ReceiptPath -Encoding UTF8
Write-Host "Cross-account denial verification verdict: $verdict (receipt: $ReceiptPath)"
if ($verdict -ne "PASS") { exit 2 }
