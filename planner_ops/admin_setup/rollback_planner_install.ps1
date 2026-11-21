#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Safely rolls back ProtoMind Planner administrator installation without touching
    Home1's official research permissions or the official scheduled task.
.DESCRIPTION
    1. Unregisters \ProtoMind Autonomous Planner and \ProtoMind Evidence Checkpoint (if present).
       NEVER modifies \ProtoMind Codex Autonomous Research.
    2. Removes ONLY ProtoMindPlanner's explicit Deny ACEs from the 5 official roots
       using `icacls <root> /remove:d ProtoMindPlanner` and verifies exact SDDL restoration
       against the pre-install backup snapshot.
    3. Restores Local Security Policy USER_RIGHTS from secpol_before.cfg (if -BackupDir provided).
    4. Optionally removes local accounts and/or C:\ProgramData\ProtoMindPlanner & ProtoMindEvidence.
    Supports -WhatIf for safe dry-run verification.
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param(
    [string]$AccountName = "ProtoMindPlanner",
    [string]$EvidenceAccountName = "ProtoMindEvidence",
    [string]$InstallRoot = "C:\ProgramData\ProtoMindPlanner",
    [string]$EvidenceRoot = "C:\ProgramData\ProtoMindEvidence",
    [string]$BackupDir = "",
    [switch]$RemoveDirectories,
    [switch]$RemoveAccounts
)

$ErrorActionPreference = 'Stop'
$policy = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'acl_policy.json') -Raw | ConvertFrom-Json

Write-Host "=== ProtoMind Planner Rollback ==="

# 1. Unregister ONLY Planner & Evidence tasks (never official task!)
foreach ($tn in @("ProtoMind Autonomous Planner", "ProtoMind Evidence Checkpoint")) {
    $t = Get-ScheduledTask -TaskName $tn -ErrorAction SilentlyContinue
    if ($t -and $PSCmdlet.ShouldProcess("ScheduledTask:\$tn", "Unregister task")) {
        Unregister-ScheduledTask -TaskName $tn -Confirm:$false
    }
}

# 2. Remove ONLY ProtoMindPlanner Deny ACEs on official roots (preserving Home1 ACLs!)
$sddlSnapshot = $null
if ($BackupDir -and (Test-Path -LiteralPath (Join-Path $BackupDir "sddl_snapshot.json"))) {
    $sddlSnapshot = Get-Content -LiteralPath (Join-Path $BackupDir "sddl_snapshot.json") -Raw | ConvertFrom-Json
}

foreach ($officialRoot in $policy.deny_official_roots) {
    if (Test-Path -LiteralPath $officialRoot) {
        if ($PSCmdlet.ShouldProcess($officialRoot, "Remove explicit Deny ACE for $AccountName only")) {
            & icacls.exe $officialRoot /remove:d $AccountName | Out-Null
            if ($LASTEXITCODE -ne 0) {
                throw "icacls /remove:d failed on $officialRoot (exit=$LASTEXITCODE)"
            }
            if ($sddlSnapshot -and $sddlSnapshot.PSObject.Properties[$officialRoot]) {
                $expectedSddl = $sddlSnapshot.$officialRoot.sddl
                $actualSddl = (Get-Acl -LiteralPath $officialRoot).Sddl
                if ($expectedSddl -and ($actualSddl -ne $expectedSddl)) {
                    Write-Warning "SDDL diff on $officialRoot after /remove:d — inspect backup at $BackupDir"
                }
            }
        }
    }
}

# 3. Restore USER_RIGHTS from pre-install backup if supplied
if ($BackupDir -and (Test-Path -LiteralPath (Join-Path $BackupDir "secpol_before.cfg"))) {
    if ($PSCmdlet.ShouldProcess("LocalSecurityPolicy:USER_RIGHTS", "Restore secpol_before.cfg")) {
        $sdb = Join-Path $env:TEMP ("pm-rollback-secpol-" + [guid]::NewGuid().ToString("N") + ".sdb")
        try {
            & secedit.exe /configure /db $sdb /cfg (Join-Path $BackupDir "secpol_before.cfg") /areas USER_RIGHTS /quiet | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "secedit restore failed (exit=$LASTEXITCODE)" }
        } finally {
            Remove-Item -LiteralPath $sdb -Force -ErrorAction SilentlyContinue
        }
    }
}

# 4. Optional directory cleanup
if ($RemoveDirectories) {
    foreach ($d in @($InstallRoot, $EvidenceRoot)) {
        if ((Test-Path -LiteralPath $d) -and $PSCmdlet.ShouldProcess($d, "Remove installed directory")) {
            Remove-Item -LiteralPath $d -Recurse -Force
        }
    }
}

# 5. Optional account removal (or disable by default)
foreach ($acct in @($AccountName, $EvidenceAccountName)) {
    $u = Get-LocalUser -Name $acct -ErrorAction SilentlyContinue
    if ($u) {
        if ($RemoveAccounts) {
            if ($PSCmdlet.ShouldProcess("LocalUser:$acct", "Remove local user account")) {
                Remove-LocalUser -Name $acct
            }
        } else {
            if ($PSCmdlet.ShouldProcess("LocalUser:$acct", "Disable local user account")) {
                Disable-LocalUser -Name $acct
            }
        }
    }
}

# 6. Verify official scheduled task is still intact
$officialTask = Get-ScheduledTask -TaskName "ProtoMind Codex Autonomous Research" -ErrorAction SilentlyContinue
if (-not $officialTask) {
    throw "CRITICAL: Official scheduled task 'ProtoMind Codex Autonomous Research' is missing!"
}
if ($BackupDir -and (Test-Path -LiteralPath (Join-Path $BackupDir "official_task_before.xml"))) {
    $beforeXml = Get-Content -LiteralPath (Join-Path $BackupDir "official_task_before.xml") -Raw
    $afterXml = Export-ScheduledTask -TaskName "ProtoMind Codex Autonomous Research"
    if ($beforeXml.Trim() -ne $afterXml.Trim()) {
        throw "CRITICAL: Official scheduled task XML changed!"
    }
}
Write-Host "Rollback verified: Official scheduled task intact, ProtoMindPlanner Deny ACEs removed."
