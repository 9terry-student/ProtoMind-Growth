#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Administrator installation script for ProtoMind Autonomous Planner trust boundary.
.DESCRIPTION
    Creates the dedicated non-admin Windows accounts (ProtoMindPlanner and
    ProtoMindEvidence), installs ONLY runtime operational files under
    C:\ProgramData\ProtoMindPlanner\runtime (excluding tests/ and admin_setup/),
    sets Administrators ownership, applies restrictive NTFS ACLs denying access
    to all official research roots, and creates the separate ProtoMindEvidence
    checkpoint directory.

    MUST ONLY BE EXECUTED WITH EXPLICIT USER APPROVAL AND ADMINISTRATOR ELEVATION.
    Supports -WhatIf for dry-run inspection without modifying system state.
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param(
    [string]$AccountName = "ProtoMindPlanner",
    [string]$EvidenceAccountName = "ProtoMindEvidence",
    [string]$InstallRoot = "C:\ProgramData\ProtoMindPlanner",
    [string]$EvidenceRoot = "C:\ProgramData\ProtoMindEvidence",
    [string]$SourceRepo = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [switch]$RegisterScheduledTask
)

$ErrorActionPreference = 'Stop'
$policyPath = Join-Path $PSScriptRoot 'acl_policy.json'
$policy = Get-Content -LiteralPath $policyPath -Raw | ConvertFrom-Json

function Invoke-CheckedIcacls([string[]]$Arguments) {
    & icacls.exe @Arguments | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "icacls failed (exit=$LASTEXITCODE): icacls $($Arguments -join ' ')"
    }
}

function Ensure-NonAdminLocalAccount([string]$Name, [string]$FullName, [string]$Desc) {
    $existing = Get-LocalUser -Name $Name -ErrorAction SilentlyContinue
    if (-not $existing) {
        if ($PSCmdlet.ShouldProcess("LocalUser:$Name", "Create dedicated non-admin Windows account")) {
            $bytes = New-Object byte[] 24
            [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
            $pwPlain = [Convert]::ToBase64String($bytes) + "aA1!"
            $securePw = ConvertTo-SecureString $pwPlain -AsPlainText -Force
            New-LocalUser -Name $Name -Password $securePw -FullName $FullName `
                -Description $Desc -PasswordNeverExpires -UserMayNotChangePassword | Out-Null
        }
    }
    if ($PSCmdlet.ShouldProcess("LocalGroup:Administrators", "Ensure $Name is not an Administrator")) {
        Remove-LocalGroupMember -Group "Administrators" -Member $Name -ErrorAction SilentlyContinue
    }
}

Write-Host "=== ProtoMind Planner Admin Setup (Planner=$AccountName, Evidence=$EvidenceAccountName) ==="

# 1. Create dedicated non-admin accounts (Planner + separate Evidence recorder)
Ensure-NonAdminLocalAccount -Name $AccountName -FullName "ProtoMind Autonomous Planner" `
    -Desc "Least-privilege dedicated account for ProtoMind Planner (no official research write access)"
Ensure-NonAdminLocalAccount -Name $EvidenceAccountName -FullName "ProtoMind Evidence Recorder" `
    -Desc "Separate least-privilege account owning external Planner checkpoints"

# 2. Create protected directory layouts
$dirs = @(
    $InstallRoot,
    (Join-Path $InstallRoot "runtime"),
    (Join-Path $InstallRoot "inbox"),
    (Join-Path $InstallRoot "staging-inbox"),
    (Join-Path $InstallRoot "state"),
    (Join-Path $InstallRoot "audit"),
    (Join-Path $InstallRoot "role-records"),
    (Join-Path $InstallRoot "logs"),
    $EvidenceRoot,
    (Join-Path $EvidenceRoot "checkpoints")
)
foreach ($d in $dirs) {
    if ($PSCmdlet.ShouldProcess($d, "Create directory")) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

# 3. Install ONLY operational runtime files (explicitly excluding tests/, audit_planner.py, admin_setup/)
$srcPkg = Join-Path $SourceRepo "planner_ops"
$dstPkg = Join-Path $InstallRoot "runtime\planner_ops"
$operationalFiles = @(
    ".gitattributes",
    "__init__.py",
    "runtime_pins.py",
    "windows_job.py",
    "exporter.py",
    "usage_gate.py",
    "custody.py",
    "codex_courier.py",
    "orchestrator.py",
    "upstream_manifest.json",
    "UPSTREAM_OPERATIONS_KO.txt"
)
$operationalDirs = @("runtime", "launcher")

if ($PSCmdlet.ShouldProcess($dstPkg, "Install minimal operational planner_ops runtime files")) {
    if (Test-Path -LiteralPath $dstPkg) { Remove-Item -LiteralPath $dstPkg -Recurse -Force }
    New-Item -ItemType Directory -Path $dstPkg -Force | Out-Null
    foreach ($relFile in $operationalFiles) {
        Copy-Item -LiteralPath (Join-Path $srcPkg $relFile) -Destination (Join-Path $dstPkg $relFile) -Force
    }
    foreach ($relDir in $operationalDirs) {
        Copy-Item -LiteralPath (Join-Path $srcPkg $relDir) -Destination (Join-Path $dstPkg $relDir) -Recurse -Force
    }
}

# 4. Apply explicit DENY ACLs for ProtoMindPlanner on all official roots
foreach ($officialRoot in $policy.deny_official_roots) {
    if (Test-Path -LiteralPath $officialRoot) {
        if ($PSCmdlet.ShouldProcess($officialRoot, "Apply explicit Deny(F) for $AccountName")) {
            Invoke-CheckedIcacls @($officialRoot, "/deny", "${AccountName}:(OI)(CI)(F)")
        }
    }
}

# 5. Enforce Administrators ownership and least-privilege NTFS ACLs on every directory
if ($PSCmdlet.ShouldProcess($InstallRoot, "Set Administrators owner and harden NTFS ACLs")) {
    Invoke-CheckedIcacls @($InstallRoot, "/setowner", "Administrators", "/T", "/C")
    Invoke-CheckedIcacls @($EvidenceRoot, "/setowner", "Administrators", "/T", "/C")

    Invoke-CheckedIcacls @($InstallRoot, "/inheritance:r", "/grant:r",
        "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
        "${AccountName}:(RX)", "${EvidenceAccountName}:(RX)", "Home1:(RX)")

    Invoke-CheckedIcacls @((Join-Path $InstallRoot "runtime"), "/inheritance:r", "/grant:r",
        "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
        "${AccountName}:(OI)(CI)(RX)", "${EvidenceAccountName}:(OI)(CI)(RX)", "Home1:(OI)(CI)(RX)")

    Invoke-CheckedIcacls @((Join-Path $InstallRoot "inbox"), "/inheritance:r", "/grant:r",
        "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
        "${AccountName}:(OI)(CI)(R)", "${EvidenceAccountName}:(OI)(CI)(R)", "Home1:(OI)(CI)(M)")

    foreach ($sub in @("staging-inbox", "state", "audit", "role-records", "logs")) {
        Invoke-CheckedIcacls @((Join-Path $InstallRoot $sub), "/inheritance:r", "/grant:r",
            "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
            "${AccountName}:(OI)(CI)(M)", "${EvidenceAccountName}:(OI)(CI)(R)", "Home1:(OI)(CI)(R)")
    }

    Invoke-CheckedIcacls @($EvidenceRoot, "/inheritance:r", "/grant:r",
        "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
        "${AccountName}:(RX)", "${EvidenceAccountName}:(RX)", "Home1:(RX)")

    Invoke-CheckedIcacls @((Join-Path $EvidenceRoot "checkpoints"), "/inheritance:r", "/grant:r",
        "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
        "${AccountName}:(OI)(CI)(R)", "${EvidenceAccountName}:(OI)(CI)(M)", "Home1:(OI)(CI)(R)")
}

Write-Host "NEXT REQUIRED STEPS BEFORE SCHEDULER ACTIVATION:"
Write-Host "  1. Provision machine-wide Python 3.13 (C:\Program Files\Python313\python.exe) and pinned codex.exe (C:\ProgramData\ProtoMindPlanner\bin\codex.exe)."
Write-Host "  2. Provision WSL Ubuntu distribution and Codex authentication specifically for $AccountName."
Write-Host "  3. Run verify_install_boundary.py and confirm verdict == PASS (including cross-account Deny probe)."
Write-Host "  4. Configure separate checkpoint writer task under $EvidenceAccountName (python -m planner_ops.custody --action write-checkpoint)."
if ($RegisterScheduledTask) {
    Write-Host "Register ProtoMind_Planner_Task.xml only after step 3 reports PASS."
}
