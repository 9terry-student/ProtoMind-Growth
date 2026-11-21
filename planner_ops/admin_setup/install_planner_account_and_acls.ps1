#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Administrator installation script for ProtoMind Autonomous Planner trust boundary.
.DESCRIPTION
    Creates the dedicated non-admin Windows account (ProtoMindPlanner), installs
    immutable Planner runtime files under C:\ProgramData\ProtoMindPlanner\runtime,
    applies restrictive NTFS ACLs denying access to all official research roots,
    and optionally registers the isolated scheduled task after verification.

    MUST ONLY BE EXECUTED WITH EXPLICIT USER APPROVAL AND ADMINISTRATOR ELEVATION.
    Supports -WhatIf for dry-run inspection without modifying system state.
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param(
    [string]$AccountName = "ProtoMindPlanner",
    [string]$InstallRoot = "C:\ProgramData\ProtoMindPlanner",
    [string]$SourceRepo = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [switch]$RegisterScheduledTask
)

$ErrorActionPreference = 'Stop'
$policyPath = Join-Path $PSScriptRoot 'acl_policy.json'
$policy = Get-Content -LiteralPath $policyPath -Raw | ConvertFrom-Json

Write-Host "=== ProtoMind Planner Admin Setup (Account=$AccountName, Root=$InstallRoot) ==="

# 1. Create dedicated non-admin local account if absent
$existingUser = Get-LocalUser -Name $AccountName -ErrorAction SilentlyContinue
if (-not $existingUser) {
    if ($PSCmdlet.ShouldProcess("LocalUser:$AccountName", "Create dedicated non-admin Windows account")) {
        $bytes = New-Object byte[] 24
        [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
        $pwPlain = [Convert]::ToBase64String($bytes) + "aA1!"
        $securePw = ConvertTo-SecureString $pwPlain -AsPlainText -Force
        New-LocalUser -Name $AccountName -Password $securePw -FullName "ProtoMind Autonomous Planner" `
            -Description "Least-privilege dedicated account for ProtoMind Planner (no official research write access)" `
            -PasswordNeverExpires -UserMayNotChangePassword | Out-Null
        # Ensure account is NOT in Administrators
        Remove-LocalGroupMember -Group "Administrators" -Member $AccountName -ErrorAction SilentlyContinue
    }
}

# 2. Create protected directory layout
$dirs = @(
    $InstallRoot,
    (Join-Path $InstallRoot "runtime"),
    (Join-Path $InstallRoot "inbox"),
    (Join-Path $InstallRoot "state"),
    (Join-Path $InstallRoot "audit"),
    (Join-Path $InstallRoot "role-records"),
    (Join-Path $InstallRoot "logs")
)
foreach ($d in $dirs) {
    if ($PSCmdlet.ShouldProcess($d, "Create directory")) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

# 3. Copy verified planner_ops runtime files into read-only runtime dir
$srcPkg = Join-Path $SourceRepo "planner_ops"
$dstPkg = Join-Path $InstallRoot "runtime\planner_ops"
if ($PSCmdlet.ShouldProcess($dstPkg, "Install verified planner_ops package")) {
    if (Test-Path -LiteralPath $dstPkg) { Remove-Item -LiteralPath $dstPkg -Recurse -Force }
    Copy-Item -LiteralPath $srcPkg -Destination $dstPkg -Recurse -Force
}

# 4. Apply explicit DENY ACLs for ProtoMindPlanner on all official roots
foreach ($officialRoot in $policy.deny_official_roots) {
    if (Test-Path -LiteralPath $officialRoot) {
        if ($PSCmdlet.ShouldProcess($officialRoot, "Apply explicit Deny(F) for $AccountName")) {
            & icacls.exe $officialRoot /deny "${AccountName}:(OI)(CI)(F)" | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "icacls deny failed on $officialRoot" }
        }
    }
}

# 5. Apply least-privilege NTFS ACLs on Planner install directories
if ($PSCmdlet.ShouldProcess($InstallRoot, "Harden NTFS ACLs on Planner directories")) {
    & icacls.exe (Join-Path $InstallRoot "runtime") /inheritance:r `
        /grant:r "Administrators:(OI)(CI)(F)" "SYSTEM:(OI)(CI)(F)" "${AccountName}:(OI)(CI)(RX)" "Home1:(OI)(CI)(RX)" | Out-Null
    & icacls.exe (Join-Path $InstallRoot "inbox") /inheritance:r `
        /grant:r "Administrators:(OI)(CI)(F)" "SYSTEM:(OI)(CI)(F)" "${AccountName}:(OI)(CI)(R)" "Home1:(OI)(CI)(M)" | Out-Null
    foreach ($sub in @("state", "audit", "role-records", "logs")) {
        & icacls.exe (Join-Path $InstallRoot $sub) /inheritance:r `
            /grant:r "Administrators:(OI)(CI)(F)" "SYSTEM:(OI)(CI)(F)" "${AccountName}:(OI)(CI)(M)" "Home1:(OI)(CI)(R)" | Out-Null
    }
}

Write-Host "NOTE: Configure dedicated Codex auth/WSL distribution for $AccountName and run verify_install_boundary.py before enabling scheduled execution."
if ($RegisterScheduledTask) {
    Write-Host "Use Register-ScheduledTask with ProtoMind_Planner_Task.xml after verify_install_boundary.py reports PASS."
}
