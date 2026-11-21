<#
.SYNOPSIS
    Launches an interactive least-privilege session as ProtoMindPlanner (via
    CreateProcessWithLogonW / PSCredential — ZERO plaintext password on command line
    or logs) to initialize ProtoMindPlanner's own WSL Ubuntu distro and Codex login.
.DESCRIPTION
    Run by the operator AFTER install_planner_account_and_acls.ps1 succeeds.
    Does NOT require Administrator privileges to run; prompts interactively via
    Get-Credential in memory.
#>
[CmdletBinding()]
param(
    [string]$AccountName = "ProtoMindPlanner",
    [string]$InstallRoot = "C:\ProgramData\ProtoMindPlanner",
    [string]$SourceRepo = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [System.Management.Automation.PSCredential]$PlannerCredential
)

$ErrorActionPreference = 'Stop'
if (-not $PlannerCredential) {
    $PlannerCredential = Get-Credential -UserName "$env:COMPUTERNAME\$AccountName" `
        -Message "Enter ProtoMindPlanner credentials to open isolated WSL/Codex bootstrap shell (never logged)."
}

$banner = @"
====================================================================
 ProtoMindPlanner Isolated Bootstrap Shell (User: $AccountName)
====================================================================
Run the following two steps interactively inside this window:

  1) Provision isolated WSL2 Ubuntu 26.04 distro for ProtoMindPlanner:
       wsl.exe --install -d Ubuntu --no-launch
       # (or wsl.exe --import Ubuntu C:\Users\$AccountName\wsl-ubuntu <clean-ubuntu-26.04-rootfs.tar> --version 2)
       # Inside Ubuntu, install exact pinned packages:
       #   bubblewrap=0.11.1-1 libseccomp2=2.6.0-2ubuntu5 python3.14=3.14.4-1 util-linux=2.41.3-3ubuntu2 rust-coreutils=0.8.0-0ubuntu3
       # Verify all 5 WSL binary hashes (ZERO pin bypass):
       "C:\Program Files\Python313\python.exe" "$SourceRepo\planner_ops\admin_setup\verify_runtime_dependencies.py" --machine-wide

  2) Complete isolated Codex CLI login under ProtoMindPlanner profile:
       "$InstallRoot\bin\codex.exe" login
       "$InstallRoot\bin\codex.exe" login status

  3) Close this window when both checks succeed.
====================================================================
"@

$initCmd = "Write-Host @'`n$banner`n'@; Set-Location '$InstallRoot'"
Start-Process -FilePath "powershell.exe" `
    -ArgumentList @("-NoExit", "-NoProfile", "-Command", $initCmd) `
    -Credential $PlannerCredential `
    -WorkingDirectory $InstallRoot
