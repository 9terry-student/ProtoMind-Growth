#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Captures a complete pre-installation backup of official NTFS ACLs, SDDLs,
    Local Security Policy user rights, and the official scheduled task XML.
.DESCRIPTION
    Read-only on official research roots and scheduled tasks. Writes backup files
    exclusively under C:\ProgramData\ProtoMindBackup\pre-install-<timestamp>\.
    MUST be run BEFORE install_planner_account_and_acls.ps1 modifies any ACL or policy.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$BackupRoot = "C:\ProgramData\ProtoMindBackup",
    [string]$PolicyPath = (Join-Path $PSScriptRoot "acl_policy.json")
)

$ErrorActionPreference = 'Stop'
$policy = Get-Content -LiteralPath $PolicyPath -Raw | ConvertFrom-Json

$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmssZ")
$dest = Join-Path $BackupRoot "pre-install-$stamp"

if ($PSCmdlet.ShouldProcess($dest, "Create pre-installation ACL, security policy, and task backup")) {
    New-Item -ItemType Directory -Path $dest -Force | Out-Null

    # 1. Backup top-level NTFS ACLs & exact SDDLs of all official roots (no modification)
    $sddlMap = [ordered]@{}
    $idx = 0
    foreach ($root in $policy.deny_official_roots) {
        $idx++
        if (Test-Path -LiteralPath $root) {
            $safeName = "official-root-$idx.acl"
            $aclFile = Join-Path $dest $safeName
            & icacls.exe $root /save $aclFile /C | Out-Null
            if ($LASTEXITCODE -ne 0) {
                throw "icacls /save failed on $root (exit=$LASTEXITCODE)"
            }
            $aclObj = Get-Acl -LiteralPath $root
            $sddlMap[$root] = @{
                acl_file = $safeName
                owner = $aclObj.Owner
                sddl = $aclObj.Sddl
            }
        } else {
            $sddlMap[$root] = @{ exists = $false }
        }
    }
    $sddlJsonPath = Join-Path $dest "sddl_snapshot.json"
    $sddlMap | ConvertTo-Json -Depth 4 | Out-File -LiteralPath $sddlJsonPath -Encoding UTF8

    # 2. Backup Local Security Policy (including SeBatchLogonRight)
    $secpolPath = Join-Path $dest "secpol_before.cfg"
    & secedit.exe /export /cfg $secpolPath | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "secedit /export failed (exit=$LASTEXITCODE)"
    }

    # 3. Backup existing official scheduled task XML (read-only)
    $officialTaskName = $policy.official_task_name.TrimStart('\')
    $officialTask = Get-ScheduledTask -TaskName $officialTaskName -ErrorAction SilentlyContinue
    if ($officialTask) {
        $taskXmlPath = Join-Path $dest "official_task_before.xml"
        Export-ScheduledTask -TaskName $officialTaskName | Out-File -LiteralPath $taskXmlPath -Encoding Unicode
    }

    # 4. Record Home1 baseline access check on official research root
    $home1Check = @{
        timestamp_utc = (Get-Date).ToUniversalTime().ToString("o")
        research_status_exists = (Test-Path -LiteralPath "C:\pm-ag-workspace\research\state\STATUS.json")
        research_memory_exists = (Test-Path -LiteralPath "C:\pm-ag-workspace\research\memory\LATEST.json")
        worktree_script_exists = (Test-Path -LiteralPath "C:\pm-ag-workspace\ProtoMind-Growth-worktree\pm_autonomous\run_codex_windows.ps1")
        official_task_present = ($null -ne $officialTask)
    }
    $home1Check | ConvertTo-Json -Depth 3 | Out-File -LiteralPath (Join-Path $dest "home1_baseline.json") -Encoding UTF8

    # 5. Seal SHA-256 manifest of backup artifacts
    $manifest = [ordered]@{}
    Get-ChildItem -LiteralPath $dest -File | Sort-Object Name | ForEach-Object {
        $manifest[$_.Name] = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLower()
    }
    $manifest | ConvertTo-Json -Depth 2 | Out-File -LiteralPath (Join-Path $dest "BACKUP_MANIFEST_SHA256.json") -Encoding UTF8

    # Harden backup directory so non-admins cannot tamper with rollback artifacts
    & icacls.exe $dest /inheritance:r /grant:r "Administrators:(OI)(CI)(F)" "SYSTEM:(OI)(CI)(F)" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "icacls hardening failed on backup dir $dest"
    }

    Write-Output $dest
}
