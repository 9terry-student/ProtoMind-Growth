#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Administrator installation script for ProtoMind Autonomous Planner trust boundary.
.DESCRIPTION
    Safe, reversible installation with ZERO plaintext password output or logging:
    1. Automatically runs backup_before_install.ps1 before modifying any ACL or policy.
    2. Prompts interactively for SecureString passwords (or accepts PSCredential
       parameters) to create dedicated non-admin accounts ProtoMindPlanner and
       ProtoMindEvidence (neither is in Administrators). Never echoes or logs passwords.
    3. Verifies pinned machine-wide Python 3.13 SHA-256 and copies+verifies pinned
       standalone codex.exe into C:\ProgramData\ProtoMindPlanner\bin\codex.exe
       (fails closed on any pin mismatch — NEVER bypasses pins).
    4. Installs ONLY minimal operational files under C:\ProgramData\ProtoMindPlanner\runtime
       (excluding tests/, audit_planner.py, admin_setup/).
    5. Applies explicit DENY ACLs for ProtoMindPlanner ONLY on the 5 official roots
       (leaving Home1's existing ACLs and official scheduled task 100% untouched).
    6. Enforces Administrators ownership and least-privilege NTFS ACLs across all
       12 policy directories with strict exit-code verification on every icacls call.
    7. Grants SeBatchLogonRight to ProtoMindPlanner and ProtoMindEvidence.
    8. Optionally registers BOTH \ProtoMind Autonomous Planner and
       \ProtoMind Evidence Checkpoint in DISABLED state (-RegisterDisabledTasks)
       via in-memory Register-ScheduledTask COM API (zero password on command line).

    MUST ONLY BE EXECUTED WITH EXPLICIT USER APPROVAL AND ADMINISTRATOR ELEVATION.
    Supports -WhatIf for dry-run inspection without modifying system state.
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param(
    [string]$AccountName = "ProtoMindPlanner",
    [string]$EvidenceAccountName = "ProtoMindEvidence",
    [string]$InstallRoot = "C:\ProgramData\ProtoMindPlanner",
    [string]$EvidenceRoot = "C:\ProgramData\ProtoMindEvidence",
    [string]$BackupRoot = "C:\ProgramData\ProtoMindBackup",
    [string]$SourceRepo = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [string]$MachinePythonPath = "C:\Program Files\Python313\python.exe",
    [string]$CodexSourcePath = "",
    [System.Management.Automation.PSCredential]$PlannerCredential,
    [System.Management.Automation.PSCredential]$EvidenceCredential,
    [switch]$RegisterDisabledTasks
)

$ErrorActionPreference = 'Stop'
$policyPath = Join-Path $PSScriptRoot 'acl_policy.json'
$manifestPath = Join-Path $SourceRepo 'planner_ops\upstream_manifest.json'
$policy = Get-Content -LiteralPath $policyPath -Raw | ConvertFrom-Json
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json

$expectedPythonSha = $manifest.windows_runtime_environment.python_sha256.ToLower()
$expectedCodexSha = $manifest.windows_runtime_environment.codex_sha256.ToLower()
$expectedPlannerPySha = $manifest.preserved_verbatim_files.'runtime/planner.py'.sha256.ToLower()
$expectedRunShSha = $manifest.preserved_verbatim_files.'runtime/run.sh'.sha256.ToLower()

function Invoke-CheckedIcacls([string[]]$Arguments) {
    & icacls.exe @Arguments | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "icacls failed (exit=$LASTEXITCODE): icacls $($Arguments -join ' ')"
    }
}

function Read-ConfirmedSecurePassword([string]$TargetUser) {
    $p1 = Read-Host -Prompt "Enter password for dedicated local account '$TargetUser' (not echoed or logged)" -AsSecureString
    $p2 = Read-Host -Prompt "Confirm password for '$TargetUser'" -AsSecureString
    $b1 = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($p1)
    $b2 = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($p2)
    try {
        $s1 = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($b1)
        $s2 = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($b2)
        if ($s1 -cne $s2) {
            throw "Password confirmation mismatch for '$TargetUser'."
        }
        if ($s1.Length -lt 14) {
            throw "Password for '$TargetUser' must be at least 14 characters."
        }
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b1)
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b2)
    }
    return (New-Object System.Management.Automation.PSCredential($TargetUser, $p1))
}

function Grant-BatchLogonRight([string[]]$UserNames) {
    $workDir = Join-Path $env:TEMP ("pm-secpol-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $workDir -Force | Out-Null
    try {
        $cfgIn = Join-Path $workDir "secpol_work.cfg"
        $cfgOut = Join-Path $workDir "secpol_apply.cfg"
        $sdbPath = Join-Path $workDir "secpol_apply.sdb"
        & secedit.exe /export /cfg $cfgIn /areas USER_RIGHTS | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "secedit /export USER_RIGHTS failed (exit=$LASTEXITCODE)" }

        $sids = @()
        foreach ($u in $UserNames) {
            $nt = New-Object System.Security.Principal.NTAccount($u)
            $sid = $nt.Translate([System.Security.Principal.SecurityIdentifier]).Value
            $sids += "*$sid"
        }

        $lines = Get-Content -LiteralPath $cfgIn
        $updated = New-Object System.Collections.Generic.List[string]
        $found = $false
        foreach ($line in $lines) {
            if ($line -match '^SeBatchLogonRight\s*=\s*(.*)$') {
                $found = $true
                $existing = @($Matches[1].Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ })
                foreach ($sidToken in $sids) {
                    if ($existing -notcontains $sidToken) { $existing += $sidToken }
                }
                $updated.Add("SeBatchLogonRight = $($existing -join ',')")
            } else {
                $updated.Add($line)
            }
        }
        if (-not $found) {
            # Insert directly inside [Privilege Rights], never at EOF under [Version]
            $inserted = $false
            $rebuilt = New-Object System.Collections.Generic.List[string]
            foreach ($line in $updated) {
                $rebuilt.Add($line)
                if (-not $inserted -and $line.Trim() -eq '[Privilege Rights]') {
                    $rebuilt.Add("SeBatchLogonRight = $($sids -join ',')")
                    $inserted = $true
                }
            }
            if (-not $inserted) {
                $rebuilt.Add("[Privilege Rights]")
                $rebuilt.Add("SeBatchLogonRight = $($sids -join ',')")
            }
            $updated = $rebuilt
        }
        $updated | Out-File -LiteralPath $cfgOut -Encoding Unicode
        & secedit.exe /configure /db $sdbPath /cfg $cfgOut /areas USER_RIGHTS /quiet | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "secedit /configure SeBatchLogonRight failed (exit=$LASTEXITCODE)" }
    } finally {
        Remove-Item -LiteralPath $workDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "=== ProtoMind Planner Admin Installation (Planner=$AccountName, Evidence=$EvidenceAccountName) ==="

# 0. Pre-flight binary pin verification BEFORE making any system change (zero pin bypass!)
if (-not (Test-Path -LiteralPath $MachinePythonPath)) {
    throw "PREREQUISITE_MISSING: Machine-wide Python 3.13.2 not found at '$MachinePythonPath'. Install official Python 3.13.2 with InstallAllUsers=1 TargetDir=`"C:\Program Files\Python313`" first."
}
$actualPySha = (Get-FileHash -LiteralPath $MachinePythonPath -Algorithm SHA256).Hash.ToLower()
if ($actualPySha -ne $expectedPythonSha) {
    throw "PIN_MISMATCH: '$MachinePythonPath' sha256=$actualPySha != pinned $expectedPythonSha. Investigate version/binary drift; do NOT bypass pins."
}

if (-not $CodexSourcePath) {
    $manifestCodex = $manifest.windows_runtime_environment.codex_executable
    if ($manifestCodex -and (Test-Path -LiteralPath $manifestCodex)) {
        $CodexSourcePath = $manifestCodex
    } else {
        $pkg = Get-AppxPackage -Name OpenAI.Codex -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($pkg) { $CodexSourcePath = Join-Path $pkg.InstallLocation 'app\resources\codex.exe' }
    }
}
if (-not $CodexSourcePath -or -not (Test-Path -LiteralPath $CodexSourcePath)) {
    throw "PREREQUISITE_MISSING: Pinned codex.exe source not found. Provide -CodexSourcePath."
}
$actualCodexSha = (Get-FileHash -LiteralPath $CodexSourcePath -Algorithm SHA256).Hash.ToLower()
if ($actualCodexSha -ne $expectedCodexSha) {
    throw "PIN_MISMATCH: '$CodexSourcePath' sha256=$actualCodexSha != pinned $expectedCodexSha. Investigate version/binary drift; do NOT bypass pins."
}

# Verify source verbatim Path-A runtime hashes before copying
$srcPkg = Join-Path $SourceRepo "planner_ops"
$srcPlannerSha = (Get-FileHash -LiteralPath (Join-Path $srcPkg "runtime\planner.py") -Algorithm SHA256).Hash.ToLower()
$srcRunShSha = (Get-FileHash -LiteralPath (Join-Path $srcPkg "runtime\run.sh") -Algorithm SHA256).Hash.ToLower()
if ($srcPlannerSha -ne $expectedPlannerPySha -or $srcRunShSha -ne $expectedRunShSha) {
    throw "PIN_MISMATCH: Source runtime/planner.py or runtime/run.sh SHA-256 mismatch."
}

# 1. Pre-change backup (ACLs, SDDLs, SecPol, Official Scheduled Task XML)
$backupScript = Join-Path $PSScriptRoot 'backup_before_install.ps1'
$backupDir = $null
if ($PSCmdlet.ShouldProcess($BackupRoot, "Run pre-install backup_before_install.ps1")) {
    $backupDir = & $backupScript -BackupRoot $BackupRoot -PolicyPath $policyPath
    Write-Host "Pre-install backup saved to: $backupDir"
}

# 2. Obtain credentials securely in memory (only when creating account or registering tasks)
$existingPlanner = Get-LocalUser -Name $AccountName -ErrorAction SilentlyContinue
$existingEvidence = Get-LocalUser -Name $EvidenceAccountName -ErrorAction SilentlyContinue

if ((-not $existingPlanner -or $RegisterDisabledTasks) -and -not $PlannerCredential) {
    if ($WhatIfPreference) {
        Write-Host "[WhatIf] Would prompt interactively via Read-Host -AsSecureString for '$AccountName' password."
    } else {
        $PlannerCredential = Read-ConfirmedSecurePassword -TargetUser $AccountName
    }
}
if ((-not $existingEvidence -or $RegisterDisabledTasks) -and -not $EvidenceCredential) {
    if ($WhatIfPreference) {
        Write-Host "[WhatIf] Would prompt interactively via Read-Host -AsSecureString for '$EvidenceAccountName' password."
    } else {
        $EvidenceCredential = Read-ConfirmedSecurePassword -TargetUser $EvidenceAccountName
    }
}

# 3. Create dedicated non-admin accounts (never in Administrators)
if (-not $existingPlanner) {
    if ($PSCmdlet.ShouldProcess("LocalUser:$AccountName", "Create dedicated non-admin Windows account")) {
        New-LocalUser -Name $AccountName -Password $PlannerCredential.Password `
            -FullName "ProtoMind Autonomous Planner" `
            -Description "Least-privilege dedicated account for ProtoMind Planner (no official research access)" `
            -PasswordNeverExpires -UserMayNotChangePassword | Out-Null
    }
}
if ($PSCmdlet.ShouldProcess("LocalGroup:Administrators", "Ensure $AccountName is excluded from Administrators")) {
    Remove-LocalGroupMember -Group "Administrators" -Member $AccountName -ErrorAction SilentlyContinue
}

if (-not $existingEvidence) {
    if ($PSCmdlet.ShouldProcess("LocalUser:$EvidenceAccountName", "Create dedicated non-admin Windows account")) {
        New-LocalUser -Name $EvidenceAccountName -Password $EvidenceCredential.Password `
            -FullName "ProtoMind Evidence Recorder" `
            -Description "Separate least-privilege account owning external Planner checkpoints" `
            -PasswordNeverExpires -UserMayNotChangePassword | Out-Null
    }
}
if ($PSCmdlet.ShouldProcess("LocalGroup:Administrators", "Ensure $EvidenceAccountName is excluded from Administrators")) {
    Remove-LocalGroupMember -Group "Administrators" -Member $EvidenceAccountName -ErrorAction SilentlyContinue
}

# 4. Create protected directory layout (all 12 directories from acl_policy.json)
$dirs = @(
    $InstallRoot,
    (Join-Path $InstallRoot "runtime"),
    (Join-Path $InstallRoot "bin"),
    (Join-Path $InstallRoot "inbox"),
    (Join-Path $InstallRoot "staging-inbox"),
    (Join-Path $InstallRoot "state"),
    (Join-Path $InstallRoot "audit"),
    (Join-Path $InstallRoot "role-records"),
    (Join-Path $InstallRoot "logs"),
    $EvidenceRoot,
    (Join-Path $EvidenceRoot "checkpoints"),
    (Join-Path $EvidenceRoot "logs")
)
foreach ($d in $dirs) {
    if ($PSCmdlet.ShouldProcess($d, "Create directory")) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

# 5. Copy pinned standalone codex.exe and re-verify SHA-256
$dstCodex = Join-Path $InstallRoot "bin\codex.exe"
if ($PSCmdlet.ShouldProcess($dstCodex, "Install pinned standalone codex.exe")) {
    Copy-Item -LiteralPath $CodexSourcePath -Destination $dstCodex -Force
    $copiedCodexSha = (Get-FileHash -LiteralPath $dstCodex -Algorithm SHA256).Hash.ToLower()
    if ($copiedCodexSha -ne $expectedCodexSha) {
        throw "PIN_MISMATCH: Installed codex.exe hash mismatch after copy ($copiedCodexSha != $expectedCodexSha)."
    }
}

# 6. Install ONLY minimal operational planner_ops files (excluding tests/, audit_planner.py, admin_setup/)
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

# 7. Apply explicit DENY ACLs for ProtoMindPlanner ONLY on the 5 official roots (Home1 ACLs untouched)
foreach ($officialRoot in $policy.deny_official_roots) {
    if (Test-Path -LiteralPath $officialRoot) {
        if ($PSCmdlet.ShouldProcess($officialRoot, "Add explicit Deny(F) ACE for $AccountName only (Home1 unchanged)")) {
            Invoke-CheckedIcacls @($officialRoot, "/deny", "${AccountName}:(OI)(CI)(F)")
        }
    }
}

# 8. Enforce Administrators ownership and least-privilege NTFS ACLs on all 12 directories
if ($PSCmdlet.ShouldProcess($InstallRoot, "Set Administrators owner and harden NTFS ACLs")) {
    Invoke-CheckedIcacls @($InstallRoot, "/setowner", "Administrators", "/T", "/C")
    Invoke-CheckedIcacls @($EvidenceRoot, "/setowner", "Administrators", "/T", "/C")

    Invoke-CheckedIcacls @($InstallRoot, "/inheritance:r", "/grant:r",
        "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
        "${AccountName}:(RX)", "${EvidenceAccountName}:(RX)", "Home1:(RX)")

    foreach ($roSub in @("runtime", "bin")) {
        Invoke-CheckedIcacls @((Join-Path $InstallRoot $roSub), "/inheritance:r", "/grant:r",
            "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
            "${AccountName}:(OI)(CI)(RX)", "${EvidenceAccountName}:(OI)(CI)(RX)", "Home1:(OI)(CI)(RX)")
    }

    Invoke-CheckedIcacls @((Join-Path $InstallRoot "inbox"), "/inheritance:r", "/grant:r",
        "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
        "${AccountName}:(OI)(CI)(R)", "${EvidenceAccountName}:(OI)(CI)(R)", "Home1:(OI)(CI)(M)")

    foreach ($rwSub in @("staging-inbox", "state", "audit", "role-records", "logs")) {
        Invoke-CheckedIcacls @((Join-Path $InstallRoot $rwSub), "/inheritance:r", "/grant:r",
            "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
            "${AccountName}:(OI)(CI)(M)", "${EvidenceAccountName}:(OI)(CI)(R)", "Home1:(OI)(CI)(R)")
    }

    Invoke-CheckedIcacls @($EvidenceRoot, "/inheritance:r", "/grant:r",
        "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
        "${AccountName}:(RX)", "${EvidenceAccountName}:(RX)", "Home1:(RX)")

    foreach ($evSub in @("checkpoints", "logs")) {
        Invoke-CheckedIcacls @((Join-Path $EvidenceRoot $evSub), "/inheritance:r", "/grant:r",
            "Administrators:(OI)(CI)(F)", "SYSTEM:(OI)(CI)(F)",
            "${AccountName}:(OI)(CI)(R)", "${EvidenceAccountName}:(OI)(CI)(M)", "Home1:(OI)(CI)(R)")
    }
}

# 9. Grant SeBatchLogonRight for headless scheduled execution
if ($PSCmdlet.ShouldProcess("LocalSecurityPolicy:SeBatchLogonRight", "Grant Log on as a batch job to $AccountName and $EvidenceAccountName")) {
    Grant-BatchLogonRight -UserNames @($AccountName, $EvidenceAccountName)
}

# 10. Optionally register BOTH scheduled tasks in DISABLED state via in-memory COM API (zero CLI password)
if ($RegisterDisabledTasks) {
    $plannerXml = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'ProtoMind_Planner_Task.xml') -Raw
    $evidenceXml = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'ProtoMind_Evidence_Task.xml') -Raw
    if ($PSCmdlet.ShouldProcess("\ProtoMind Autonomous Planner", "Register DISABLED scheduled task under $AccountName")) {
        $bP = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($PlannerCredential.Password)
        try {
            $pwP = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bP)
            Register-ScheduledTask -TaskName "ProtoMind Autonomous Planner" -Xml $plannerXml -User $AccountName -Password $pwP -Force | Out-Null
            Disable-ScheduledTask -TaskName "ProtoMind Autonomous Planner" | Out-Null
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bP)
        }
    }
    if ($PSCmdlet.ShouldProcess("\ProtoMind Evidence Checkpoint", "Register DISABLED scheduled task under $EvidenceAccountName")) {
        $bE = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($EvidenceCredential.Password)
        try {
            $pwE = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bE)
            Register-ScheduledTask -TaskName "ProtoMind Evidence Checkpoint" -Xml $evidenceXml -User $EvidenceAccountName -Password $pwE -Force | Out-Null
            Disable-ScheduledTask -TaskName "ProtoMind Evidence Checkpoint" | Out-Null
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bE)
        }
    }
}

Write-Host "Installation stage complete (tasks remain DISABLED; official task untouched)."
Write-Host "NEXT REQUIRED STEPS (see ADMIN_APPROVAL_RUNBOOK_KO.md):"
Write-Host "  1. Run bootstrap_planner_account.ps1 to initialize ProtoMindPlanner WSL Ubuntu + Codex login interactively."
Write-Host "  2. As Home1, export verified Rev.23 basis.json into C:\ProgramData\ProtoMindPlanner\inbox."
Write-Host "  3. As ProtoMindEvidence, initialize genesis checkpoint (run_evidence_checkpoint_hidden.vbs)."
Write-Host "  4. Run verify_cross_account_denial.ps1, verify_install_boundary.py, verify_runtime_dependencies.py, and post_install_acceptance.py."
Write-Host "  5. Enable tasks ONLY after independent post-install audit reports PASS."
