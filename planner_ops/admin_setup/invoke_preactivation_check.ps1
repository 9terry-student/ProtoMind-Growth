<#
.SYNOPSIS
    Invokes the installed hidden VBS Planner or Evidence launcher under the
    dedicated account (ProtoMindPlanner / ProtoMindEvidence) while both
    Windows Scheduled Tasks remain strictly Disabled (Enabled=false).
.DESCRIPTION
    Windows Task Scheduler refuses Start-ScheduledTask on Disabled tasks
    (0x80070422). During pre-activation verification (after admin install,
    before Enable-ScheduledTask), this helper executes the exact same installed
    wscript.exe hidden launcher under the target account via in-memory
    PSCredential (CreateProcessWithLogonW, zero plaintext password in logs/argv).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("planner-wake", "planner-usage-wait", "planner-status", "evidence-checkpoint")]
    [string]$Mode,

    [string]$InstallRoot = "C:\ProgramData\ProtoMindPlanner",
    [string]$EvidenceRoot = "C:\ProgramData\ProtoMindEvidence",
    [int]$MaxCallsPerWake = 2,
    [int]$MaxCallsPerDay = 8,
    [System.Management.Automation.PSCredential]$Credential
)

$ErrorActionPreference = 'Stop'
$cpPath = Join-Path $EvidenceRoot "checkpoints\planner_checkpoint.json"
$evLogDir = Join-Path $EvidenceRoot "logs"
$launcherDir = Join-Path $InstallRoot "runtime\planner_ops\launcher"

if ($Mode -eq "evidence-checkpoint") {
    $acct = "ProtoMindEvidence"
    $vbs = Join-Path $launcherDir "run_evidence_checkpoint_hidden.vbs"
    $wd = $EvidenceRoot
    $argList = @(
        "//B", "//Nologo", "`"$vbs`"",
        "-PlannerRoot", "`"$InstallRoot`"",
        "-CheckpointPath", "`"$cpPath`"",
        "-EvidenceLogDir", "`"$evLogDir`"",
        "-Action", "write-checkpoint"
    )
} else {
    $acct = "ProtoMindPlanner"
    $vbs = Join-Path $launcherDir "run_planner_hidden.vbs"
    $wd = $InstallRoot
    if ($Mode -eq "planner-usage-wait") {
        $MaxCallsPerWake = 0
    }
    $action = if ($Mode -eq "planner-status") { "status" } else { "wake" }
    $argList = @(
        "//B", "//Nologo", "`"$vbs`"",
        "-PlannerRoot", "`"$InstallRoot`"",
        "-ExternalCheckpoint", "`"$cpPath`"",
        "-CheckpointMode", "reconcile-only",
        "-Action", $action,
        "-MaxCallsPerWake", "$MaxCallsPerWake",
        "-MaxCallsPerDay", "$MaxCallsPerDay"
    )
}

if (-not $Credential) {
    $Credential = Get-Credential -UserName "$env:COMPUTERNAME\$acct" `
        -Message "Enter $acct credentials for pre-activation check '$Mode' (tasks remain Disabled)."
}

$proc = Start-Process -FilePath "C:\WINDOWS\System32\wscript.exe" `
    -ArgumentList $argList `
    -Credential $Credential `
    -WorkingDirectory $wd `
    -Wait -PassThru

Write-Host "Pre-activation check '$Mode' as $acct exited with code: $($proc.ExitCode)"
exit $proc.ExitCode
