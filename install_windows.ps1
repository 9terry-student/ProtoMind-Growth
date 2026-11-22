$ErrorActionPreference = 'Stop'
$name = 'ProtoMind Codex Research Status'
$taskPath = '\'
$existing = Get-ScheduledTask -TaskName $name -TaskPath $taskPath -ErrorAction SilentlyContinue
if ($existing) {
    $actionArgs = $existing.Actions | Select-Object -ExpandProperty Arguments
    if ($existing.Actions.Count -ne 1 -or $actionArgs -notlike "*$PSScriptRoot\run_windows.ps1*" -or
        'PT15M' -notin @($existing.Triggers | ForEach-Object { $_.Repetition.Interval })) {
        throw 'A same-name status task has a different definition.'
    }
    if (-not $existing.Settings.Enabled) {
        throw 'The matching status task is disabled.'
    }
    $existing
    exit 0
}
$userId = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$shell = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
$command = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}"' -f (Join-Path $PSScriptRoot 'run_windows.ps1')
$action = New-ScheduledTaskAction -Execute $shell -Argument $command -WorkingDirectory $PSScriptRoot
$triggers = @(
    New-ScheduledTaskTrigger -AtLogOn -User $userId
    New-ScheduledTaskTrigger -Once -At ((Get-Date).AddMinutes(15)) -RepetitionInterval (New-TimeSpan -Minutes 15)
)
$principal = New-ScheduledTaskPrincipal -UserId $userId -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -Hidden -Priority 7 -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
$registration = @{
    TaskName = $name
    TaskPath = $taskPath
    Action = $action
    Trigger = $triggers
    Principal = $principal
    Settings = $settings
    Description = 'Codex read-only research evidence collection and publication. Does not launch experiments.'
}
Register-ScheduledTask @registration
