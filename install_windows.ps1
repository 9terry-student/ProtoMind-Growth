$ErrorActionPreference = 'Stop'
$name = 'ProtoMind Codex Research Status'
$taskPath = '\'
$shell = Join-Path $env:WINDIR 'System32\wscript.exe'
$script = Join-Path $PSScriptRoot 'run_status_hidden.vbs'
$action = New-ScheduledTaskAction -Execute $shell -Argument ('"{0}"' -f $script) -WorkingDirectory $PSScriptRoot
$existing = Get-ScheduledTask -TaskName $name -TaskPath $taskPath -ErrorAction SilentlyContinue
if ($existing) {
    $actionArgs = $existing.Actions | Select-Object -ExpandProperty Arguments
    if ($existing.Actions.Count -ne 1 -or $existing.Actions.WorkingDirectory -ne $PSScriptRoot -or
        'PT15M' -notin @($existing.Triggers | ForEach-Object { $_.Repetition.Interval })) {
        throw 'A same-name status task has a different definition.'
    }
    if (-not $existing.Settings.Enabled) {
        throw 'The matching status task is disabled.'
    }
    if ($existing.Actions.Execute -eq $shell -and $actionArgs -eq ('"{0}"' -f $script)) {
        $existing
    } elseif ($existing.State -eq 'Ready' -and $existing.Actions.Execute -like '*\WindowsPowerShell\v1.0\powershell.exe' -and
              $actionArgs -like ('*-File "{0}"' -f (Join-Path $PSScriptRoot 'run_windows.ps1'))) {
        Set-ScheduledTask -TaskName $name -TaskPath $taskPath -Action $action
    } else {
        throw 'A same-name status task has an unexpected launcher or is running.'
    }
    exit 0
}
$userId = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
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
