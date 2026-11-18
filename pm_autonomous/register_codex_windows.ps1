param([switch]$Start)
$ErrorActionPreference = 'Stop'
$name = 'ProtoMind Codex Autonomous Research'
$repo = Split-Path -Parent $PSScriptRoot
$script = Join-Path $PSScriptRoot 'run_codex_windows.ps1'
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$existing = Get-ScheduledTask -TaskPath '\' -TaskName $name -ErrorAction SilentlyContinue
if ($existing) {
    if ($existing.Actions.Count -ne 1 -or $existing.Actions.WorkingDirectory -ne $repo -or
        $existing.Actions.Arguments -notlike "*$script*") {
        throw 'Existing task does not belong to this ProtoMind worktree'
    }
    if ($existing.State -eq 'Running') {
        throw 'Stop the running task before replacing its registration'
    }
}
$arguments = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}"' -f $script
$action = New-ScheduledTaskAction -Execute "$env:WINDIR\System32\WindowsPowerShell\v1.0\powershell.exe" -Argument $arguments -WorkingDirectory $repo
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$logon = New-ScheduledTaskTrigger -AtLogOn -User $user
$watchdog = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) -RepetitionInterval (New-TimeSpan -Minutes 5)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskPath '\' -TaskName $name -Action $action -Principal $principal -Trigger @($logon, $watchdog) -Settings $settings -Force | Out-Null
if ($Start) { Start-ScheduledTask -TaskPath '\' -TaskName $name }
Get-ScheduledTask -TaskPath '\' -TaskName $name | Select-Object TaskName, State
