Option Explicit
' Hidden-window launcher for ProtoMind Autonomous Planner.
' Keeps the existing no-CMD-window Task Scheduler invocation pattern (window style 0).
' Passes through any command-line arguments to run_planner_wake.ps1.
Dim shell, fso, scriptDir, ps1Path, command, i, arg, exitCode
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
ps1Path = fso.BuildPath(scriptDir, "run_planner_wake.ps1")

command = Chr(34) & "C:\WINDOWS\System32\WindowsPowerShell\v1.0\powershell.exe" & Chr(34) & _
          " -NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File " & _
          Chr(34) & ps1Path & Chr(34)

For i = 0 To WScript.Arguments.Count - 1
    arg = Replace(WScript.Arguments(i), Chr(34), "\" & Chr(34))
    command = command & " " & Chr(34) & arg & Chr(34)
Next

exitCode = shell.Run(command, 0, True)
WScript.Quit exitCode
