$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$journal = Join-Path $repo '.local'
New-Item -ItemType Directory -Path $journal -Force | Out-Null
$python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'The installed ProtoMind Python 3.13 executable is unavailable.'
}
$env:PYTHONUTF8 = '1'
$env:GIT_TERMINAL_PROMPT = '0'
Set-Location -LiteralPath $repo
& $python -B -u (Join-Path $repo 'run.py') --publish >> (Join-Path $journal 'scheduled.log') 2>&1
exit $LASTEXITCODE
