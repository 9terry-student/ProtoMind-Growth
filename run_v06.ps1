param(
    [ValidateSet("Test", "Pilot", "Confirm", "ResumeCheck", "Package", "All")]
    [string]$Mode = "All",
    [string]$PythonExe = "python",
    [string]$CheckpointRoot = "formal_checkpoints",
    [string]$OutDir = "results/v06_confirm",
    [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot
$env:PYTHONPATH = $RepoRoot
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"

Write-Host "=== ProtoMind Track B v0.6 CPU Execution Script ===" -ForegroundColor Cyan
Write-Host "Mode: $Mode | Python: $PythonExe | OutDir: $OutDir"

if ($Mode -in @("Test", "All")) {
    Write-Host "`n[1/5] Running v0.1-v0.6 Regression & Online Integration Tests..." -ForegroundColor Yellow
    & $PythonExe -m pytest -q track_b_origin/tests track_b_v02/tests track_b_v03/tests track_b_v04/tests track_b_v05/tests track_b_v05_relation_diagnostic/tests track_b_v06/tests
    if ($LASTEXITCODE -ne 0) { throw "Pytest suite failed with exit code $LASTEXITCODE" }
}

if ($Mode -in @("Pilot", "All")) {
    Write-Host "`n[2/5] Running Step 4 Small-Scale CPU Pilot Experiment..." -ForegroundColor Yellow
    $PilotDir = Join-Path (Split-Path -Parent $OutDir) "v06_pilot"
    & $PythonExe -m track_b_v06.experiment --out $PilotDir --checkpoint-root $CheckpointRoot --device $Device --pilot
    if ($LASTEXITCODE -ne 0) { throw "Pilot experiment failed with exit code $LASTEXITCODE" }
    & $PythonExe -m track_b_v06.inspect --summary (Join-Path $PilotDir "v06_comparison_summary.json")
}

if ($Mode -in @("ResumeCheck", "All")) {
    Write-Host "`n[3/5] Verifying Mid-Run Checkpoint Stop & Exact Resume..." -ForegroundColor Yellow
    $ResumeDir = Join-Path (Split-Path -Parent $OutDir) "v06_resume_verify"
    & $PythonExe -m track_b_v06.experiment --out $ResumeDir --checkpoint-root $CheckpointRoot --device $Device --seed 0 --pilot --stop
    if ($LASTEXITCODE -ne 0) { throw "Checkpoint stop run failed with exit code $LASTEXITCODE" }
    & $PythonExe -m track_b_v06.experiment --out $ResumeDir --checkpoint-root $CheckpointRoot --device $Device --seed 0 --pilot --resume
    if ($LASTEXITCODE -ne 0) { throw "Checkpoint resume run failed with exit code $LASTEXITCODE" }
}

if ($Mode -in @("Confirm", "All")) {
    Write-Host "`n[4/5] Running Step 5 Independent Multi-Seed A/B/C/D Confirmation Experiment..." -ForegroundColor Yellow
    & $PythonExe -m track_b_v06.experiment --out $OutDir --checkpoint-root $CheckpointRoot --device $Device
    if ($LASTEXITCODE -ne 0) { throw "Confirmation experiment failed with exit code $LASTEXITCODE" }
    & $PythonExe -m track_b_v06.inspect --summary (Join-Path $OutDir "v06_comparison_summary.json")
}

if ($Mode -in @("Package", "All")) {
    Write-Host "`n[5/5] Building Reproducible Source and Results Archives..." -ForegroundColor Yellow
    $DistDir = Join-Path $RepoRoot "dist"
    & $PythonExe -m track_b_v06.build --repo $RepoRoot --source-zip (Join-Path $DistDir "ProtoMind_TrackB_v06_OnlineAdaptive_Source.zip") --results-dir $OutDir --results-zip (Join-Path $DistDir "ProtoMind_TrackB_v06_OnlineAdaptive_Results.zip")
    if ($LASTEXITCODE -ne 0) { throw "Archive packaging failed with exit code $LASTEXITCODE" }
}

Write-Host "`n=== ProtoMind Track B v0.6 Execution Completed Successfully ===" -ForegroundColor Green
