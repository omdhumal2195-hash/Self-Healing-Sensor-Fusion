$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$DemoFolder = Join-Path $ProjectRoot "outputs\demo"

New-Item -ItemType Directory -Force -Path $DemoFolder | Out-Null

$LogFile = Join-Path $DemoFolder ("demo_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")

if (-not (Test-Path $Python)) {
    Write-Host "ERROR: Virtual environment Python not found." -ForegroundColor Red
    exit 1
}

Set-Location $ProjectRoot

function Run-DemoStep {
    param(
        [string]$Title,
        [string[]]$Arguments
    )

    Write-Host ""
    Write-Host "============================================" -ForegroundColor Cyan
    Write-Host $Title -ForegroundColor Cyan
    Write-Host "============================================" -ForegroundColor Cyan

    & $Python @Arguments 2>&1 | Tee-Object -FilePath $LogFile -Append

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: This step failed. Check the demo log." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

"SELF-HEALING SENSOR FUSION - DEMO LOG" | Set-Content $LogFile
"Started: $(Get-Date)" | Add-Content $LogFile

Run-DemoStep -Title "STEP 1 - CAMERA-LIDAR DRIFT DETECTION" -Arguments @("detect_drift.py")

Run-DemoStep -Title "STEP 2 - CLASSICAL CALIBRATION BASELINE" -Arguments @("correct_calibration.py")

Run-DemoStep -Title "STEP 3 - CNN MODEL EVALUATION" -Arguments @(
    "main.py",
    "evaluate",
    "--weights",
    "checkpoints/fixed_8_frames/best.pt",
    "--limit",
    "80",
    "--seed",
    "42",
    "--device",
    "cpu"
)

"Finished: $(Get-Date)" | Add-Content $LogFile

Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host "DEMO EXECUTION COMPLETED" -ForegroundColor Green
Write-Host "Log saved at: $LogFile" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
