# PowerShell launcher for VisionInspect AI ML Inference Service (port 8001)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot
& "$RepoRoot\.venv\Scripts\python.exe" -m uvicorn ml.inference_service.app:app --host 0.0.0.0 --port 8001
