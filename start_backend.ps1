Set-Location "$PSScriptRoot\backend"
if (!(Test-Path .venv\Scripts\python.exe)) { py -3.12 -m venv .venv }
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (!(Test-Path .env)) { Copy-Item .env.example .env }
$busy = Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Where-Object { $_.State -in @('Listen', 'Bound') } | Select-Object -First 1
if ($busy) {
  $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$($busy.OwningProcess)" -ErrorAction SilentlyContinue
  Write-Host "Port 8000 is already in use by PID $($busy.OwningProcess) ($($proc.CommandLine))."
  Write-Host "Stop that process before starting the backend, or use a different port."
  exit 1
}
# Importing the app (not just a subset of packages) catches missing modules
# such as python-jose/OpenCV before uvicorn binds the port and leaves a
# broken reloader process behind.
& $python -c "import app.main" 2>$null
if ($LASTEXITCODE -ne 0) {
  & $python -m pip install --upgrade pip
  & $python -m pip install -r requirements.txt
}
& $python -c "import app.main"
if ($LASTEXITCODE -ne 0) {
  Write-Host "Backend dependencies could not be imported. Run: `"$python`" -m pip install -r requirements.txt"
  exit 1
}
& $python -m uvicorn app.main:app --reload
