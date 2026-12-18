$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Virtual environment not found. Creating .venv..."
    python -m venv .venv
    & $python -m pip install -r requirements.txt
}
Write-Host "Starting Atelier Photo Style Studio at http://127.0.0.1:8000"
& $python -m uvicorn server:app --host 127.0.0.1 --port 8000
