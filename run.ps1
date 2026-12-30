$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path (Join-Path $PSScriptRoot ".venv"))) {
    Write-Host "Virtual environment not found. Running uv sync..."
    uv sync
}
Write-Host "Starting Atelier Photo Style Studio at http://127.0.0.1:8000"
uv run uvicorn server:app --host 127.0.0.1 --port 8000
