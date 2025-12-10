# Qwen3 Embeddings Demo - Setup & Run Script
# ============================================

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Qwen3 Embeddings Demo Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# Check if Python is available
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "ERROR: Python not found! Please install Python first." -ForegroundColor Red
    exit 1
}

Write-Host "`n[1/3] Python found: $($python.Source)" -ForegroundColor Green

# Create virtual environment if it doesn't exist
$venvPath = ".\venv"
if (-not (Test-Path $venvPath)) {
    Write-Host "`n[2/3] Creating virtual environment..." -ForegroundColor Yellow
    python -m venv $venvPath
} else {
    Write-Host "`n[2/3] Virtual environment already exists" -ForegroundColor Green
}

# Activate and install dependencies
Write-Host "`n[3/3] Installing dependencies..." -ForegroundColor Yellow
& "$venvPath\Scripts\Activate.ps1"
pip install -r requirements.txt

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan

Write-Host "`nTo run the demos:" -ForegroundColor White
Write-Host "  LITE (faster, smaller model):" -ForegroundColor Gray
Write-Host "    .\venv\Scripts\python.exe qwen3_lite_demo.py" -ForegroundColor Yellow
Write-Host "`n  FULL (best quality, larger model):" -ForegroundColor Gray
Write-Host "    .\venv\Scripts\python.exe qwen3_embeddings_demo.py" -ForegroundColor Yellow

Write-Host "`nRunning LITE demo now..." -ForegroundColor Cyan
& "$venvPath\Scripts\python.exe" qwen3_lite_demo.py
