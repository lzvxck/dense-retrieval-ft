# Run from project root in PowerShell:  .\setup.ps1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Force UTF-8 stdout so Unicode chars (arrows etc.) don't crash on Windows
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "Creating virtual environment..."
python -m venv .venv

Write-Host "Activating virtual environment..."
& .\.venv\Scripts\Activate.ps1

Write-Host "Installing PyTorch with CUDA 12.8 support..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

Write-Host "Installing remaining dependencies..."
pip install -r requirements.txt

Write-Host ""
Write-Host "Setup complete. To activate the environment in future sessions:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
