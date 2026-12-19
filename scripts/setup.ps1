# One-time setup: Python venvs (3.12) and frontend packages.
# powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-WithML]
# -WithML also builds ml\.venv (PyTorch CUDA, ~5 GB) for the Phase 0 feasibility check; the app does not need it.
# The realistic avatar needs Blender + MakeHuman instead: see ml\README.md.
param([switch]$WithML)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$py = 'py -3.12'
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { $py = 'python' }

Write-Host '== Backend =='
Set-Location "$root\backend"
if (-not (Test-Path .venv)) { Invoke-Expression "$py -m venv .venv" }
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt

if ($WithML) {
  Write-Host '== ML (PyTorch CUDA, MediaPipe, OpenCV) =='
  Set-Location "$root\ml"
  if (-not (Test-Path .venv)) { Invoke-Expression "$py -m venv .venv" }
  .\.venv\Scripts\python -m pip install --upgrade pip
  .\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
  .\.venv\Scripts\python -m pip install -r requirements.txt
}

Write-Host '== Frontend =='
Set-Location "$root\frontend"
npm install

Write-Host 'Done. Start the app with: powershell -ExecutionPolicy Bypass -File scripts\dev.ps1'
