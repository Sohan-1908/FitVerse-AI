# One-time setup: Python venvs (3.12) and frontend packages.
# powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# The avatar and try-on pipeline needs Blender + MakeHuman too: see ml\README.md.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$py = 'py -3.12'
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { $py = 'python' }

Write-Host '== Backend =='
Set-Location "$root\backend"
if (-not (Test-Path .venv)) { Invoke-Expression "$py -m venv .venv" }
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt

Write-Host '== Frontend =='
Set-Location "$root\frontend"
npm install

Write-Host 'Done. Start the app with: powershell -ExecutionPolicy Bypass -File scripts\dev.ps1'
