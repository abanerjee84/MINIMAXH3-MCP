$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
py -3.12 -m venv "$root\.venv"
$python = "$root\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install -e "$root"
Write-Host "Setup complete. Activate .venv and run minimax-h3 doctor."
