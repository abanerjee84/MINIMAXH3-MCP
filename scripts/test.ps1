$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$py = "$root\.venv\Scripts\python.exe"
& $py -m pip install pytest ruff
& $py -m pytest "$root\tests" -q
& "$root\.venv\Scripts\ruff.exe" check "$root\src" "$root\tests"
