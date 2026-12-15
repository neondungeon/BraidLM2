$ErrorActionPreference = "Stop"
$env:QT_QPA_PLATFORM = "offscreen"

Write-Host "[1/2] Suíte completa espelhada + testes adicionais"
py -m pytest -q "additional tests"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/2] Matriz de 24 testes do fileops.py"
py "additional tests/run_fileops_24.py" --repo .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
