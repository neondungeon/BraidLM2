[CmdletBinding()]
param(
    # Use -NoPause when invoking from an existing PowerShell window.
    [switch]$NoPause
)

$ErrorActionPreference = 'Continue'
$testsDir = $PSScriptRoot
$repoRoot = Split-Path -Parent $testsDir
$resultsDir = Join-Path $testsDir 'results'
$logFile = Join-Path $resultsDir ("run_all_tests_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))

New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null
Set-Location -LiteralPath $repoRoot
$env:QT_QPA_PLATFORM = 'offscreen'

Write-Host ''
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host ' BraidLM - EXECUCAO DA SUITE DE TESTES' -ForegroundColor Cyan
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host ("Repositorio : {0}" -f $repoRoot)
Write-Host ("Testes      : {0}" -f $testsDir)
Write-Host ("Log         : {0}" -f $logFile)
Write-Host ''

# Prefer the interpreter in an activated virtual environment; otherwise use
# the standard Windows Python launcher (py.exe).
$pythonCommand = Get-Command 'python' -ErrorAction SilentlyContinue
if (-not $pythonCommand) {
    $pythonCommand = Get-Command 'py' -ErrorAction SilentlyContinue
}

$exitCode = 0
if (-not $pythonCommand) {
    Write-Host 'ERRO: Python nao foi encontrado no PATH.' -ForegroundColor Red
    Write-Host 'Instale Python 3 e confirme que python.exe ou py.exe esta no PATH.' -ForegroundColor Yellow
    Add-Content -LiteralPath $logFile -Value 'ERRO: Python nao foi encontrado no PATH.'
    $exitCode = 2
}
else {
    $pythonExe = $pythonCommand.Source
    if (-not $pythonExe) { $pythonExe = $pythonCommand.Definition }
    Write-Host ("Python      : {0}" -f $pythonExe)
    try {
        & $pythonExe --version 2>&1 | Tee-Object -FilePath $logFile -Append

        Write-Host ''
        Write-Host '[1/2] Suíte espelhada + testes adicionais' -ForegroundColor Cyan
        Write-Host 'Se faltarem dependencias, o pytest exibira os erros de coleta abaixo.' -ForegroundColor DarkYellow
        & $pythonExe -m pytest -q $testsDir 2>&1 | Tee-Object -FilePath $logFile -Append
        $pytestExitCode = $LASTEXITCODE
        if ($pytestExitCode -ne 0) {
            Write-Host ("FALHA na suite pytest (codigo {0})." -f $pytestExitCode) -ForegroundColor Red
            $exitCode = $pytestExitCode
        }
        else {
            Write-Host 'Suite pytest concluida com sucesso.' -ForegroundColor Green
        }

        Write-Host ''
        Write-Host '[2/2] Matriz de 24 casos do fileops.py' -ForegroundColor Cyan
        $fileopsScript = Join-Path $testsDir 'run_fileops_24.py'
        & $pythonExe $fileopsScript --repo $repoRoot 2>&1 | Tee-Object -FilePath $logFile -Append
        $fileopsExitCode = $LASTEXITCODE
        if ($fileopsExitCode -ne 0) {
            Write-Host ("FALHA na matriz fileops (codigo {0})." -f $fileopsExitCode) -ForegroundColor Red
            if ($exitCode -eq 0) { $exitCode = $fileopsExitCode }
        }
        else {
            Write-Host 'Matriz fileops concluida com sucesso.' -ForegroundColor Green
        }
    }
    catch {
        Write-Host ("ERRO inesperado: {0}" -f $_.Exception.Message) -ForegroundColor Red
        Add-Content -LiteralPath $logFile -Value ("ERRO inesperado: {0}" -f $_.Exception.ToString())
        if ($exitCode -eq 0) { $exitCode = 1 }
    }
}

Write-Host ''
Write-Host '============================================================' -ForegroundColor Cyan
if ($exitCode -eq 0) {
    Write-Host ' EXECUCAO CONCLUIDA SEM FALHAS' -ForegroundColor Green
}
else {
    Write-Host (" EXECUCAO FINALIZADA COM ERROS (codigo {0})" -f $exitCode) -ForegroundColor Red
}
Write-Host (" Log completo: {0}" -f $logFile)
Write-Host '============================================================' -ForegroundColor Cyan

if (-not $NoPause -and $Host.Name -eq 'ConsoleHost') {
    [void](Read-Host 'Pressione Enter para fechar esta janela')
}

exit $exitCode
