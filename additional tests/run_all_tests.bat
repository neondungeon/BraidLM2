@echo off
setlocal
REM Executa o PowerShell a partir da pasta do proprio script.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all_tests.ps1"
set "RESULT=%ERRORLEVEL%"
exit /b %RESULT%
