@echo off
setlocal
set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"
set "PID_FILE=%REPO_ROOT%\data\wildsense_pids.json"

if not exist "%PID_FILE%" (
    echo [WildSense AI] No active wildsense_pids.json found. Nothing to stop.
    exit /b 0
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "$pidFile = '%PID_FILE%'; $info = Get-Content $pidFile -Raw | ConvertFrom-Json; foreach ($prop in @('backend_pid','frontend_pid')) { $procId = $info.$prop; if ($procId) { $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue; if ($proc) { Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue; Write-Host ('[WildSense AI] Stopped ' + $prop + ' (PID ' + $procId + ')') } else { Write-Host ('[WildSense AI] ' + $prop + ' (PID ' + $procId + ') already exited') } } }; Remove-Item $pidFile -Force -ErrorAction SilentlyContinue"
exit /b 0
