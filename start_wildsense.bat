@echo off
setlocal enabledelayedexpansion

set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"
cd /d "%REPO_ROOT%"

if not exist "logs" mkdir "logs"
if not exist "data" mkdir "data"

echo [WildSense AI] Running offline environment check...
powershell -NoProfile -ExecutionPolicy Bypass -File "%REPO_ROOT%\scripts\check_environment.ps1"
if errorlevel 1 (
    echo [ERROR] Pre-flight check failed. Startup aborted without installing or downloading assets.
    exit /b 1
)

echo [WildSense AI] Starting offline backend + SPA server on http://127.0.0.1:8000 ...
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$repo = '%REPO_ROOT%'; $py = Join-Path $repo '.venv\Scripts\python.exe'; $outLog = Join-Path $repo 'logs\wildsense_backend.out.log'; $errLog = Join-Path $repo 'logs\wildsense_backend.err.log'; $p = Start-Process -FilePath $py -ArgumentList '-m','uvicorn','backend.main:app','--host','127.0.0.1','--port','8000' -WorkingDirectory $repo -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru; $pids = @{ backend_pid = $p.Id; host = '127.0.0.1'; port = 8000; started_at = (Get-Date -Format 'o') }; $pids | ConvertTo-Json | Set-Content (Join-Path $repo 'data\wildsense_pids.json') -Encoding UTF8; Write-Host ('Started uvicorn PID ' + $p.Id)"
if errorlevel 1 (
    echo [ERROR] Failed to launch uvicorn backend process.
    exit /b 1
)

echo [WildSense AI] Waiting for http://127.0.0.1:8000/api/health readiness...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ready = $false; for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.status -eq 'ok') { $ready = $true; break } } catch {}; Start-Sleep -Seconds 1 }; if (-not $ready) { Write-Host '[ERROR] Backend failed to become healthy within 30s. Check logs\wildsense_backend.err.log.' -ForegroundColor Red; exit 1 }; Write-Host '[OK] WildSense AI is healthy at http://127.0.0.1:8000' -ForegroundColor Green"
if errorlevel 1 (
    call "%REPO_ROOT%\stop_wildsense.bat"
    exit /b 1
)

if /i "%1"=="--no-browser" goto :done
start "" "http://127.0.0.1:8000"

:done
echo [WildSense AI] Startup complete. Logs: logs\wildsense_backend.out.log ^& logs\wildsense_backend.err.log
echo [WildSense AI] Run stop_wildsense.bat to cleanly stop WildSense processes.
exit /b 0
