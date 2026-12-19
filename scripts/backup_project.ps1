param(
    [string]$Destination = "",
    [switch]$IncludeVenvs
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

if (-not $Destination) {
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $Destination = Join-Path $RepoRoot "backups\wildsense_backup_$ts"
}

Write-Host "=== WildSense AI Backup ===" -ForegroundColor Cyan
Write-Host "Source     : $RepoRoot"
Write-Host "Destination: $Destination"

New-Item -ItemType Directory -Force -Path $Destination | Out-Null

# 1. Copy source, frontend, configs, models, sample media, docs, scripts, tests (excluding secrets like .env)
$copyItems = @(
    "backend",
    "configs",
    "models",
    "sample_inputs",
    "docs",
    "scripts",
    "tests",
    "requirements.txt",
    "README.md",
    ".env.example",
    "start_wildsense.bat",
    "stop_wildsense.bat"
)
foreach ($item in $copyItems) {
    $src = Join-Path $RepoRoot $item
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $Destination $item) -Recurse -Force
    }
}

# Frontend without node_modules
$FeDest = Join-Path $Destination "frontend"
New-Item -ItemType Directory -Force -Path $FeDest | Out-Null
foreach ($feItem in @("src", "dist", "package.json", "package-lock.json", "tsconfig.json", "vite.config.js", "index.html", ".env.example")) {
    $src = Join-Path $RepoRoot "frontend\$feItem"
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $FeDest $feItem) -Recurse -Force
    }
}

# 2. Consistent SQLite online backup (handles WAL cleanly)
$DbSrc = Join-Path $RepoRoot "data\wildsense.db"
$DbDestDir = Join-Path $Destination "data"
New-Item -ItemType Directory -Force -Path $DbDestDir | Out-Null
if (Test-Path $DbSrc) {
    $DbDest = Join-Path $DbDestDir "wildsense.db"
    & (Join-Path $RepoRoot ".venv\Scripts\python.exe") -c "import sqlite3; s=sqlite3.connect(r'$DbSrc'); d=sqlite3.connect(r'$DbDest'); s.backup(d); d.close(); s.close()"
    Write-Host "[OK] Consistent SQLite backup written to data\wildsense.db" -ForegroundColor Green
}

# 3. Dependency snapshots for all Python environments
$MetaDir = Join-Path $Destination "env_snapshots"
New-Item -ItemType Directory -Force -Path $MetaDir | Out-Null
if (Test-Path (Join-Path $RepoRoot ".venv\Scripts\python.exe")) {
    & (Join-Path $RepoRoot ".venv\Scripts\python.exe") -m pip freeze | Set-Content (Join-Path $MetaDir "venv_main_freeze.txt") -Encoding UTF8
}
if (Test-Path (Join-Path $RepoRoot ".venv_speciesnet\Scripts\python.exe")) {
    & (Join-Path $RepoRoot ".venv_speciesnet\Scripts\python.exe") -m pip freeze | Set-Content (Join-Path $MetaDir "venv_speciesnet_freeze.txt") -Encoding UTF8
}

# 4. Optional same-machine venv copy
if ($IncludeVenvs) {
    Write-Host "[INFO] Copying .venv and .venv_speciesnet (note: virtualenvs are typically not portable across machines)..." -ForegroundColor Yellow
    foreach ($v in @(".venv", ".venv_speciesnet")) {
        $vSrc = Join-Path $RepoRoot $v
        if (Test-Path $vSrc) {
            Copy-Item -Path $vSrc -Destination (Join-Path $Destination $v) -Recurse -Force
        }
    }
}

$manifest = @{
    created_at = (Get-Date -Format "o")
    source_root = $RepoRoot
    includes_venvs = [bool]$IncludeVenvs
    note = "Secrets (.env) excluded intentionally. Virtual environments are machine-specific; use env_snapshots/*.txt + frontend/package-lock.json when restoring on a different machine."
}
$manifest | ConvertTo-Json | Set-Content (Join-Path $Destination "backup_manifest.json") -Encoding UTF8
Write-Host "[OK] Backup complete: $Destination" -ForegroundColor Green
