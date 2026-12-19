param(
    [switch]$AllowRunningBackend
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== WildSense AI Environment Pre-Flight Check ===" -ForegroundColor Cyan
Write-Host "Repository: $RepoRoot"

$failures = @()

# 1. Python environments
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$SpeciesNetPy = Join-Path $RepoRoot ".venv_speciesnet\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) { $failures += "Missing main Python environment: .venv\Scripts\python.exe" }
if (-not (Test-Path $SpeciesNetPy)) { Write-Host "[WARN] Optional .venv_speciesnet not found (SpeciesNet isolated worker unavailable)." -ForegroundColor Yellow }

# 2. Node.js & Frontend build
$NodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $NodeCmd) { $failures += "Node.js not found in PATH." }
if (-not (Test-Path (Join-Path $RepoRoot "frontend\node_modules"))) { $failures += "Missing frontend\node_modules. Run 'npm install' inside frontend\." }
if (-not (Test-Path (Join-Path $RepoRoot "frontend\dist\index.html"))) { $failures += "Missing frontend\dist\index.html. Run 'npm run build' inside frontend\." }

# 3. Required local model assets
$requiredPaths = @(
    "models\yolo11n.pt",
    "models\yamnet\yamnet.tflite",
    "models\yamnet\yamnet_class_map.csv",
    "models\birdnet\audio-model.tflite",
    "models\birdnet\en_us.txt",
    "models\speciesnet\info.json",
    "configs\label_mapping.json",
    "configs\decision_rules.json"
)
foreach ($rel in $requiredPaths) {
    if (-not (Test-Path (Join-Path $RepoRoot $rel))) {
        $failures += "Missing required asset: $rel"
    }
}

# 4. Port conflict check on 127.0.0.1:8000
if (-not $AllowRunningBackend) {
    $inUse = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
    if ($inUse) {
        $pids = ($inUse | Select-Object -ExpandProperty OwningProcess -Unique) -join ", "
        $failures += "Port 8000 is already in use by PID(s): $pids. Stop existing server or run stop_wildsense.bat."
    }
}

if ($failures.Count -gt 0) {
    Write-Host "`n[FAIL] Environment check failed:" -ForegroundColor Red
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Red }
    exit 1
}

Write-Host "[OK] All environments, model weights, configs, and frontend dist are ready." -ForegroundColor Green
exit 0
