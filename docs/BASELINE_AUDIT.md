# Baseline audit · 20 December 2026

## Scope and provenance

Reviewed the 121 tracked paths of local `main` at `5b170bf1265a8f19cb8dea7081f93c5666d3bbf3` (also local origin/main). The checkout was clean. No fetch or push. Created `feature/beyond-the-canopy` from that commit. Work covers the API, engines, services, repositories, schemas, configuration, frontend, test suite, scripts, dependency files and documentation. The three ignored asset trees had only placeholders. The official PDF was absent. [Requirement mapping](REQUIREMENTS_MATRIX.md) uses the full two-page text supplied by the user.

Commands below use PowerShell in the repository root unless indicated. Python 3.11.9, Node 26.13.1 and npm 11.20.0 on Windows. Network access was limited to approved dependency installation from PyPI and npm. No model download, cloud inference or paid training.

```powershell
git status -sb
git branch -avv
git remote -v
git rev-parse HEAD
git ls-files
Test-Path docs/PS2_1.pdf
git switch -c feature/beyond-the-canopy
```

## Installation and recovery

- System Python 3.13.15 ran `python -m pytest -q` with seven collection errors. Missing modules included librosa and soundfile. A diagnostic retry with `python -m pytest -q -p no:cacheprovider --continue-on-collection-errors --tb=short` also encountered Windows temporary-directory permissions. Those attempts are not the isolated test results below.
- `uv venv --offline --python 3.11 .venv` succeeded with local cache access. `uv pip install --offline -r requirements.txt` failed with FastAPI absent from cache. The first registry install used `uv pip install --python .venv\Scripts\python.exe -r requirements.txt httpx`. An interim consistency check while torch was copying exposed backports.strenum 1.3.1 declaring Python <3.11. Matched the existing 1.2.8 lock pin. Starlette 1.11.2 prefers httpx2 for TestClient, so requirements now explicitly include that client. The exploratory httpx and httpcore remained in the environment.
- `uv pip install --python .venv\Scripts\python.exe -r requirements.txt` resolved 76 packages. `uv pip check --python .venv\Scripts\python.exe --offline` found all 78 installed packages compatible. FastAPI 0.168.3, pytest 9.2.0, torch 2.16.0 and ai-edge-litert 2.5.0. No separate SpeciesNet installation or full frozen-lock replay.
- In `frontend/`, `npm.cmd run build` initially lacked Vite and `npm.cmd ci --offline --no-audit --no-fund` reported ENOTCACHED for victory-vendor. `npm.cmd ci --no-audit --no-fund --fetch-retries=1` installed 127 packages with an esbuild install-script warning. After sandbox EPERM on spawning esbuild, Vite ran with subprocess access.

## Reproduction

```powershell
$env:YOLO_OFFLINE="true"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\.venv\Scripts\python.exe -m pytest tests -q -rs --tb=short
Push-Location frontend
npm.cmd run build
.\node_modules\.bin\tsc.cmd --noEmit
Pop-Location
.\.venv\Scripts\python.exe scripts/check_offline_readiness.py
.\start_wildsense.bat --no-browser
.\stop_wildsense.bat
```

- Two isolated runs each had 41 passed, 13 skipped and one failure. Reproduced with `.\.venv\Scripts\python.exe -m pytest tests/test_audio.py::test_audio_api_routes_registered_under_configured_prefix -q --tb=short --disable-warnings`. A seven-byte WAV reached audioread. The still-open temporary file raised WinError 32 during cleanup and masked the invalid-media HTTP 400. Added a check for WAV inputs shorter than the 12-byte container header before decoding in backend/preprocessing/audio.py. No test edits or new skips.
- Regression after the fix exited 0 with **42 passed, 13 skipped, 5 warnings** in 18.53 seconds. Warnings came from corrupt-audio fallback and deprecated decoder dependencies. Missing fixtures account for analytics (1), audio (3), BirdNET (3), fusion (1), vision (4) and wildlife (1) skips. Some tests also conditionally omit real inference branches when media are absent.
- Frontend passed twice for both build and type checking. Vite 6.4.6 transformed 2,883 modules. The minified JS bundle was 881.94 kB (255.00 kB gzip), above the 500 kB warning threshold. All nine page components remain registered via frontend/src/App.tsx and navigation configuration. No browser interaction test.
- System Python readiness during setup reported 13/31. Final isolated readiness exited 1 with **18/31 passed**. All twelve module imports, main interpreter, both configs, both frontend checks and SQLite passed. Eleven model assets, the worker environment and media count failed. There were zero samples. The presence check can pass with incomplete node_modules and does not check the separate SpeciesNet classifier labels. No `--verify-inference` without inputs and weights.
- Startup initially lacked dist and six required files. After build, preflight still exited 1 because YOLO weights, YAMNet model and map, BirdNET audio model and labels, and SpeciesNet info.json were absent. The missing worker is a warning in the batch preflight. Stop exited 0 without a PID file. Live process launch, browser opening and shutdown remain unverified. The stop script trusts PID ownership, so inspect stale PID records before use.
- CI runs the suite on Windows with a clean checkout and builds and type-checks the frontend on Linux. No model acquisition step. Hosted Actions was not run.

## Factory and database probe

```powershell
$env:SQLITE_DB_PATH='data/baseline-check.db'
@'
from backend.main import create_app
from fastapi.testclient import TestClient
from backend.core.database import get_db_connection
app = create_app()
paths = app.openapi()['paths']
print(len(paths), sum(map(len,paths.values())), sorted(paths))
for i in range(2):
    with TestClient(app) as c:
        print([c.get(p).status_code for p in ['/api/health','/','/observations','/api/missing']])
        with get_db_connection(app.state.settings.sqlite_db_path) as db:
            print(db.execute("select count(*) from sqlite_master where type='table' and name not like 'sqlite_%'").fetchone()[0], *[db.execute('pragma '+k).fetchone()[0] for k in ['journal_mode','foreign_keys','integrity_check','user_version']])
'@ | .\.venv\Scripts\python.exe -
```

The existing factory registers 12 routers with 35 operations on 32 OpenAPI paths. These cover health, vision, audio, BirdNET, fusion, wildlife, analytics, observations, alerts, rules, dashboard and media. The root and SPA fallback are outside OpenAPI. Both TestClient lifespans returned 200, 200, 200, 404 in probe order. Both reported 10 user tables, WAL, foreign keys enabled, integrity ok and user_version 0. The initializer uses CREATE IF NOT EXISTS. No migration runner or ALTER sequence was found. A successful health query alone only establishes connectivity. Older incompatible table layouts need a separate migration plan.

## Configuration, provenance and limitations

```powershell
git check-ignore -v .env frontend/.env .env.production frontend/.env.staging .env.example frontend/.env.example
git ls-files models sample_inputs datasets
git grep -i -l -E '(api[_-]?key|password|secret|bearer |BEGIN .*PRIVATE KEY)' -- backend frontend/src configs scripts .env.example frontend/.env.example
git diff --check
```

Only .gitkeep files are tracked in the asset roots. Both environment templates are tracked. Extended ignores to cover environment-specific files at both levels and kept examples visible. The focused grep matched backup-script comments about secrets. No embedded credentials or runtime API key requirement identified in these paths. This is a working-tree review, not a historical secret scan. Browser settings are public. CORS does not provide authentication. Keep the service local and review backups for sensitive data.

[Inventory](MODEL_INVENTORY.md) notices cover YOLO11n, MegaDetector, SpeciesNet, YAMNet and BirdNET v2.4, including separate code and weight terms. Upstream terms and actual files were not independently checked. Eleven of twelve historical hashes have 64 hexadecimal digits. BirdNET meta-model has 65. No trusted replacement or sample/dataset hash manifest was available. See [restoration steps](ASSET_RESTORATION.md).

[Matrix](REQUIREMENTS_MATRIX.md) has 52 local rows including cross-cutting objectives and evaluation. Seven present, 35 partial, three gaps and seven unmeasured. Scores and field performance remain unknown.
