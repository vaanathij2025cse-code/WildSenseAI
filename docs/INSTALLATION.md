# Install WildSense AI

Start at the repository root on Windows with Git, uv, a 64-bit Python 3.11 interpreter and Node with npm. Tested with Python 3.11.9, Node 26.13.1 and npm 11.20.0. Allow network access for dependency installation or supply populated caches. In PowerShell run

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
Push-Location frontend
npm.cmd ci --no-audit --no-fund
.\node_modules\.bin\tsc.cmd --noEmit
npm.cmd run build
Pop-Location
.\.venv\Scripts\python.exe scripts/check_readiness.py
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Use requirements.txt for 3.11. The historical lock includes packages requiring newer Python. These versions can resolve differently over time. For the cached installation add `--offline` to uv pip install and npm ci. Rebuild after changing the client. Stop with Ctrl+C. If 8000 is busy choose 8010 and change the URLs accordingly.

Open http://127.0.0.1:8000/ and http://127.0.0.1:8000/docs. The server creates its local SQLite store on startup. Check http://127.0.0.1:8000/api/health for application and database status. Use a writable checkout. No cloud account or token is needed at runtime.

A clone ships code and aggregate reports. Read [the results](../evaluation/results/final_summary.json) immediately. A healthy server can still have missing models, no local examples and no official plan. Check the inventory above, `/api/v1/discovery/representation-status`, `/api/v1/ghost/status` and `/api/v1/research/status`. A 503 on the pilot demo with missing assets is expected. Follow [asset restoration](ASSET_RESTORATION.md) before a live demonstration. Run locally on a trusted machine. No public hosting configuration is supplied.
