# WildSense AI

A modular multimodal wildlife intelligence platform foundation built with **Python 3.11+**, **FastAPI**, **React + Vite**, and **SQLite**.

> **Current Phase:** Project foundation only (architecture, centralized configuration, logging, SQLite connectivity, canonical `DetectionEvent` Pydantic schema, `/api/health`, React + Vite shell, and tests). No AI models or mock detections are implemented yet.

## Project Structure

```text
WildSense-AI/
├── backend/
│   ├── api/
│   │   └── routes/
│   │       └── health.py        # GET /api/health endpoint
│   ├── core/
│   │   ├── config.py            # Centralized env-backed Settings
│   │   ├── database.py          # SQLite connection & health utilities
│   │   └── logging_config.py    # Centralized logging setup
│   ├── decision/                # Future fusion, rules, and alerting
│   ├── engines/                 # Future AI model inference adapters
│   ├── preprocessing/           # Future media & sensor preprocessing
│   ├── schemas/
│   │   ├── detection.py         # Canonical DetectionEvent Pydantic schema
│   │   └── health.py            # HealthResponse & DatabaseHealth schemas
│   ├── services/                # Future orchestration & persistence services
│   └── main.py                  # FastAPI app factory & lifespan hooks
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   └── HealthBadge.jsx  # Live backend health indicator
│   │   ├── pages/
│   │   │   └── DashboardPage.jsx
│   │   ├── services/
│   │   │   └── apiClient.js     # API client wrapper for /api/*
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── models/                      # Local model weights (gitignored except .gitkeep)
├── datasets/                    # Local datasets (gitignored except .gitkeep)
├── sample_inputs/               # Sample test media (gitignored except .gitkeep)
├── tests/                       # Pytest suite
├── docs/
│   └── architecture.md          # Modular design notes
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Windows Setup Instructions (PowerShell)

### Prerequisites
- **Python 3.11** (or compatible 3.11+ interpreter)
- **Node.js 18+** and **npm**

### 1. Backend Setup

From the repository root (`WildSense-AI`):

```powershell
# Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install backend dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Configure environment variables
Copy-Item .env.example .env
```

Start the FastAPI backend:

```powershell
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Verify the health endpoint in another PowerShell terminal or browser:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup (React + Vite)

In a new PowerShell terminal:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies `/api/*` requests to `http://127.0.0.1:8000` by default.

### 3. Running Tests

From the repository root with your virtual environment active:

```powershell
pytest -v
```
