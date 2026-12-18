"""Health-check response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class DatabaseHealth(BaseModel):
    """Status details for the SQLite persistence layer."""

    engine: str = "sqlite"
    status: Literal["ok", "error"]
    detail: str | None = None


class HealthResponse(BaseModel):
    """Standard payload returned by GET /api/health."""

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    environment: str
    timestamp: datetime
    database: DatabaseHealth
