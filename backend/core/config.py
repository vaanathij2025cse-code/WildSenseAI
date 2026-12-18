"""Centralized application configuration with environment variable support."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_env_file(env_path: Path) -> None:
    """Load key=value pairs from a .env file without overriding existing env vars."""
    if not env_path.is_file():
        return

    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    # Fallback parser when python-dotenv is not installed in the active environment.
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _resolve_path(value: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve a relative path against project root while preserving absolute overrides."""
    path = Path(value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse common boolean environment variable strings."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None, default: list[str]) -> list[str]:
    """Parse a comma-separated environment variable into a clean list of strings."""
    if not value:
        return list(default)
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or list(default)


def _resolve_sqlite_path() -> Path:
    """Determine the SQLite file path from SQLITE_DB_PATH or DATABASE_URL."""
    explicit_path = os.getenv("SQLITE_DB_PATH")
    if explicit_path:
        if explicit_path == ":memory:":
            return Path(":memory:")
        return _resolve_path(explicit_path)

    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url.startswith("sqlite:///"):
        raw_db = database_url.removeprefix("sqlite:///")
        if raw_db == ":memory:":
            return Path(":memory:")
        return _resolve_path(raw_db)

    return _resolve_path("data/wildsense.db")


class Settings(BaseModel):
    """Typed, centralized settings for the WildSense AI backend."""

    app_name: str = Field(default="WildSense AI")
    app_version: str = Field(default="0.1.0")
    environment: str = Field(default="development")
    debug: bool = Field(default=False)

    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_prefix: str = Field(default="/api")

    log_level: str = Field(default="INFO")
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    project_root: Path = Field(default=PROJECT_ROOT)
    sqlite_db_path: Path = Field(default_factory=lambda: _resolve_path("data/wildsense.db"))
    models_dir: Path = Field(default_factory=lambda: _resolve_path("models"))
    datasets_dir: Path = Field(default_factory=lambda: _resolve_path("datasets"))
    sample_inputs_dir: Path = Field(default_factory=lambda: _resolve_path("sample_inputs"))
    outputs_dir: Path = Field(default_factory=lambda: _resolve_path("outputs"))

    # Computer vision defaults
    yolo_model_path: Path = Field(default_factory=lambda: _resolve_path("models/yolo11n.pt"))
    cv_confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    cv_iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    cv_device: str = Field(default="auto")
    cv_imgsz: int = Field(default=640, ge=32)
    video_frame_stride: int = Field(default=5, ge=1)
    video_max_frames: int = Field(default=120, ge=1)
    video_tracker_iou_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    video_tracker_max_age: int = Field(default=5, ge=1)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize and validate logging level names."""
        normalized = value.strip().upper()
        allowed = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        if normalized not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(allowed)}, got {value!r}")
        return normalized

    @field_validator("api_prefix")
    @classmethod
    def normalize_api_prefix(cls, value: str) -> str:
        """Ensure API prefix always starts with a single leading slash without trailing slash."""
        cleaned = "/" + value.strip().strip("/")
        return "" if cleaned == "/" else cleaned

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        """Build Settings from environment variables and optional .env file."""
        _load_env_file(env_file or (PROJECT_ROOT / ".env"))

        default_cors = ["http://localhost:5173", "http://127.0.0.1:5173"]
        kwargs: dict[str, Any] = {
            "app_name": os.getenv("APP_NAME", "WildSense AI"),
            "app_version": os.getenv("APP_VERSION", "0.1.0"),
            "environment": os.getenv("APP_ENV", "development"),
            "debug": _parse_bool(os.getenv("DEBUG"), default=False),
            "api_host": os.getenv("API_HOST", "127.0.0.1"),
            "api_port": int(os.getenv("API_PORT", "8000")),
            "api_prefix": os.getenv("API_PREFIX", "/api"),
            "log_level": os.getenv("LOG_LEVEL", "INFO"),
            "cors_origins": _parse_csv(os.getenv("CORS_ORIGINS"), default_cors),
            "project_root": PROJECT_ROOT,
            "sqlite_db_path": _resolve_sqlite_path(),
            "models_dir": _resolve_path(os.getenv("MODELS_DIR", "models")),
            "datasets_dir": _resolve_path(os.getenv("DATASETS_DIR", "datasets")),
            "sample_inputs_dir": _resolve_path(os.getenv("SAMPLE_INPUTS_DIR", "sample_inputs")),
            "outputs_dir": _resolve_path(os.getenv("OUTPUTS_DIR", "outputs")),
            "yolo_model_path": _resolve_path(os.getenv("YOLO_MODEL_PATH", "models/yolo11n.pt")),
            "cv_confidence_threshold": float(os.getenv("CV_CONFIDENCE_THRESHOLD", "0.25")),
            "cv_iou_threshold": float(os.getenv("CV_IOU_THRESHOLD", "0.45")),
            "cv_device": os.getenv("CV_DEVICE", "auto").strip() or "auto",
            "cv_imgsz": int(os.getenv("CV_IMGSZ", "640")),
            "video_frame_stride": int(os.getenv("VIDEO_FRAME_STRIDE", "5")),
            "video_max_frames": int(os.getenv("VIDEO_MAX_FRAMES", "120")),
            "video_tracker_iou_threshold": float(os.getenv("VIDEO_TRACKER_IOU_THRESHOLD", "0.3")),
            "video_tracker_max_age": int(os.getenv("VIDEO_TRACKER_MAX_AGE", "5")),
        }
        return cls(**kwargs)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings.from_env()
