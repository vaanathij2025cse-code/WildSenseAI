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
    dataset_max_rows: int = Field(default=5000, ge=1, le=50000)
    dataset_manifest_bytes: int = Field(default=4194304, ge=1, le=33554432)
    dataset_file_bytes: int = Field(default=33554432, ge=1, le=134217728)
    dataset_batch_bytes: int = Field(default=536870912, ge=1, le=4294967296)
    dataset_max_pixels: int = Field(default=20000000, ge=1, le=50000000)
    dataset_max_frames: int = Field(default=14400000, ge=1, le=50000000)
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

    # Acoustic intelligence defaults (Phase 3)
    audio_analysis_mode: str = Field(default="auto")
    acoustic_model_path: Path | None = Field(default=None)
    yamnet_model_path: Path = Field(
        default_factory=lambda: _resolve_path("models/yamnet/yamnet.tflite")
    )
    yamnet_class_map_path: Path = Field(
        default_factory=lambda: _resolve_path("models/yamnet/yamnet_class_map.csv")
    )
    audio_confidence_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    audio_top_k: int = Field(default=3, ge=1, le=20)
    audio_target_sample_rate: int = Field(default=16000, ge=1000, le=192000)
    audio_segment_duration_sec: float = Field(default=5.0, gt=0.0, le=300.0)
    audio_normalize: bool = Field(default=False)
    audio_n_mfcc: int = Field(default=13, ge=1, le=64)
    audio_n_mels: int = Field(default=40, ge=8, le=256)
    audio_silence_rms_threshold: float = Field(default=1e-4, ge=0.0, le=1.0)

    # Multimodal fusion defaults (Phase 4)
    fusion_time_window_sec: float = Field(default=10.0, gt=0.0)
    fusion_max_distance_meters: float = Field(default=100.0, gt=0.0)
    fusion_min_model_score: float = Field(default=0.25, ge=0.0, le=1.0)
    fusion_label_mapping_path: Path = Field(
        default_factory=lambda: _resolve_path("configs/label_mapping.json")
    )

    # Wildlife species recognition defaults (Phase 5A: Google SpeciesNet)
    speciesnet_enabled: bool = Field(default=True)
    speciesnet_model_path: Path = Field(
        default_factory=lambda: _resolve_path("models/speciesnet")
    )
    speciesnet_device: str = Field(default="auto")
    speciesnet_confidence_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    speciesnet_top_k: int = Field(default=5, ge=1, le=20)
    speciesnet_python_path: Path = Field(
        default_factory=lambda: _resolve_path(".venv_speciesnet/Scripts/python.exe")
    )

    # Avian acoustic species recognition defaults (Phase 5B: BirdNET V2.4)
    birdnet_enabled: bool = Field(default=True)
    birdnet_model_path: Path = Field(
        default_factory=lambda: _resolve_path("models/birdnet/audio-model.tflite")
    )
    birdnet_labels_path: Path = Field(
        default_factory=lambda: _resolve_path("models/birdnet/en_us.txt")
    )
    birdnet_meta_model_path: Path = Field(
        default_factory=lambda: _resolve_path("models/birdnet/meta-model.tflite")
    )
    birdnet_confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    birdnet_top_k: int = Field(default=5, ge=1, le=25)
    birdnet_sensitivity: float = Field(default=1.0, ge=0.5, le=1.5)
    birdnet_meta_threshold: float = Field(default=0.03, ge=0.0, le=1.0)
    birdnet_sample_rate: int = Field(default=48000, ge=8000, le=192000)
    birdnet_segment_sec: float = Field(default=3.0, gt=0.0, le=60.0)
    birdnet_overlap_sec: float = Field(default=0.0, ge=0.0, lt=3.0)

    # Advanced ML & biodiversity analytics defaults (Phase 6A)
    analytics_models_dir: Path = Field(
        default_factory=lambda: _resolve_path("models/analytics")
    )
    analytics_min_anomaly_samples: int = Field(default=12, ge=3, le=10000)
    analytics_anomaly_contamination: float = Field(default=0.05, gt=0.0, le=0.5)
    analytics_anomaly_random_state: int = Field(default=42)
    analytics_cluster_eps: float = Field(default=0.35, gt=0.0, le=2.0)
    analytics_cluster_min_samples: int = Field(default=2, ge=1, le=100)

    # Persistent decision rules & alert defaults (Phase 6B)
    decision_rules_path: Path = Field(
        default_factory=lambda: _resolve_path("configs/decision_rules.json")
    )

    # BioNovel Open-Set Discovery Engine defaults (Phase 3)
    discovery_policy_version: str = Field(default="provisional-uncalibrated-v1")
    discovery_calibration_status: str = Field(default="uncalibrated")
    discovery_known_species_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    discovery_known_species_margin: float = Field(default=0.10, ge=0.0, le=1.0)
    discovery_biological_evidence_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    discovery_environmental_noise_confidence: float = Field(default=0.40, ge=0.0, le=1.0)
    discovery_novelty_similarity_threshold: float = Field(default=0.60, ge=-1.0, le=1.0)
    discovery_anomaly_score_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    discovery_min_image_dim: int = Field(default=32, ge=16, le=4096)
    discovery_require_reference_for_novelty: bool = Field(default=True)
    discovery_require_reference_for_known: bool = Field(default=False)

    # Adaption AI & Scientific Investigation Copilot defaults (Phase 4)
    adaption_api_key: str | None = Field(default=None, repr=False)
    adaption_api_base_url: str = Field(default="https://api.prod.adaptionlabs.ai")
    adaption_dataset_dir: Path = Field(
        default_factory=lambda: _resolve_path("datasets/adaption_reasoning")
    )
    adaption_evaluation_path: Path = Field(
        default_factory=lambda: _resolve_path("evaluation/results/adaption_evaluation.json")
    )
    adaption_timeout_sec: float = Field(default=60.0, gt=0.0, le=600.0)
    research_min_similarity: float = Field(default=0.12, gt=0, le=1)

    # Ghost Population bonus mission defaults (Phase 4A)
    ghost_population_dir: Path = Field(
        default_factory=lambda: _resolve_path("datasets/ghost_population")
    )
    ghost_population_zip_path: Path = Field(
        default_factory=lambda: _resolve_path(
            "datasets/ghost_population/raw/PS2_THE_GHOST_POPULATION_Datasets_Final.zip"
        )
    )
    ghost_population_processed_dir: Path = Field(
        default_factory=lambda: _resolve_path("datasets/ghost_population/processed")
    )
    ghost_population_data_quality_path: Path = Field(
        default_factory=lambda: _resolve_path("evaluation/results/ghost_data_quality.json")
    )
    ghost_population_baseline_path: Path = Field(
        default_factory=lambda: _resolve_path("evaluation/results/ghost_naive_baseline.json")
    )
    ghost_max_zip_bytes: int = Field(default=52428800, ge=1024, le=536870912)
    ghost_max_uncompressed_bytes: int = Field(default=104857600, ge=1024, le=1073741824)
    ghost_max_files: int = Field(default=20, ge=1, le=100)
    ghost_max_csv_rows: int = Field(default=250000, ge=1, le=2000000)
    ghost_models_dir: Path = Field(
        default_factory=lambda: _resolve_path("models/ghost_population")
    )
    ghost_optimization_config_path: Path = Field(
        default_factory=lambda: _resolve_path("configs/ghost_optimization.json")
    )
    ghost_eval_dir: Path = Field(
        default_factory=lambda: _resolve_path("evaluation/results")
    )

    @field_validator("audio_analysis_mode")
    @classmethod
    def validate_audio_analysis_mode(cls, value: str) -> str:
        """Normalize and validate acoustic analysis mode selection."""
        normalized = value.strip().lower()
        allowed = {"auto", "yamnet", "birdnet", "combined", "signal_baseline"}
        if normalized not in allowed:
            raise ValueError(
                f"AUDIO_ANALYSIS_MODE must be one of {sorted(allowed)}, got {value!r}"
            )
        return normalized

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
            **{
                key: int(os.environ[key.upper()])
                for key in (
                    "dataset_max_rows", "dataset_manifest_bytes", "dataset_file_bytes",
                    "dataset_batch_bytes", "dataset_max_pixels", "dataset_max_frames",
                )
                if key.upper() in os.environ
            },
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
            "audio_analysis_mode": os.getenv("AUDIO_ANALYSIS_MODE", "auto").strip() or "auto",
            "acoustic_model_path": (
                _resolve_path(os.getenv("AUDIO_MODEL_PATH", "").strip())
                if os.getenv("AUDIO_MODEL_PATH", "").strip()
                else None
            ),
            "yamnet_model_path": _resolve_path(
                os.getenv("YAMNET_MODEL_PATH", "models/yamnet/yamnet.tflite")
            ),
            "yamnet_class_map_path": _resolve_path(
                os.getenv("YAMNET_CLASS_MAP_PATH", "models/yamnet/yamnet_class_map.csv")
            ),
            "audio_confidence_threshold": float(
                os.getenv("AUDIO_CONFIDENCE_THRESHOLD", "0.20")
            ),
            "audio_top_k": int(os.getenv("AUDIO_TOP_K", "3")),
            "audio_target_sample_rate": int(os.getenv("AUDIO_TARGET_SAMPLE_RATE", "16000")),
            "audio_segment_duration_sec": float(os.getenv("AUDIO_SEGMENT_DURATION_SEC", "5.0")),
            "audio_normalize": _parse_bool(os.getenv("AUDIO_NORMALIZE"), default=False),
            "audio_n_mfcc": int(os.getenv("AUDIO_N_MFCC", "13")),
            "audio_n_mels": int(os.getenv("AUDIO_N_MELS", "40")),
            "audio_silence_rms_threshold": float(
                os.getenv("AUDIO_SILENCE_RMS_THRESHOLD", "0.0001")
            ),
            "fusion_time_window_sec": float(os.getenv("FUSION_TIME_WINDOW_SEC", "10.0")),
            "fusion_max_distance_meters": float(
                os.getenv("FUSION_MAX_DISTANCE_METERS", "100.0")
            ),
            "fusion_min_model_score": float(os.getenv("FUSION_MIN_MODEL_SCORE", "0.25")),
            "fusion_label_mapping_path": _resolve_path(
                os.getenv("FUSION_LABEL_MAPPING_PATH", "configs/label_mapping.json")
            ),
            "speciesnet_enabled": _parse_bool(os.getenv("SPECIESNET_ENABLED"), default=True),
            "speciesnet_model_path": _resolve_path(
                os.getenv("SPECIESNET_MODEL_PATH", "models/speciesnet")
            ),
            "speciesnet_device": os.getenv("SPECIESNET_DEVICE", "auto").strip() or "auto",
            "speciesnet_confidence_threshold": float(
                os.getenv("SPECIESNET_CONFIDENCE_THRESHOLD", "0.20")
            ),
            "speciesnet_top_k": int(os.getenv("SPECIESNET_TOP_K", "5")),
            "speciesnet_python_path": _resolve_path(
                os.getenv("SPECIESNET_PYTHON_PATH", ".venv_speciesnet/Scripts/python.exe")
            ),
            "birdnet_enabled": _parse_bool(os.getenv("BIRDNET_ENABLED"), default=True),
            "birdnet_model_path": _resolve_path(
                os.getenv("BIRDNET_MODEL_PATH", "models/birdnet/audio-model.tflite")
            ),
            "birdnet_labels_path": _resolve_path(
                os.getenv("BIRDNET_LABELS_PATH", "models/birdnet/en_us.txt")
            ),
            "birdnet_meta_model_path": _resolve_path(
                os.getenv("BIRDNET_META_MODEL_PATH", "models/birdnet/meta-model.tflite")
            ),
            "birdnet_confidence_threshold": float(
                os.getenv("BIRDNET_CONFIDENCE_THRESHOLD", "0.25")
            ),
            "birdnet_top_k": int(os.getenv("BIRDNET_TOP_K", "5")),
            "birdnet_sensitivity": float(os.getenv("BIRDNET_SENSITIVITY", "1.0")),
            "birdnet_meta_threshold": float(os.getenv("BIRDNET_META_THRESHOLD", "0.03")),
            "birdnet_sample_rate": int(os.getenv("BIRDNET_SAMPLE_RATE", "48000")),
            "birdnet_segment_sec": float(os.getenv("BIRDNET_SEGMENT_SEC", "3.0")),
            "birdnet_overlap_sec": float(os.getenv("BIRDNET_OVERLAP_SEC", "0.0")),
            "analytics_models_dir": _resolve_path(
                os.getenv("ANALYTICS_MODELS_DIR", "models/analytics")
            ),
            "analytics_min_anomaly_samples": int(
                os.getenv("ANALYTICS_MIN_ANOMALY_SAMPLES", "12")
            ),
            "analytics_anomaly_contamination": float(
                os.getenv("ANALYTICS_ANOMALY_CONTAMINATION", "0.05")
            ),
            "analytics_anomaly_random_state": int(
                os.getenv("ANALYTICS_ANOMALY_RANDOM_STATE", "42")
            ),
            "analytics_cluster_eps": float(os.getenv("ANALYTICS_CLUSTER_EPS", "0.35")),
            "analytics_cluster_min_samples": int(
                os.getenv("ANALYTICS_CLUSTER_MIN_SAMPLES", "2")
            ),
            "decision_rules_path": _resolve_path(
                os.getenv("DECISION_RULES_PATH", "configs/decision_rules.json")
            ),
            "discovery_policy_version": (
                os.getenv("DISCOVERY_POLICY_VERSION", "provisional-uncalibrated-v1").strip()
                or "provisional-uncalibrated-v1"
            ),
            "discovery_calibration_status": (
                os.getenv("DISCOVERY_CALIBRATION_STATUS", "uncalibrated").strip() or "uncalibrated"
            ),
            "discovery_known_species_confidence": float(
                os.getenv("DISCOVERY_KNOWN_SPECIES_CONFIDENCE", "0.50")
            ),
            "discovery_known_species_margin": float(
                os.getenv("DISCOVERY_KNOWN_SPECIES_MARGIN", "0.10")
            ),
            "discovery_biological_evidence_confidence": float(
                os.getenv("DISCOVERY_BIOLOGICAL_EVIDENCE_CONFIDENCE", "0.35")
            ),
            "discovery_environmental_noise_confidence": float(
                os.getenv("DISCOVERY_ENVIRONMENTAL_NOISE_CONFIDENCE", "0.40")
            ),
            "discovery_novelty_similarity_threshold": float(
                os.getenv("DISCOVERY_NOVELTY_SIMILARITY_THRESHOLD", "0.60")
            ),
            "discovery_anomaly_score_threshold": float(
                os.getenv("DISCOVERY_ANOMALY_SCORE_THRESHOLD", "0.60")
            ),
            "discovery_min_image_dim": int(os.getenv("DISCOVERY_MIN_IMAGE_DIM", "32")),
            "discovery_require_reference_for_novelty": _parse_bool(
                os.getenv("DISCOVERY_REQUIRE_REFERENCE_FOR_NOVELTY"), default=True
            ),
            "discovery_require_reference_for_known": _parse_bool(
                os.getenv("DISCOVERY_REQUIRE_REFERENCE_FOR_KNOWN"), default=False
            ),
            "adaption_api_key": (os.getenv("ADAPTION_API_KEY") or "").strip() or None,
            "adaption_api_base_url": (
                os.getenv("ADAPTION_API_BASE_URL", "https://api.prod.adaptionlabs.ai")
                .strip()
                .rstrip("/")
                or "https://api.prod.adaptionlabs.ai"
            ),
            "adaption_dataset_dir": _resolve_path(
                os.getenv("ADAPTION_DATASET_DIR", "datasets/adaption_reasoning")
            ),
            "adaption_evaluation_path": _resolve_path(
                os.getenv("ADAPTION_EVALUATION_PATH", "evaluation/results/adaption_evaluation.json")
            ),
            "adaption_timeout_sec": float(os.getenv("ADAPTION_TIMEOUT_SEC", "60.0")),
            "research_min_similarity": float(os.getenv("RESEARCH_MIN_SIMILARITY", "0.12")),
            "ghost_population_dir": _resolve_path(
                os.getenv("GHOST_POPULATION_DIR", "datasets/ghost_population")
            ),
            "ghost_population_zip_path": _resolve_path(
                os.getenv(
                    "GHOST_POPULATION_ZIP_PATH",
                    "datasets/ghost_population/raw/PS2_THE_GHOST_POPULATION_Datasets_Final.zip",
                )
            ),
            "ghost_population_processed_dir": _resolve_path(
                os.getenv("GHOST_POPULATION_PROCESSED_DIR", "datasets/ghost_population/processed")
            ),
            "ghost_population_data_quality_path": _resolve_path(
                os.getenv(
                    "GHOST_POPULATION_DATA_QUALITY_PATH",
                    "evaluation/results/ghost_data_quality.json",
                )
            ),
            "ghost_population_baseline_path": _resolve_path(
                os.getenv(
                    "GHOST_POPULATION_BASELINE_PATH",
                    "evaluation/results/ghost_naive_baseline.json",
                )
            ),
            "ghost_max_zip_bytes": int(os.getenv("GHOST_MAX_ZIP_BYTES", "52428800")),
            "ghost_max_uncompressed_bytes": int(
                os.getenv("GHOST_MAX_UNCOMPRESSED_BYTES", "104857600")
            ),
            "ghost_max_files": int(os.getenv("GHOST_MAX_FILES", "20")),
            "ghost_max_csv_rows": int(os.getenv("GHOST_MAX_CSV_ROWS", "250000")),
            "ghost_models_dir": _resolve_path(
                os.getenv("GHOST_MODELS_DIR", "models/ghost_population")
            ),
            "ghost_optimization_config_path": _resolve_path(
                os.getenv("GHOST_OPTIMIZATION_CONFIG_PATH", "configs/ghost_optimization.json")
            ),
            "ghost_eval_dir": _resolve_path(
                os.getenv("GHOST_EVAL_DIR", "evaluation/results")
            ),
        }
        return cls(**kwargs)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings.from_env()
