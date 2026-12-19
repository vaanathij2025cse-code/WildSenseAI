"""SQLite database initialization, Phase 6B persistent schema, and health check utilities."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger("wildsense.database")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sensor_zones (
    zone_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    description TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_sessions (
    session_id TEXT PRIMARY KEY,
    source_pipeline TEXT NOT NULL,
    sensor_id TEXT,
    sensor_zone TEXT,
    capture_timestamp TEXT,
    upload_timestamp TEXT NOT NULL,
    request_fingerprint TEXT,
    context_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_zone ON analysis_sessions (sensor_zone);
CREATE INDEX IF NOT EXISTS idx_sessions_capture ON analysis_sessions (capture_timestamp);

CREATE TABLE IF NOT EXISTS media_assets (
    media_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES analysis_sessions(session_id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    modality TEXT NOT NULL,
    sha256 TEXT,
    byte_size INTEGER,
    disk_path TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_media_session ON media_assets (session_id);

CREATE TABLE IF NOT EXISTS detection_events (
    event_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES analysis_sessions(session_id) ON DELETE CASCADE,
    modality TEXT NOT NULL,
    label TEXT NOT NULL,
    species TEXT,
    taxon_rank TEXT,
    confidence REAL NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT,
    source TEXT NOT NULL,
    capture_timestamp TEXT,
    upload_timestamp TEXT NOT NULL,
    sensor_id TEXT,
    sensor_zone TEXT,
    latitude REAL,
    longitude REAL,
    count INTEGER,
    event_json TEXT NOT NULL,
    dedup_key TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_det_session ON detection_events (session_id);
CREATE INDEX IF NOT EXISTS idx_det_species ON detection_events (species);
CREATE INDEX IF NOT EXISTS idx_det_zone ON detection_events (sensor_zone);

CREATE TABLE IF NOT EXISTS observations (
    observation_id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES analysis_sessions(session_id) ON DELETE SET NULL,
    origin_type TEXT NOT NULL,
    modalities_json TEXT NOT NULL,
    primary_modality TEXT NOT NULL,
    canonical_label TEXT NOT NULL,
    model_species TEXT,
    model_common_name TEXT,
    model_taxon_rank TEXT,
    corrected_species TEXT,
    corrected_common_name TEXT,
    corrected_taxon_rank TEXT,
    effective_species TEXT,
    effective_label TEXT NOT NULL,
    effective_taxon_rank TEXT,
    evidence_relationship TEXT NOT NULL,
    evidence_strength TEXT NOT NULL,
    max_confidence REAL NOT NULL,
    model_scores_json TEXT NOT NULL DEFAULT '{}',
    model_name TEXT NOT NULL,
    model_version TEXT,
    capture_timestamp TEXT,
    upload_timestamp TEXT NOT NULL,
    sensor_id TEXT,
    sensor_zone TEXT,
    latitude REAL,
    longitude REAL,
    source_media_ref TEXT,
    source_event_ids_json TEXT NOT NULL DEFAULT '[]',
    dedup_key TEXT UNIQUE,
    verification_status TEXT NOT NULL DEFAULT 'unverified',
    verified_by TEXT,
    verified_at TEXT,
    fused_observation_json TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obs_species ON observations (effective_species);
CREATE INDEX IF NOT EXISTS idx_obs_zone ON observations (sensor_zone);
CREATE INDEX IF NOT EXISTS idx_obs_modality ON observations (primary_modality);
CREATE INDEX IF NOT EXISTS idx_obs_verification ON observations (verification_status);
CREATE INDEX IF NOT EXISTS idx_obs_capture ON observations (capture_timestamp);
CREATE INDEX IF NOT EXISTS idx_obs_created ON observations (created_at);

CREATE TABLE IF NOT EXISTS species_candidates (
    candidate_id TEXT PRIMARY KEY,
    event_id TEXT REFERENCES detection_events(event_id) ON DELETE CASCADE,
    observation_id TEXT REFERENCES observations(observation_id) ON DELETE CASCADE,
    rank_order INTEGER NOT NULL,
    common_name TEXT NOT NULL,
    scientific_name TEXT,
    taxon_rank TEXT,
    confidence REAL NOT NULL,
    model_name TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cand_obs ON species_candidates (observation_id);

CREATE TABLE IF NOT EXISTS verification_records (
    verification_id TEXT PRIMARY KEY,
    observation_id TEXT NOT NULL REFERENCES observations(observation_id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    corrected_common_name TEXT,
    corrected_species TEXT,
    corrected_taxon_rank TEXT,
    review_notes TEXT,
    reviewer_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ver_obs ON verification_records (observation_id);

CREATE TABLE IF NOT EXISTS acoustic_embeddings (
    embedding_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    observation_id TEXT,
    level TEXT NOT NULL,
    segment_index INTEGER,
    start_sec REAL,
    end_sec REAL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    normalized INTEGER NOT NULL,
    vector_json TEXT NOT NULL,
    sensor_zone TEXT,
    capture_timestamp TEXT,
    labels_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_embeddings_model ON acoustic_embeddings (model_name, model_version);
CREATE INDEX IF NOT EXISTS idx_embeddings_source ON acoustic_embeddings (source);

CREATE TABLE IF NOT EXISTS analytics_runs (
    run_id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES analysis_sessions(session_id) ON DELETE SET NULL,
    analysis_type TEXT NOT NULL,
    status TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    rule_id TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    explanation TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    observation_ids_json TEXT NOT NULL,
    supporting_evidence_json TEXT NOT NULL,
    dedup_signature TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    acknowledged_at TEXT,
    resolved_at TEXT,
    updated_at TEXT NOT NULL,
    updated_by TEXT,
    notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts (status);
CREATE INDEX IF NOT EXISTS idx_alerts_rule ON alerts (rule_id);
CREATE INDEX IF NOT EXISTS idx_alerts_sig ON alerts (dedup_signature, created_at);

CREATE TABLE IF NOT EXISTS dataset_catalog (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    revision INTEGER NOT NULL,
    manifest_path TEXT NOT NULL,
    plan_json TEXT
);
CREATE TABLE IF NOT EXISTS dataset_samples (
    row_number INTEGER PRIMARY KEY,
    canonical_json TEXT NOT NULL,
    annotation_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bionovel_reference_meta (
    index_id TEXT PRIMARY KEY,
    dataset_revision INTEGER,
    manifest_path TEXT,
    reference_split TEXT NOT NULL,
    held_out_species_json TEXT NOT NULL DEFAULT '[]',
    total_entries INTEGER NOT NULL DEFAULT 0,
    acoustic_embedding_entries INTEGER NOT NULL DEFAULT 0,
    visual_reference_entries INTEGER NOT NULL DEFAULT 0,
    tabular_reference_entries INTEGER NOT NULL DEFAULT 0,
    rejected_duplicates INTEGER NOT NULL DEFAULT 0,
    rejected_invalid INTEGER NOT NULL DEFAULT 0,
    excluded_non_reference INTEGER NOT NULL DEFAULT 0,
    excluded_held_out INTEGER NOT NULL DEFAULT 0,
    model_compatibility_json TEXT NOT NULL DEFAULT '{}',
    build_fingerprint TEXT NOT NULL,
    built_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bionovel_reference_index (
    sample_id TEXT PRIMARY KEY,
    source_dataset TEXT NOT NULL,
    source_record_id TEXT,
    source_hash TEXT NOT NULL,
    modality TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    embedding_dim INTEGER,
    vector_ref TEXT,
    embedding_status TEXT NOT NULL,
    species_label TEXT,
    taxon_rank TEXT,
    biological_label TEXT,
    reference_split TEXT NOT NULL,
    model_provenance_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bionovel_ref_mod ON bionovel_reference_index (modality, embedding_model);
CREATE INDEX IF NOT EXISTS idx_bionovel_ref_species ON bionovel_reference_index (species_label);
"""


def init_database(db_path: Path) -> None:
    """Initialize SQLite schema non-destructively (preserving existing rows)."""
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)

    with get_db_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(_SCHEMA_SQL)
        conn.commit()
    logger.info("SQLite database initialized at %s", db_path)


@contextmanager
def get_db_connection(db_path: Path) -> Generator[sqlite3.Connection, None, None]:
    """Yield a configured SQLite connection with foreign keys enabled."""
    conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
    finally:
        conn.close()


def check_database_health(db_path: Path) -> tuple[bool, str]:
    """Verify SQLite connectivity and schema presence with a lightweight query."""
    try:
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        with get_db_connection(db_path) as conn:
            conn.execute("SELECT 1;").fetchone()
        return True, "ok"
    except sqlite3.Error as exc:
        logger.exception("SQLite health check failed")
        return False, str(exc)
