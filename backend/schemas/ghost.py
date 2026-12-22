"""Pydantic schemas for the Ghost Population bonus mission (Phase 4A)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class GhostStatusResponse(BaseModel):
    namespace: str = "ghost_population"
    phase: str = "4A"
    status: Literal["ready", "raw_only", "missing"]
    zip_present: bool
    zip_sha256: str | None = None
    processed_artifacts_present: bool
    data_quality_report_present: bool
    baseline_report_present: bool
    corrected_occupancy_status: str = "pending_phase_4b"
    offline_only: bool = True
    message: str


class GhostStructureCheck(BaseModel):
    table: str
    raw_rows: int
    unique_rows: int
    duplicate_rows_collapsed: int
    conflicting_duplicate_keys: int
    quarantined_rows: int
    expected_unique_rows: int | None = None
    matches_expectation: bool | None = None


class GhostRegionSummary(BaseModel):
    region: str
    total_sites: int
    cal_sites: int
    blind_sites: int


class GhostOverviewResponse(BaseModel):
    namespace: str = "ghost_population"
    zip_sha256: str
    total_sites: int
    total_species: int
    total_regions: int
    waves: list[str]
    cal_sites: int
    blind_sites: int
    cal_blind_mutually_exclusive: bool
    unique_surveys: int
    valid_operational_surveys: int
    failed_surveys: int
    unique_detector_outputs: int
    unique_habitat_records: int
    reference_occupancy_labels: int
    feature_grid_rows: int
    regions: list[GhostRegionSummary]
    corrected_occupancy_status: str = "pending_phase_4b"


class GhostCleaningRuleCount(BaseModel):
    table: str
    rule: str
    affected_records: int
    description: str


class GhostDataQualityResponse(BaseModel):
    namespace: str = "ghost_population"
    generated_at: str
    zip_filename: str
    zip_sha256: str
    file_checksums: dict[str, str]
    tables: list[GhostStructureCheck]
    cleaning_rules: list[GhostCleaningRuleCount]
    missing_value_counts: dict[str, dict[str, int]]
    invalid_foreign_keys: dict[str, int]
    quarantined_counts: dict[str, int]
    cal_blind_isolation: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)


class GhostSiteRecord(BaseModel):
    site_id: str
    region: str
    elevation_m: float | None = None
    initial_canopy: float | None = None
    initial_isolation: float | None = None
    audit_cost: float | None = None
    split: Literal["CAL", "BLIND"]


class GhostSitesPageResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[GhostSiteRecord]


class GhostSpeciesRecord(BaseModel):
    species_id: str
    guild: str
    audio_suitability: float | None = None
    camera_suitability: float | None = None
    conservation_weight: float | None = None


class GhostSpeciesListResponse(BaseModel):
    total: int
    items: list[GhostSpeciesRecord]


class GhostSurveyRecord(BaseModel):
    survey_id: str
    site_id: str
    split: Literal["CAL", "BLIND"]
    wave: str
    replicate: int | None = None
    modality: str | None = None
    scheduled_minutes: float | None = None
    active_minutes: float | None = None
    effort_status: str
    noise_index: float | None = None
    obstruction_index: float | None = None
    rain_index: float | None = None
    firmware: str | None = None
    time_of_day: str | None = None
    quality_flags: list[str] = Field(default_factory=list)


class GhostSurveysPageResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[GhostSurveyRecord]


class GhostFeatureRecord(BaseModel):
    site_id: str
    region: str
    split: Literal["CAL", "BLIND"]
    species_id: str
    guild: str
    wave: str
    conservation_weight: float | None = None
    audio_suitability: float | None = None
    camera_suitability: float | None = None
    total_scheduled_surveys: int
    valid_operational_surveys: int
    failed_surveys: int
    missing_observation_count: int
    total_scheduled_minutes: float | None = None
    total_active_minutes: float | None = None
    operational_effort_ratio: float | None = None
    valid_detection_count: int
    positive_detection_count: int
    detection_rate: float | None = None
    mean_valid_model_score: float | None = None
    max_valid_model_score: float | None = None
    event_count_sum: float | None = None
    event_count_mean: float | None = None
    audio_valid_detections: int
    audio_positive_detections: int
    audio_detection_rate: float | None = None
    camera_valid_detections: int
    camera_positive_detections: int
    camera_detection_rate: float | None = None
    noise_index_mean: float | None = None
    obstruction_index_mean: float | None = None
    rain_index_mean: float | None = None
    firmware_distribution: dict[str, int] = Field(default_factory=dict)
    time_of_day_distribution: dict[str, int] = Field(default_factory=dict)
    canopy_fraction: float | None = None
    fragmentation: float | None = None
    disturbance_index: float | None = None
    water_availability: float | None = None
    elevation_m: float | None = None
    initial_isolation: float | None = None
    audit_cost: float | None = None
    quality_issue_count: int = 0
    missingness_indicators: dict[str, bool] = Field(default_factory=dict)


class GhostFeaturesPageResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[GhostFeatureRecord]


class GhostClassificationMetrics(BaseModel):
    evaluated_pairs: int
    excluded_no_valid_visit: int
    total_pairs: int
    coverage: float
    tp: int
    tn: int
    fp: int
    fn: int
    detected_pairs: int
    occupied_pairs: int
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    balanced_accuracy: float | None = None
    false_positive_rate: float | None = None
    false_negative_rate: float | None = None


class GhostLocalLossMetrics(BaseModel):
    wave_start: str
    wave_end: str
    evaluated_site_species_pairs: int
    excluded_pairs: int
    actual_local_losses: int
    apparent_local_losses: int
    correctly_identified_losses: int
    false_apparent_losses: int
    missed_actual_losses: int
    local_loss_precision: float | None = None
    local_loss_recall: float | None = None


class GhostBaselineResponse(BaseModel):
    namespace: str = "ghost_population"
    generated_at: str
    split_evaluated: str = "CAL"
    method: str = "naive_any_valid_visit_detection"
    note: str
    overall: GhostClassificationMetrics
    local_loss_w0_w3: GhostLocalLossMetrics
    by_wave: dict[str, GhostClassificationMetrics]
    by_region: dict[str, GhostClassificationMetrics]
    by_species: dict[str, GhostClassificationMetrics]
    monitoring_effort_by_wave: dict[str, dict[str, Any]]
