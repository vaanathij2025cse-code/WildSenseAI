export type Modality = "image" | "video" | "audio" | "thermal" | "sensor" | "text" | "multimodal";

export interface BoundingBox {
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
  label?: string | null;
  confidence?: number | null;
  normalized: boolean;
}

export interface Location {
  latitude?: number | null;
  longitude?: number | null;
  altitude_m?: number | null;
  site_id?: string | null;
  zone?: string | null;
  description?: string | null;
}

export interface DetectionEvent {
  event_id: string;
  modality: Modality | string;
  label: string;
  species?: string | null;
  confidence: number;
  timestamp: string;
  source: string;
  location?: Location | null;
  count?: number | null;
  bounding_boxes: BoundingBox[];
  model_name: string;
  metadata: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
  timestamp: string;
  database: {
    status: string;
    path: string;
    detail?: string | null;
  };
}

export interface ImageAnalysisResponse {
  modality: string;
  source: string;
  model_name: string;
  device: string;
  confidence_threshold: number;
  image_dimensions: { width: number; height: number };
  total_count: number;
  counts_by_label: Record<string, number>;
  annotated_image_path?: string | null;
  species_adapter?: string;
  detections: DetectionEvent[];
}

export interface VideoAnalysisResponse {
  modality: string;
  source: string;
  model_name: string;
  device: string;
  confidence_threshold: number;
  fps: number;
  frame_stride: number;
  total_frames_in_video: number;
  frames_processed: number;
  unique_track_count: number;
  total_detections_across_frames: number;
  counts_by_label: Record<string, number>;
  tracks: Array<{
    track_id: number;
    label: string;
    species?: string | null;
    max_confidence: number;
    avg_confidence: number;
    first_frame: number;
    last_frame: number;
    frame_hits: number;
  }>;
  annotated_video_path?: string | null;
  species_adapter?: string;
  detections: DetectionEvent[];
}

export interface SpeciesCandidate {
  raw_classification: string;
  label: string;
  common_name?: string | null;
  scientific_name?: string | null;
  taxon_rank: string;
  confidence: number;
}

export interface WildlifeDetection {
  detection_index: number;
  detector_category: string;
  detector_confidence: number;
  bbox: BoundingBox;
  classification_label: string;
  common_name?: string | null;
  scientific_name?: string | null;
  taxon_rank: string;
  classification_confidence?: number | null;
  is_uncertain_or_unknown: boolean;
  top_k_candidates: SpeciesCandidate[];
  prediction_source?: string | null;
  raw_classification?: string | null;
}

export interface WildlifeModelStatus {
  enabled: boolean;
  model_available: boolean;
  runtime_available: boolean;
  status: string;
  model_name: string;
  model_version?: string | null;
  model_type?: string | null;
  model_path: string;
  device: string;
  worker_python?: string | null;
  detector_name: string;
  offline_only: boolean;
  detail: string;
}

export interface WildlifeAnalysisResponse {
  modality: string;
  source: string;
  model_status: WildlifeModelStatus;
  device: string;
  confidence_threshold: number;
  top_k: number;
  inference_latency_ms: number;
  geographic_context: Record<string, unknown>;
  total_detections: number;
  wildlife_detections: WildlifeDetection[];
  detections: DetectionEvent[];
  annotated_image_path?: string | null;
  model_provenance: Record<string, unknown>;
}

export interface AcousticFeatures {
  duration_sec: number;
  rms_mean: number;
  rms_max: number;
  zcr_mean: number;
  zcr_max: number;
  spectral_centroid_mean_hz: number;
  spectral_centroid_max_hz: number;
  mfcc_mean: number[];
  mfcc_std: number[];
  mel_band_means_db: number[];
  mel_db_min: number;
  mel_db_max: number;
  mel_db_mean: number;
  n_mfcc: number;
  n_mels: number;
  is_silent: boolean;
}

export interface AcousticModelStatus {
  engine_name: string;
  analysis_mode: string;
  classifier_available: boolean;
  species_identification_supported: boolean;
  model_configured: boolean;
  model_path?: string | null;
  model_exists: boolean;
  status: string;
  runtime?: string | null;
  class_count?: number | null;
  supported_formats: string[];
  target_sample_rate_hz: number;
  segment_duration_sec: number;
  offline_only: boolean;
  detail: string;
}

export interface AudioAnalysisResponse {
  modality: string;
  source: string;
  analysis_mode: string;
  classifier_mode?: string | null;
  notice: string;
  audio_metadata: {
    filename: string;
    format: string;
    original_sample_rate_hz: number;
    target_sample_rate_hz: number;
    original_channels: number;
    mono_converted: boolean;
    normalized: boolean;
    duration_sec: number;
    total_samples: number;
  };
  summary_features: AcousticFeatures;
  segment_duration_sec: number;
  segments_count: number;
  segments: Array<{
    segment_index: number;
    start_sec: number;
    end_sec: number;
    duration_sec: number;
    signal_activity: string;
    spectral_band_hint: string;
    features: AcousticFeatures;
  }>;
  model_status: AcousticModelStatus;
  confidence_threshold?: number | null;
  top_k?: number | null;
  birdnet_latency_ms?: number | null;
  warnings: string[];
  recording_summary: {
    total_predictions: number;
    unique_labels: number;
    top_sounds: Array<{
      label: string;
      max_confidence: number;
      mean_confidence: number;
      occurrences: number;
      first_seen_sec: number;
      last_seen_sec: number;
    }>;
    inference_latency_ms?: number | null;
    embedding_dim?: number | null;
    mean_embedding?: number[] | null;
  };
  predictions: DetectionEvent[];
}

export interface BirdNetModelStatus {
  engine_name: string;
  model_version: string;
  enabled: boolean;
  available: boolean;
  species_identification_supported: boolean;
  model_path: string;
  labels_path: string;
  meta_model_path?: string | null;
  meta_model_available: boolean;
  runtime: string;
  class_count?: number | null;
  sample_rate_hz: number;
  window_sec: number;
  overlap_sec: number;
  supported_formats: string[];
  weights_license: string;
  code_license: string;
  offline_only: boolean;
  status: string;
  detail: string;
}

export interface BirdNetAnalysisResponse {
  modality: string;
  source: string;
  model_name: string;
  model_version: string;
  audio_metadata: AudioAnalysisResponse["audio_metadata"];
  confidence_threshold: number;
  top_k: number;
  overlap_sec: number;
  latitude?: number | null;
  longitude?: number | null;
  recording_date?: string | null;
  geo_filter_applied: boolean;
  geo_week?: number | null;
  inference_latency_ms: number;
  windows_analyzed: number;
  silent_windows_skipped: number;
  predictions: Array<{
    common_name: string;
    scientific_name?: string | null;
    confidence: number;
    start_sec: number;
    end_sec: number;
    window_index: number;
    is_species: boolean;
    geo_occurrence_score?: number | null;
    raw_label: string;
  }>;
  detection_events: DetectionEvent[];
  uncertain_top_candidate?: Record<string, unknown> | null;
  model_provenance: Record<string, unknown>;
  warnings: string[];
}

export interface ObservationContext {
  session_id?: string | null;
  sensor_id?: string | null;
  sensor_zone?: string | null;
  capture_timestamp?: string | null;
  recording_start_timestamp?: string | null;
  latitude?: number | null;
  longitude?: number | null;
  location_accuracy?: number | null;
  user_confirmed_shared_session?: boolean;
}

export interface FusedObservation {
  observation_id: string;
  source_event_ids: string[];
  modalities: string[];
  canonical_label: string;
  species?: string | null;
  individual_model_scores: Record<string, number>;
  heuristic_evidence_score?: number | null;
  observation_interval: {
    start_timestamp?: string | null;
    end_timestamp?: string | null;
    relative_start_sec?: number | null;
    relative_end_sec?: number | null;
    time_basis: string;
  };
  spatial_context: {
    sensor_id?: string | null;
    sensor_zone?: string | null;
    latitude?: number | null;
    longitude?: number | null;
    distance_meters?: number | null;
    spatial_match_status: string;
  };
  evidence_relationship: string;
  evidence_strength: string;
  low_confidence_flag: boolean;
  supporting_evidence: Array<{
    event_id: string;
    modality: string;
    label: string;
    canonical_concept?: string | null;
    species?: string | null;
    confidence: number;
    model_name: string;
    source: string;
    is_broad_context: boolean;
    raw_metadata: Record<string, unknown>;
  }>;
  reasoning_summary: string;
  warnings: string[];
  model_provenance: Record<string, unknown>;
}

export interface FusionResponse {
  session_id?: string | null;
  fused_at: string;
  modalities_analyzed: string[];
  total_input_events: number;
  total_observations: number;
  observations: FusedObservation[];
  relationship_counts: Record<string, number>;
  warnings: string[];
  audio_embedding_preserved?: {
    embedding_dim?: number;
    mean_embedding?: number[];
    [key: string]: unknown;
  } | null;
  fusion_config: Record<string, unknown>;
}

export interface EmbeddingRecord {
  embedding_id: string;
  source: string;
  observation_id?: string | null;
  level: "recording" | "segment";
  segment_index?: number | null;
  start_sec?: number | null;
  end_sec?: number | null;
  model_name: string;
  model_version: string;
  embedding_dim: number;
  normalized: boolean;
  vector: number[];
  sensor_zone?: string | null;
  capture_timestamp?: string | null;
  labels: string[];
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface SimilarityResult {
  status: "ok" | "empty_reference_collection";
  query_source?: string | null;
  query_embedding_id?: string | null;
  model_name: string;
  model_version?: string | null;
  reference_count: number;
  matches: Array<{
    embedding_id: string;
    source: string;
    observation_id?: string | null;
    similarity_score: number;
    level: "recording" | "segment";
    model_name: string;
    model_version: string;
    sensor_zone?: string | null;
    labels: string[];
    metadata: Record<string, unknown>;
  }>;
  disclaimer: string;
  warnings: string[];
}

export interface AnomalyResult {
  status: "trained" | "scored" | "insufficient_baseline" | "model_not_trained";
  baseline_name: string;
  sample_count: number;
  min_required_samples: number;
  is_demonstration: boolean;
  baseline_metadata?: {
    baseline_name: string;
    sample_count: number;
    min_required_samples: number;
    feature_dim: number;
    model_name: string;
    model_version: string;
    contamination: number;
    random_state: number;
    is_demonstration: boolean;
    demonstration_only: boolean;
    trained_at: string;
    notes?: string | null;
  } | null;
  items: Array<{
    embedding_id: string;
    source: string;
    observation_id?: string | null;
    decision_score: number;
    anomaly_score: number;
    is_anomaly: boolean;
    sensor_zone?: string | null;
    labels: string[];
  }>;
  anomaly_count: number;
  interpretation_warning: string;
  warnings: string[];
}

export interface ClusterResult {
  status: "ok" | "insufficient_data";
  algorithm: string;
  distance_metric: string;
  eps: number;
  min_samples: number;
  model_name: string;
  total_points: number;
  cluster_count: number;
  noise_count: number;
  clusters: Array<{
    cluster_id: number;
    size: number;
    representative_embedding_id: string;
    representative_source: string;
    mean_intra_cosine_similarity: number;
    sources: string[];
  }>;
  points: Array<{
    embedding_id: string;
    source: string;
    observation_id?: string | null;
    cluster_id: number;
    is_noise: boolean;
    is_representative: boolean;
    pca_x?: number | null;
    pca_y?: number | null;
    sensor_zone?: string | null;
    labels: string[];
  }>;
  pca_explained_variance_ratio: number[];
  note: string;
  warnings: string[];
}

export interface BiodiversitySummary {
  status: "ok" | "insufficient_data";
  diversity_source: string;
  counting_unit: string;
  total_input_records: number;
  deduped_sampling_units: number;
  species_records_evaluated: number;
  observed_species_richness: number;
  shannon_diversity_index?: number | null;
  simpson_diversity_index?: number | null;
  simpson_dominance_d?: number | null;
  simpson_convention: string;
  species_counts: Record<string, number>;
  taxonomic_category_counts: Record<string, number>;
  species_vs_family_counts: Record<string, number>;
  uncertain_identification_stats: Record<string, unknown>;
  modality_contributions: Record<string, number>;
  temporal_activity_distribution: Record<string, number>;
  sensor_zone_activity_distribution: Record<string, number>;
  disclaimer: string;
  warnings: string[];
}

export interface AnalyticsStatus {
  offline_only: boolean;
  libraries: Record<string, string>;
  stored_embeddings_count: number;
  embedding_models_present: Record<string, number>;
  persisted_anomaly_baselines: string[];
  config: Record<string, unknown>;
}

export type VerificationStatus = "unverified" | "confirmed" | "rejected" | "uncertain";

export interface PersistentObservation {
  observation_id: string;
  session_id?: string | null;
  origin_type: "fused" | "detection" | "manual";
  modalities: string[];
  primary_modality: string;
  canonical_label: string;
  model_species?: string | null;
  model_common_name?: string | null;
  model_taxon_rank?: string | null;
  corrected_species?: string | null;
  corrected_common_name?: string | null;
  corrected_taxon_rank?: string | null;
  effective_species?: string | null;
  effective_label: string;
  effective_taxon_rank?: string | null;
  evidence_relationship: string;
  evidence_strength: string;
  max_confidence: number;
  model_scores: Record<string, number>;
  model_name: string;
  model_version?: string | null;
  capture_timestamp?: string | null;
  upload_timestamp: string;
  sensor_id?: string | null;
  sensor_zone?: string | null;
  latitude?: number | null;
  longitude?: number | null;
  source_media_ref?: string | null;
  source_event_ids: string[];
  verification_status: VerificationStatus;
  verified_by?: string | null;
  verified_at?: string | null;
  candidates: Array<{
    candidate_id: string;
    rank_order: number;
    common_name: string;
    scientific_name?: string | null;
    taxon_rank?: string | null;
    confidence: number;
    model_name: string;
  }>;
  verification_history: Array<{
    verification_id: string;
    observation_id: string;
    status: string;
    corrected_common_name?: string | null;
    corrected_species?: string | null;
    corrected_taxon_rank?: string | null;
    review_notes?: string | null;
    reviewer_id: string;
    created_at: string;
  }>;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface PaginatedObservationsResponse {
  total: number;
  limit: number;
  offset: number;
  sort_by: string;
  sort_order: "asc" | "desc";
  items: PersistentObservation[];
}

export interface AlertRecord {
  alert_id: string;
  rule_id: string;
  rule_name: string;
  severity: "info" | "low" | "medium" | "high";
  title: string;
  explanation: string;
  recommended_action: string;
  observation_ids: string[];
  supporting_evidence: Record<string, unknown>;
  status: "open" | "acknowledged" | "resolved" | "dismissed";
  created_at: string;
  acknowledged_at?: string | null;
  resolved_at?: string | null;
  updated_at: string;
  updated_by?: string | null;
  notes?: string | null;
}

export interface PaginatedAlertsResponse {
  total: number;
  limit: number;
  offset: number;
  items: AlertRecord[];
}

export interface DecisionRule {
  rule_id: string;
  name: string;
  profile: string;
  enabled: boolean;
  description: string;
  severity: "info" | "low" | "medium" | "high";
  recommended_action: string;
  cooldown_sec: number;
  condition_group: Record<string, unknown>;
}

export interface DashboardSummaryResponse {
  total_observations: number;
  species_level_observations: number;
  unique_observed_species: number;
  verified_species_count: number;
  verified_observations: number;
  uncertain_observations: number;
  open_alerts: number;
  observations_by_modality: Record<string, number>;
  observations_by_sensor_zone: Record<string, number>;
  recent_activity: Array<{ date: string; count: number }>;
  recent_observations: PersistentObservation[];
  recent_alerts: Array<{
    alert_id: string;
    rule_id: string;
    rule_name: string;
    severity: string;
    title: string;
    status: string;
    created_at: string;
  }>;
  model_availability: Record<string, { available: boolean }>;
}

export interface SampleMediaItem {
  name: string;
  relative_path: string;
  category: string;
  modality: "image" | "video" | "audio";
  size_bytes: number;
  url: string;
  demonstration_only: boolean;
}

export interface DatasetSummary {
  revision: number;
  manifest_path: string | null;
  total: number;
  eligible: number;
  unique_hashes: number;
  modalities: Record<string, number>;
  sources: Record<string, number>;
  classes: Record<string, number>;
  splits: Record<string, number>;
  split_plan: { seed: number; held_out_species: string[] } | null;
}

export interface DatasetQuality {
  revision: number;
  invalid: number;
  duplicate_groups: number;
  duplicate_rows: number;
  errors: Record<string, number>;
  warnings: Record<string, number>;
}

export interface DatasetPage {
  revision: number;
  total: number;
  items: Array<{
    sample_id: string;
    row_number: number;
    modality: string | null;
    relative_path: string | null;
    source_dataset: string | null;
    source_record_id: string | null;
    scientific_name: string | null;
    biological_label: string | null;
    split: string | null;
    evaluation_group: string | null;
    license: string | null;
    errors: string[];
    warnings: string[];
  }>;
}

export type DecisionCategory =
  | "known_species"
  | "potentially_unfamiliar_biology"
  | "environmental_noise"
  | "ambiguous";

export interface DiscoveryPolicyConfig {
  policy_version: string;
  calibration_status: "uncalibrated" | "provisional" | "calibrated";
  known_species_confidence: number;
  known_species_margin: number;
  biological_evidence_confidence: number;
  environmental_noise_confidence: number;
  novelty_similarity_threshold: number;
  anomaly_score_threshold: number;
  min_audio_rms: number;
  min_image_dim: number;
  require_reference_for_novelty: boolean;
  require_reference_for_known: boolean;
}

export interface ReferenceIndexMetadata {
  index_id: string;
  dataset_revision?: number | null;
  manifest_path?: string | null;
  reference_split: "reference";
  held_out_species: string[];
  total_entries: number;
  acoustic_embedding_entries: number;
  visual_reference_entries: number;
  tabular_reference_entries: number;
  rejected_duplicates: number;
  rejected_invalid: number;
  excluded_non_reference: number;
  excluded_held_out: number;
  known_species: string[];
  visual_species_coverage: string[];
  acoustic_species_coverage: string[];
  model_compatibility: Record<string, unknown>;
  build_fingerprint: string;
  built_at: string;
}

export interface DiscoveryStatusResponse {
  engine_name: string;
  offline_only: boolean;
  reference_status: "ready" | "missing_reference" | "empty_reference";
  reference_metadata?: ReferenceIndexMetadata | null;
  visual_embedding_status: "unavailable_no_extractor";
  visual_embedding_note: string;
  calibration_status: {
    status: "uncalibrated" | "provisional" | "calibrated";
    policy_version: string;
    calibration_sample_count: number;
    scientific_performance_established: boolean;
    thresholds: DiscoveryPolicyConfig;
    note: string;
  };
  available_models: Record<string, unknown>;
}

export interface ReferenceBuildResponse {
  status: "built" | "empty_reference_split" | "dataset_not_ready";
  metadata?: ReferenceIndexMetadata | null;
  anomaly_baseline_status?: string | null;
  warnings: string[];
}

export interface DiscoveryAnalysisResponse {
  observation_id: string;
  decision_category: DecisionCategory;
  candidate_species: Array<{
    scientific_name?: string | null;
    common_name?: string | null;
    taxon_rank: string;
    confidence: number;
    model_name: string;
    modality: string;
    is_species_level: boolean;
    in_reference_index?: boolean | null;
    geo_occurrence_score?: number | null;
  }>;
  supported_taxonomic_rank: string;
  original_model_predictions: Record<string, unknown>;
  biological_evidence: {
    has_biological_evidence: boolean;
    strength: string;
    max_confidence?: number | null;
    camera_animal_detections: string[];
    acoustic_biological_classes: string[];
    recurring_pattern_count: number;
    notes: string[];
  };
  environmental_evidence: {
    has_environmental_evidence: boolean;
    max_confidence?: number | null;
    natural_environmental: string[];
    anthropogenic_or_artefact: string[];
    visual_non_biological: string[];
    notes: string[];
  };
  reference_similarity: {
    status: string;
    reference_available: boolean;
    reference_count: number;
    acoustic_reference_count: number;
    embedding_model?: string | null;
    model_version?: string | null;
    embedding_dim?: number | null;
    max_cosine_similarity?: number | null;
    mean_top_k_similarity?: number | null;
    distance_to_nearest?: number | null;
    nearest_matches: Array<{
      sample_id: string;
      source_dataset: string;
      source_record_id?: string | null;
      species_label?: string | null;
      biological_label?: string | null;
      cosine_similarity: number;
    }>;
    visual_embedding_status: string;
    visual_embedding_note?: string | null;
    reference_species_coverage: string[];
    in_reference_species?: boolean | null;
    notes: string[];
  };
  novelty_indicators: {
    reference_novelty_score?: number | null;
    acoustic_embedding_novelty: boolean;
    reference_taxonomic_novelty: boolean;
    novelty_basis: string;
    anomaly_score?: number | null;
    is_anomaly_outlier?: boolean | null;
    anomaly_baseline_status: string;
    is_globally_unknown_claimed: boolean;
    notes: string[];
  };
  signal_quality: {
    overall_acceptable: boolean;
    audio_quality_ok?: boolean | null;
    image_quality_ok?: boolean | null;
    quality_warnings: string[];
    missing_measurements: string[];
  };
  modality_availability: {
    image_present: boolean;
    video_present: boolean;
    audio_present: boolean;
    ecological_context_present: boolean;
    modalities_analyzed: string[];
    multimodal_relationship?: string | null;
    missing_modalities: string[];
    notes: string[];
  };
  supporting_evidence: string[];
  contradicting_evidence: string[];
  decision_reasons: string[];
  uncertainty_reasons: string[];
  recommended_investigation: string;
  model_versions: Record<string, unknown>;
  reference_version?: string | null;
  calibration_status: {
    status: string;
    policy_version: string;
    calibration_sample_count: number;
    scientific_performance_established: boolean;
    note: string;
  };
  warnings: string[];
}

export type AdaptionIntegrationState =
  | "not_configured"
  | "dataset_prepared"
  | "awaiting_approval"
  | "job_running"
  | "artifact_available"
  | "integration_verified"
  | "failed";

export interface AdaptionStatusResponse {
  integration_state: AdaptionIntegrationState;
  credentials_configured: boolean;
  api_base_url: string;
  official_docs_url: string;
  dataset_prepared: boolean;
  dev_dataset_path?: string | null;
  adaption_upload_path?: string | null;
  eval_dataset_path?: string | null;
  original_record_count: number;
  eval_record_count: number;
  real_record_count: number;
  synthetic_record_count: number;
  adaption_dataset_id?: string | null;
  adaption_run_id?: string | null;
  actual_operation?: string | null;
  job_status?: string | null;
  estimated_credits?: number | null;
  actual_credits_consumed?: number | null;
  adapted_record_count: number;
  artifact_sha256?: string | null;
  artifact_validation?: {
    dataset_id?: string | null;
    run_id?: string | null;
    operation?: string | null;
    input_record_count: number;
    output_record_count: number;
    accepted_record_count: number;
    rejected_record_count: number;
    synthetic_record_count: number;
    rejection_reasons: Record<string, number>;
    job_status?: string | null;
    credits_consumed?: number | null;
    exported_file_sha256?: string | null;
  } | null;
  approval_required_for_execution: boolean;
  manual_dashboard_instructions: string[];
  notes: string[];
}

export interface SourceProvenance {
  source_filename: string;
  sha256: string;
  total_rows: number;
  accepted_rows: number;
  rejected_rows: number;
  duplicate_rows: number;
  indexed_rows: number;
  origin: string;
  verified: boolean;
}

export interface ResearchProvenance {
  status: string;
  source_filename: string | null;
  sha256: string | null;
  origin: string;
  verified: boolean;
  indexed_rows: number;
  index_version: string;
  threshold: number;
  sources?: SourceProvenance[];
}

export interface SourceDatasetQuality {
  source_filename: string;
  sha256: string;
  total_rows: number;
  accepted_rows: number;
  rejected_rows: number;
  duplicate_rows: number;
  within_file_duplicate_rows: number;
  cross_dataset_duplicate_rows: number;
  structured_completion_percentage: number | null;
  category_distribution: Record<string, number>;
  priority_distribution: Record<string, number>;
  rejection_reasons: Record<string, number>;
  missing_fields: Record<string, number>;
}

export interface ResearchQuality {
  source_filename?: string | null;
  source_filenames?: string[];
  sha256?: string | null;
  total_rows: number;
  accepted_rows: number;
  rejected_rows: number;
  duplicate_rows: number;
  within_file_duplicate_rows?: number;
  cross_dataset_duplicate_rows?: number;
  structured_completion_percentage: number | null;
  category_distribution: Record<string, number>;
  priority_distribution: Record<string, number>;
  rejection_reasons: Record<string, number>;
  missing_fields: Record<string, number>;
  sources?: SourceDatasetQuality[];
}

export interface ResearchMatch {
  record_id: string;
  category: string;
  similarity: number;
  methods: string[];
  source_filename?: string | null;
  source_sha256?: string | null;
}

export interface GhostCase {
  site_id: string;
  species_id: string;
  wave?: string;
  focus?: "occupancy" | "loss" | "bias" | "uncertainty" | "verification";
}

export type ResearchRequest =
  | { observation_id: string }
  | { discovery_result: DiscoveryAnalysisResponse }
  | { analysis: Record<string, unknown> }
  | { ghost: GhostCase };

export interface ResearchAdvice {
  category: string;
  observation_assessment: string;
  scientific_interpretation: string;
  supporting_evidence: string[];
  uncertainty_factors: string[];
  missing_evidence: string[];
  possible_sampling_bias: string[];
  recommended_actions: string[];
  verification_priority: string;
  expert_review_required: boolean;
  retrieved_examples: ResearchMatch[];
  provenance: ResearchProvenance;
  limitations: string[];
  fallback_reason: string | null;
  abstained: boolean;
}

export interface ChallengeMetrics {
  status: string;
  denominator: number;
  reason: string | null;
  relevant_at_k: number | null;
  relevant_at_one: number | null;
  retrieval_coverage: number | null;
  valid_output: number | null;
  recommendation_coverage: number | null;
  expected_method_coverage: number | null;
  required_fields_complete: number | null;
  appropriate_abstention: number | null;
  missing_evidence_handling: number | null;
  unsupported_discovery_claims: number | null;
  unsupported_extinction_claims: number | null;
  mean_latency_ms: number | null;
  mean_retrieval_ms: number | null;
}

export interface ResearchStatusResponse {
  research_dataset: ResearchProvenance;
  service_name: string;
  active_reasoning_source: "local_baseline" | "adaption_enhanced_retrieval";
  adaption_state: AdaptionIntegrationState;
  offline_capable: boolean;
  dev_corpus_records: number;
  adapted_corpus_records: number;
  eval_corpus_records: number;
  dataset_validation?: {
    valid: boolean;
    dev_count: number;
    eval_count: number;
    dev_real_count: number;
    dev_synthetic_count: number;
    eval_real_count: number;
    eval_synthetic_count: number;
    scenario_groups_covered: string[];
    exact_duplicates_removed: number;
    near_duplicate_warnings: string[];
    leakage_checks: Record<string, unknown>;
    adaption_upload_sha256?: string | null;
  } | null;
  evaluation_available: boolean;
  sample_examples: Array<{
    record_id: string;
    scenario_group: string;
    synthetic_status: string;
    decision_category: DecisionCategory;
    evidence_summary: string;
    recommended_investigation: string;
  }>;
  known_limitations: string[];
}

export interface ScientificExplanationResponse {
  explanation_id: string;
  observation_id: string;
  preserved_decision_category: DecisionCategory;
  supported_taxonomic_rank: string;
  reasoning_source: "local_baseline" | "adaption_enhanced_retrieval";
  evidence_summary: string;
  supporting_evidence: string[];
  contradicting_evidence: string[];
  uncertainty_reasons: string[];
  contradiction_analysis: string;
  recommended_investigation: string;
  expert_review_guidance: string[];
  scientific_limitations: string[];
  contributing_artifacts: Array<{
    record_id: string;
    scenario_group: string;
    synthetic_status: string;
    decision_category: DecisionCategory;
    similarity_score: number;
    source: "local_dev_corpus" | "adaption_optimized_artifact";
  }>;
  provenance: Record<string, unknown>;
  generated_at: string;
}

export interface ReasoningEvaluatorMetrics {
  status: "evaluated" | "not_evaluated";
  denominator: number;
  reason?: string | null;
  structured_output_validity_rate?: number | null;
  category_consistency_rate?: number | null;
  evidence_grounding_rate?: number | null;
  unsupported_claim_rate?: number | null;
  contradiction_handling_rate?: number | null;
  uncertainty_completeness_rate?: number | null;
  investigation_relevance_rate?: number | null;
  retrieval_coverage_rate?: number | null;
  duplicate_rate?: number | null;
}

export interface AdaptionEvaluationResponse {
  research_challenge: {
    challenge_size: number;
    retrieval_cases: number;
    missing_evidence_cases: number;
    k: number;
    baseline: ChallengeMetrics;
    assisted: ChallengeMetrics;
  } | null;
  evaluated_at: string;
  eval_dataset_path?: string | null;
  eval_dataset_sha256?: string | null;
  eval_denominator: number;
  baseline_metrics: ReasoningEvaluatorMetrics;
  adaption_enhanced_metrics: ReasoningEvaluatorMetrics;
  leakage_verified: boolean;
  human_review_rubric: string[];
  scientific_limitations: string[];
  report_path?: string | null;
}

export interface GhostStatusResponse {
  namespace: string;
  phase: string;
  status: "ready" | "raw_only" | "missing";
  zip_present: boolean;
  zip_sha256?: string | null;
  processed_artifacts_present: boolean;
  data_quality_report_present: boolean;
  baseline_report_present: boolean;
  corrected_occupancy_status: string;
  offline_only: boolean;
  message: string;
}

export interface GhostStructureCheck {
  table: string;
  raw_rows: number;
  unique_rows: number;
  duplicate_rows_collapsed: number;
  conflicting_duplicate_keys: number;
  quarantined_rows: number;
  expected_unique_rows?: number | null;
  matches_expectation?: boolean | null;
}

export interface GhostRegionSummary {
  region: string;
  total_sites: number;
  cal_sites: number;
  blind_sites: number;
}

export interface GhostOverviewResponse {
  namespace: string;
  zip_sha256: string;
  total_sites: number;
  total_species: number;
  total_regions: number;
  waves: string[];
  cal_sites: number;
  blind_sites: number;
  cal_blind_mutually_exclusive: boolean;
  unique_surveys: number;
  valid_operational_surveys: number;
  failed_surveys: number;
  unique_detector_outputs: number;
  unique_habitat_records: number;
  reference_occupancy_labels: number;
  feature_grid_rows: number;
  regions: GhostRegionSummary[];
  corrected_occupancy_status: string;
}

export interface GhostCleaningRuleCount {
  table: string;
  rule: string;
  affected_records: number;
  description: string;
}

export interface GhostDataQualityResponse {
  namespace: string;
  generated_at: string;
  zip_filename: string;
  zip_sha256: string;
  file_checksums: Record<string, string>;
  tables: GhostStructureCheck[];
  cleaning_rules: GhostCleaningRuleCount[];
  missing_value_counts: Record<string, Record<string, number>>;
  invalid_foreign_keys: Record<string, number>;
  quarantined_counts: Record<string, number>;
  cal_blind_isolation: {
    cal_sites: number;
    blind_sites: number;
    mutually_exclusive: boolean;
    derivation: string;
    labels_stored_separately: boolean;
  };
  warnings: string[];
}

export interface GhostSpeciesRecord {
  species_id: string;
  guild: string;
  audio_suitability?: number | null;
  camera_suitability?: number | null;
  conservation_weight?: number | null;
}

export interface GhostSpeciesListResponse {
  total: number;
  items: GhostSpeciesRecord[];
}

export interface GhostClassificationMetrics {
  evaluated_pairs: number;
  excluded_no_valid_visit: number;
  total_pairs: number;
  coverage: number;
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  detected_pairs: number;
  occupied_pairs: number;
  accuracy?: number | null;
  precision?: number | null;
  recall?: number | null;
  f1_score?: number | null;
  balanced_accuracy?: number | null;
  false_positive_rate?: number | null;
  false_negative_rate?: number | null;
}

export interface GhostLocalLossMetrics {
  wave_start: string;
  wave_end: string;
  evaluated_site_species_pairs: number;
  excluded_pairs: number;
  actual_local_losses: number;
  apparent_local_losses: number;
  correctly_identified_losses: number;
  false_apparent_losses: number;
  missed_actual_losses: number;
  local_loss_precision?: number | null;
  local_loss_recall?: number | null;
}

export interface GhostBaselineResponse {
  namespace: string;
  generated_at: string;
  split_evaluated: string;
  method: string;
  note: string;
  overall: GhostClassificationMetrics;
  local_loss_w0_w3: GhostLocalLossMetrics;
  by_wave: Record<string, GhostClassificationMetrics>;
  by_region: Record<string, GhostClassificationMetrics>;
  by_species: Record<string, GhostClassificationMetrics>;
  monitoring_effort_by_wave: Record<
    string,
    {
      total_surveys: number;
      valid_operational_surveys: number;
      failed_zero_effort_surveys: number;
      total_scheduled_minutes: number;
      total_active_minutes: number;
      effort_ratio?: number | null;
    }
  >;
}

export interface GhostFeatureRecord {
  site_id: string;
  region: string;
  split: "CAL" | "BLIND";
  species_id: string;
  guild: string;
  wave: string;
  valid_operational_surveys: number;
  failed_surveys: number;
  operational_effort_ratio?: number | null;
  valid_detection_count: number;
  positive_detection_count: number;
  detection_rate?: number | null;
  mean_valid_model_score?: number | null;
  canopy_fraction?: number | null;
  quality_issue_count: number;
}

export interface GhostFeaturesPageResponse {
  total: number;
  limit: number;
  offset: number;
  items: GhostFeatureRecord[];
}

export interface GhostPredictionRecord {
  site_id: string;
  species_id: string;
  wave: string;
  region: string;
  partition: "CAL" | "BLIND";
  occupancy_probability: number;
  predicted_presence: number;
  uncertainty: number;
  ci_lower_90: number;
  ci_upper_90: number;
  raw_detected_flag?: number | null;
  prediction_source: string;
  model_name: string;
  quality_flags: string[];
  evidence_summary: string;
}

export interface GhostLocalLossRecord {
  site_id: string;
  species_id: string;
  region: string;
  partition: "CAL" | "BLIND";
  guild: string;
  conservation_weight?: number | null;
  occ_prob_start: number;
  occ_prob_w1?: number | null;
  occ_prob_w2?: number | null;
  occ_prob_end: number;
  delta_occupancy: number;
  decline_score: number;
  loss_probability: number;
  raw_det_w0?: number | null;
  raw_det_w3?: number | null;
  effort_change?: number | null;
  change_category: string;
  evidence_explanation: string;
  recommended_verification_action: string;
}

export interface GhostUncertaintyRecord {
  site_id: string;
  species_id: string;
  wave: string;
  region: string;
  partition: "CAL" | "BLIND";
  occupancy_probability: number;
  predictive_entropy: number;
  bootstrap_std: number;
  ci_lower_90: number;
  ci_upper_90: number;
  ci_width_90: number;
  bootstrap_n_samples: number;
  model_disagreement_std: number;
  uncertainty_drivers: string[];
}

export interface GhostSamplingBiasResponse {
  namespace: string;
  generated_at: string;
  note: string;
  region_wave_summary: Array<{
    region: string;
    wave: string;
    sites_count: number;
    observed_richness_mean: number;
    corrected_richness_mean: number;
    difference_obs_minus_corr: number;
    cal_observed_richness_mean?: number | null;
    cal_corrected_richness_mean?: number | null;
    cal_actual_richness_mean?: number | null;
    mean_effort_ratio?: number | null;
    mean_noise_index?: number | null;
    mean_rain_index?: number | null;
    mean_obstruction_index?: number | null;
    firmware_f2_fraction: number;
    low_effort_sites: number;
    reliability_indicator: string;
  }>;
  regional_trend_classifications: Array<{
    region: string;
    wave_start: string;
    wave_end: string;
    observed_richness_delta: number;
    corrected_richness_delta: number;
    effort_ratio_delta: number;
    firmware_f2_delta: number;
    trend_classification: string;
    supporting_evidence: string;
  }>;
}

export interface GhostPrioritySite {
  rank: number;
  site_id: string;
  region: string;
  split: string;
  audit_cost: number;
  priority_score: number;
  utility_per_cost: number;
  priority_components: Record<string, number>;
  main_species_of_concern: string[];
  scientific_reasoning: string;
}

export interface GhostVerificationPlanResponse {
  solver: string;
  status: "optimal" | "infeasible";
  message: string;
  budget: number;
  min_sites_per_region: number;
  candidate_scope: string;
  candidate_count: number;
  total_cost?: number;
  remaining_budget?: number;
  total_utility?: number;
  region_counts?: Record<string, number>;
  selected_site_ids?: string[];
  selected_sites: GhostPrioritySite[];
  all_candidate_priorities?: GhostPrioritySite[];
  validation: {
    feasible: boolean;
    no_duplicate_sites: boolean;
    all_sites_exist: boolean;
    budget_satisfied: boolean;
    regions_satisfied: boolean;
    total_cost: number;
    remaining_budget: number;
    total_utility: number;
    selected_count: number;
    region_counts: Record<string, number>;
  };
  greedy_comparison?: {
    greedy_total_utility: number;
    greedy_total_cost: number;
    greedy_selected_count: number;
    greedy_feasible: boolean;
    exact_utility_gain_over_greedy: number;
    greedy_site_ids: string[];
  } | null;
}

export interface GhostModelMetrics {
  n: number;
  positives?: number;
  negatives?: number;
  single_class?: boolean;
  brier_score?: number | null;
  log_loss?: number | null;
  roc_auc?: number | null;
  pr_auc?: number | null;
  accuracy?: number | null;
  balanced_accuracy?: number | null;
  precision?: number | null;
  recall?: number | null;
  f1_score?: number | null;
  false_positive_rate?: number | null;
  false_negative_rate?: number | null;
  confusion_matrix?: { tp: number; tn: number; fp: number; fn: number };
}

export interface GhostModelComparisonResponse {
  namespace: string;
  generated_at: string;
  selected_model: string;
  cv_scheme: string;
  selection_metric: string;
  estimator_note: string;
  staleness?: { is_stale: boolean; reason: string };
  models: Record<
    string,
    {
      model_name: string;
      calibration_applied: boolean;
      brier_raw?: number | null;
      brier_sigmoid_calibrated?: number | null;
      cal_oof_metrics: GhostModelMetrics;
      reliability_curve?: Array<{
        bin: string;
        count: number;
        mean_predicted: number | null;
        empirical_rate: number | null;
      }>;
    }
  >;
}

export interface GhostEvaluationResponse {
  nested_validation?: {
    raw_brier: number;
    sigmoid_brier: number;
    loss_f1: number;
    loss_pairs: number;
  };
  selected_model: string;
  calibration_applied: boolean;
  prediction_counts: {
    total_predictions: number;
    cal_oof_predictions: number;
    blind_predictions: number;
  };
  naive_baseline_cal: GhostModelMetrics;
  selected_model_cal_oof: GhostModelMetrics;
  brier_improvement_vs_naive: number | null;
  accuracy_improvement_vs_naive: number | null;
  local_loss_evaluation: {
    transition_model: string;
    selected_threshold: number;
    supervised_loss_cal_oof: GhostModelMetrics;
    marginal_decline_score_cal: GhostModelMetrics;
    phase_4a_naive_baseline_reference: {
      precision: number;
      recall: number;
      actual_local_losses: number;
      apparent_local_losses: number;
      correctly_identified_losses: number;
    };
    note: string;
  };
  uncertainty_summary: {
    n_bootstrap: number;
    mean_predictive_entropy: number | null;
    p90_predictive_entropy: number | null;
    mean_bootstrap_ci_width_90: number | null;
    driver_counts: Record<string, number>;
    note: string;
  };
  field_verification_summary: Record<string, unknown>;
}
