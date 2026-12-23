import { AnalysisMode, appConfig } from "../config/appConfig";
import type {
  AdaptionEvaluationResponse,
  AdaptionStatusResponse,
  AcousticModelStatus,
  AlertRecord,
  AnalyticsStatus,
  AnomalyResult,
  AudioAnalysisResponse,
  BiodiversitySummary,
  BirdNetAnalysisResponse,
  BirdNetModelStatus,
  ClusterResult,
  DashboardSummaryResponse,
  DatasetPage,
  DatasetQuality,
  DatasetSummary,
  DecisionRule,
  DetectionEvent,
  DiscoveryAnalysisResponse,
  DiscoveryStatusResponse,
  EmbeddingRecord,
  FusionResponse,
  GhostBaselineResponse,
  GhostDataQualityResponse,
  GhostEvaluationResponse,
  GhostFeaturesPageResponse,
  GhostLocalLossRecord,
  GhostModelComparisonResponse,
  GhostOverviewResponse,
  GhostPredictionRecord,
  GhostSamplingBiasResponse,
  GhostSpeciesListResponse,
  GhostStatusResponse,
  GhostUncertaintyRecord,
  GhostVerificationPlanResponse,
  HealthResponse,
  ImageAnalysisResponse,
  ObservationContext,
  PaginatedAlertsResponse,
  PaginatedObservationsResponse,
  PersistentObservation,
  ReferenceBuildResponse,
  ResearchStatusResponse,
  ResearchAdvice,
  ResearchMatch,
  ResearchQuality,
  ResearchRequest,
  SampleMediaItem,
  ScientificExplanationResponse,
  SimilarityResult,
  VideoAnalysisResponse,
  WildlifeAnalysisResponse,
  WildlifeModelStatus,
} from "../types/api";

const rawBaseUrl = import.meta.env.VITE_API_BASE_URL || "";
export const API_BASE_URL = rawBaseUrl.replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;
  isAborted: boolean;
  isTimeout: boolean;

  constructor(message: string, status = 0, { isAborted = false, isTimeout = false } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.isAborted = isAborted;
    this.isTimeout = isTimeout;
  }
}

export function resolveMediaUrl(rawPath?: string | null): string | null {
  if (!rawPath) return null;
  const cleaned = rawPath.replace(/\\/g, "/").replace(/^\/+/, "");
  if (cleaned.startsWith("http://") || cleaned.startsWith("https://")) {
    return rawPath;
  }
  if (cleaned.startsWith("api/")) {
    return `${API_BASE_URL}/${cleaned}`;
  }
  if (cleaned.startsWith("outputs/")) {
    return `${API_BASE_URL}/api/v1/media/${cleaned}`;
  }
  if (cleaned.startsWith("sample_inputs/")) {
    const sub = cleaned.slice("sample_inputs/".length);
    return `${API_BASE_URL}/api/v1/media/samples/${sub}`;
  }
  return `${API_BASE_URL}/api/v1/media/outputs/${cleaned}`;
}

interface RequestOptions extends RequestInit {
  timeoutMs?: number;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { timeoutMs = appConfig.defaultRequestTimeoutMs, signal: outerSignal, headers, ...rest } =
    options;

  const timeoutController = new AbortController();
  let didTimeout = false;
  const timer = window.setTimeout(() => {
    didTimeout = true;
    timeoutController.abort();
  }, timeoutMs);

  const onOuterAbort = () => timeoutController.abort();
  if (outerSignal) {
    if (outerSignal.aborted) {
      timeoutController.abort();
    } else {
      outerSignal.addEventListener("abort", onOuterAbort, { once: true });
    }
  }

  try {
    const url = `${API_BASE_URL}${path}`;
    const isFormData = rest.body instanceof FormData;
    const response = await fetch(url, {
      ...rest,
      signal: timeoutController.signal,
      headers: isFormData
        ? headers
        : {
            "Content-Type": "application/json",
            ...(headers || {}),
          },
    });

    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const errJson = await response.json();
        if (typeof errJson?.detail === "string") {
          detail = errJson.detail;
        } else if (Array.isArray(errJson?.detail)) {
          detail = errJson.detail.map((d: { msg?: string }) => d.msg || JSON.stringify(d)).join("; ");
        }
      } catch {
        // Fallback to HTTP status message
      }
      throw new ApiError(detail, response.status);
    }

    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      if (didTimeout) {
        throw new ApiError(
          `Request timed out after ${Math.round(timeoutMs / 1000)}s during CPU inference.`,
          0,
          { isAborted: true, isTimeout: true }
        );
      }
      throw new ApiError(
        "Client HTTP request aborted. (Note: any inference already in flight on the backend CPU worker finishes server-side.)",
        0,
        { isAborted: true }
      );
    }
    throw new ApiError(
      err instanceof Error ? err.message : "Network error connecting to WildSense AI backend.",
      0
    );
  } finally {
    window.clearTimeout(timer);
    if (outerSignal) outerSignal.removeEventListener("abort", onOuterAbort);
  }
}

export const apiClient = {
  datasetSummary: () => request<DatasetSummary>("/api/v1/datasets/summary"),
  datasetQuality: () => request<DatasetQuality>("/api/v1/datasets/quality"),
  datasetSamples: (offset: number, limit: number, issues: boolean) =>
    request<DatasetPage>(`/api/v1/datasets/samples?offset=${offset}&limit=${limit}&issues_only=${issues}`),
  importDataset: (manifest_path: string, replace_revision: number) =>
    request<DatasetSummary>("/api/v1/datasets/import", {
      method: "POST", body: JSON.stringify({ manifest_path, replace_revision }),
    }),
  validateDataset: () => request<DatasetQuality>("/api/v1/datasets/validate", { method: "POST" }),
  prepareDatasetSplits: () => request<DatasetSummary>("/api/v1/datasets/prepare-splits", {
    method: "POST", body: "{}",
  }),
  // Health & Model Status
  fetchHealth: (signal?: AbortSignal) => request<HealthResponse>("/api/health", { signal }),
  fetchAudioStatus: (analysisMode?: string, signal?: AbortSignal) =>
    request<AcousticModelStatus>(
      `/api/v1/audio/status${analysisMode ? `?analysis_mode=${encodeURIComponent(analysisMode)}` : ""}`,
      { signal }
    ),
  fetchWildlifeStatus: (signal?: AbortSignal) =>
    request<WildlifeModelStatus>("/api/v1/wildlife/status", { signal }),
  fetchBirdNetStatus: (signal?: AbortSignal) =>
    request<BirdNetModelStatus>("/api/v1/birdnet/status", { signal }),
  fetchAnalyticsStatus: (signal?: AbortSignal) =>
    request<AnalyticsStatus>("/api/v1/analytics/status", { signal }),

  // Sample Media
  listSampleMedia: (signal?: AbortSignal) =>
    request<{ total: number; items: SampleMediaItem[] }>("/api/v1/media/samples", { signal }),
  fetchSampleAsFile: async (item: SampleMediaItem, signal?: AbortSignal): Promise<File> => {
    const res = await fetch(`${API_BASE_URL}${item.url}`, { signal });
    if (!res.ok) throw new ApiError(`Failed to load sample '${item.name}'`, res.status);
    const blob = await res.blob();
    return new File([blob], item.name, { type: blob.type || "application/octet-stream" });
  },

  // Dashboard
  fetchDashboardSummary: (signal?: AbortSignal) =>
    request<DashboardSummaryResponse>("/api/v1/dashboard/summary", { signal }),

  // Computer Vision & Wildlife
  analyzeImage: (
    file: File,
    opts: {
      confidence_threshold?: number;
      save_annotated?: boolean;
      save_result?: boolean;
      sensor_zone?: string;
      session_id?: string;
    } = {},
    signal?: AbortSignal
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    if (opts.confidence_threshold !== undefined)
      fd.append("confidence_threshold", String(opts.confidence_threshold));
    if (opts.save_annotated !== undefined) fd.append("save_annotated", String(opts.save_annotated));
    if (opts.save_result !== undefined) fd.append("save_result", String(opts.save_result));
    if (opts.sensor_zone) fd.append("sensor_zone", opts.sensor_zone);
    if (opts.session_id) fd.append("session_id", opts.session_id);
    return request<ImageAnalysisResponse>("/api/analyze/image", {
      method: "POST",
      body: fd,
      signal,
    });
  },

  analyzeVideo: (
    file: File,
    opts: {
      confidence_threshold?: number;
      frame_stride?: number;
      max_frames?: number;
      save_annotated?: boolean;
      save_result?: boolean;
      sensor_zone?: string;
      session_id?: string;
    } = {},
    signal?: AbortSignal
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    if (opts.confidence_threshold !== undefined)
      fd.append("confidence_threshold", String(opts.confidence_threshold));
    if (opts.frame_stride !== undefined) fd.append("frame_stride", String(opts.frame_stride));
    if (opts.max_frames !== undefined) fd.append("max_frames", String(opts.max_frames));
    if (opts.save_annotated !== undefined) fd.append("save_annotated", String(opts.save_annotated));
    if (opts.save_result !== undefined) fd.append("save_result", String(opts.save_result));
    if (opts.sensor_zone) fd.append("sensor_zone", opts.sensor_zone);
    if (opts.session_id) fd.append("session_id", opts.session_id);
    return request<VideoAnalysisResponse>("/api/analyze/video", {
      method: "POST",
      body: fd,
      signal,
    });
  },

  analyzeWildlife: (
    file: File,
    opts: {
      confidence_threshold?: number;
      top_k?: number;
      country?: string;
      latitude?: number;
      longitude?: number;
      save_annotated?: boolean;
      save_result?: boolean;
      sensor_zone?: string;
      session_id?: string;
    } = {},
    signal?: AbortSignal
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    if (opts.confidence_threshold !== undefined)
      fd.append("confidence_threshold", String(opts.confidence_threshold));
    if (opts.top_k !== undefined) fd.append("top_k", String(opts.top_k));
    if (opts.country) fd.append("country", opts.country);
    if (opts.latitude !== undefined) fd.append("latitude", String(opts.latitude));
    if (opts.longitude !== undefined) fd.append("longitude", String(opts.longitude));
    if (opts.save_annotated !== undefined) fd.append("save_annotated", String(opts.save_annotated));
    if (opts.save_result !== undefined) fd.append("save_result", String(opts.save_result));
    if (opts.sensor_zone) fd.append("sensor_zone", opts.sensor_zone);
    if (opts.session_id) fd.append("session_id", opts.session_id);
    return request<WildlifeAnalysisResponse>("/api/v1/wildlife/analyze", {
      method: "POST",
      body: fd,
      signal,
    });
  },

  // Audio & BirdNET
  analyzeAudio: (
    file: File,
    opts: {
      analysis_mode?: string;
      confidence_threshold?: number;
      top_k?: number;
      include_embeddings?: boolean;
      latitude?: number;
      longitude?: number;
      recording_date?: string;
      save_result?: boolean;
      sensor_zone?: string;
      session_id?: string;
    } = {},
    signal?: AbortSignal
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    if (opts.analysis_mode) fd.append("analysis_mode", opts.analysis_mode);
    if (opts.confidence_threshold !== undefined)
      fd.append("confidence_threshold", String(opts.confidence_threshold));
    if (opts.top_k !== undefined) fd.append("top_k", String(opts.top_k));
    if (opts.include_embeddings !== undefined)
      fd.append("include_embeddings", String(opts.include_embeddings));
    if (opts.latitude !== undefined) fd.append("latitude", String(opts.latitude));
    if (opts.longitude !== undefined) fd.append("longitude", String(opts.longitude));
    if (opts.recording_date) fd.append("recording_date", opts.recording_date);
    if (opts.save_result !== undefined) fd.append("save_result", String(opts.save_result));
    if (opts.sensor_zone) fd.append("sensor_zone", opts.sensor_zone);
    if (opts.session_id) fd.append("session_id", opts.session_id);
    return request<AudioAnalysisResponse>("/api/v1/audio/analyze", {
      method: "POST",
      body: fd,
      signal,
    });
  },

  analyzeBirdNet: (
    file: File,
    opts: {
      confidence_threshold?: number;
      top_k?: number;
      overlap_sec?: number;
      latitude?: number;
      longitude?: number;
      recording_date?: string;
      apply_geo_filter?: boolean;
      include_non_species?: boolean;
      save_result?: boolean;
      sensor_zone?: string;
      session_id?: string;
    } = {},
    signal?: AbortSignal
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    if (opts.confidence_threshold !== undefined)
      fd.append("confidence_threshold", String(opts.confidence_threshold));
    if (opts.top_k !== undefined) fd.append("top_k", String(opts.top_k));
    if (opts.overlap_sec !== undefined) fd.append("overlap_sec", String(opts.overlap_sec));
    if (opts.latitude !== undefined) fd.append("latitude", String(opts.latitude));
    if (opts.longitude !== undefined) fd.append("longitude", String(opts.longitude));
    if (opts.recording_date) fd.append("recording_date", opts.recording_date);
    if (opts.apply_geo_filter !== undefined)
      fd.append("apply_geo_filter", String(opts.apply_geo_filter));
    if (opts.include_non_species !== undefined)
      fd.append("include_non_species", String(opts.include_non_species));
    if (opts.save_result !== undefined) fd.append("save_result", String(opts.save_result));
    if (opts.sensor_zone) fd.append("sensor_zone", opts.sensor_zone);
    if (opts.session_id) fd.append("session_id", opts.session_id);
    return request<BirdNetAnalysisResponse>("/api/v1/birdnet/analyze", {
      method: "POST",
      body: fd,
      signal,
    });
  },

  // Fusion
  fuseEvents: (
    payload: {
      events: DetectionEvent[];
      context?: ObservationContext | null;
      audio_signal_summary?: Record<string, unknown> | null;
      min_model_score?: number;
    },
    saveResult = false,
    signal?: AbortSignal
  ) =>
    request<FusionResponse>(`/api/v1/fusion/events?save_result=${saveResult}`, {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),

  analyzeAndFuse: (
    opts: {
      image?: File | null;
      video?: File | null;
      audio?: File | null;
      context?: ObservationContext;
      vision_confidence_threshold?: number;
      audio_confidence_threshold?: number;
      audio_analysis_mode?: string;
      save_annotated_vision?: boolean;
      save_result?: boolean;
    },
    signal?: AbortSignal
  ) => {
    const fd = new FormData();
    if (opts.image) fd.append("image", opts.image);
    if (opts.video) fd.append("video", opts.video);
    if (opts.audio) fd.append("audio", opts.audio);
    if (opts.context) fd.append("context_json", JSON.stringify(opts.context));
    if (opts.vision_confidence_threshold !== undefined)
      fd.append("vision_confidence_threshold", String(opts.vision_confidence_threshold));
    if (opts.audio_confidence_threshold !== undefined)
      fd.append("audio_confidence_threshold", String(opts.audio_confidence_threshold));
    if (opts.audio_analysis_mode) fd.append("audio_analysis_mode", opts.audio_analysis_mode);
    if (opts.save_annotated_vision !== undefined)
      fd.append("save_annotated_vision", String(opts.save_annotated_vision));
    if (opts.save_result !== undefined) fd.append("save_result", String(opts.save_result));
    return request<FusionResponse>("/api/v1/fusion/analyze", {
      method: "POST",
      body: fd,
      signal,
    });
  },

  // Analytics (Phase 6A)
  listEmbeddings: (params?: { model_name?: string; sensor_zone?: string; limit?: number }, signal?: AbortSignal) => {
    const sp = new URLSearchParams();
    if (params?.model_name) sp.set("model_name", params.model_name);
    if (params?.sensor_zone) sp.set("sensor_zone", params.sensor_zone);
    if (params?.limit) sp.set("limit", String(params.limit));
    return request<EmbeddingRecord[]>(`/api/v1/analytics/embeddings?${sp.toString()}`, { signal });
  },
  storeEmbeddings: (records: Partial<EmbeddingRecord>[], signal?: AbortSignal) =>
    request<EmbeddingRecord[]>("/api/v1/analytics/embeddings", {
      method: "POST",
      body: JSON.stringify(records),
      signal,
    }),
  searchSimilarity: (payload: Record<string, unknown>, signal?: AbortSignal) =>
    request<SimilarityResult>("/api/v1/analytics/similarity", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  trainAnomalyBaseline: (payload: Record<string, unknown>, signal?: AbortSignal) =>
    request<AnomalyResult>("/api/v1/analytics/anomaly/train", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  detectAnomalies: (payload: Record<string, unknown>, signal?: AbortSignal) =>
    request<AnomalyResult>("/api/v1/analytics/anomaly/detect", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  clusterEmbeddings: (payload: Record<string, unknown>, signal?: AbortSignal) =>
    request<ClusterResult>("/api/v1/analytics/cluster", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  computeBiodiversity: (payload: Record<string, unknown>, signal?: AbortSignal) =>
    request<BiodiversitySummary>("/api/v1/analytics/biodiversity", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),

  // Observations & Verification (Phase 6B)
  listObservations: (
    params: {
      limit?: number;
      offset?: number;
      sort_by?: string;
      sort_order?: "asc" | "desc";
      species?: string;
      taxon_rank?: string;
      modality?: string;
      sensor_zone?: string;
      verification_status?: string;
      start_date?: string;
      end_date?: string;
    } = {},
    signal?: AbortSignal
  ) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && String(v).trim() !== "") sp.set(k, String(v));
    });
    return request<PaginatedObservationsResponse>(`/api/v1/observations?${sp.toString()}`, {
      signal,
    });
  },
  getObservation: (id: string, signal?: AbortSignal) =>
    request<PersistentObservation>(`/api/v1/observations/${encodeURIComponent(id)}`, { signal }),
  saveObservations: (payload: Record<string, unknown>, signal?: AbortSignal) =>
    request<{
      session_id: string;
      saved_observations: PersistentObservation[];
      superseded_observation_ids: string[];
      duplicate_skipped_count: number;
      triggered_alert_ids: string[];
    }>("/api/v1/observations", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  verifyObservation: (
    id: string,
    payload: {
      status: "confirmed" | "rejected" | "uncertain";
      corrected_common_name?: string;
      corrected_species?: string;
      corrected_taxon_rank?: string;
      review_notes?: string;
      reviewer_id: string;
    },
    signal?: AbortSignal
  ) =>
    request<PersistentObservation>(`/api/v1/observations/${encodeURIComponent(id)}/verify`, {
      method: "PATCH",
      body: JSON.stringify(payload),
      signal,
    }),
  deleteObservation: (id: string, signal?: AbortSignal) =>
    request<{ deleted: boolean; observation_id: string; updated_alerts_count: number }>(
      `/api/v1/observations/${encodeURIComponent(id)}`,
      { method: "DELETE", signal }
    ),
  exportObservationsUrl: (params: Record<string, string | undefined>) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v && v.trim()) sp.set(k, v.trim());
    });
    return `${API_BASE_URL}/api/v1/observations/export?${sp.toString()}`;
  },

  // Alerts & Rules
  listAlerts: (
    params: { status?: string; severity?: string; rule_id?: string; limit?: number; offset?: number } = {},
    signal?: AbortSignal
  ) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && String(v).trim() !== "") sp.set(k, String(v));
    });
    return request<PaginatedAlertsResponse>(`/api/v1/alerts?${sp.toString()}`, { signal });
  },
  updateAlertStatus: (
    alertId: string,
    payload: {
      status: "open" | "acknowledged" | "resolved" | "dismissed";
      updated_by?: string;
      notes?: string;
    },
    signal?: AbortSignal
  ) =>
    request<AlertRecord>(`/api/v1/alerts/${encodeURIComponent(alertId)}/status`, {
      method: "PATCH",
      body: JSON.stringify(payload),
      signal,
    }),
  listRules: (signal?: AbortSignal) => request<DecisionRule[]>("/api/v1/rules", { signal }),
  patchRule: (
    ruleId: string,
    payload: { enabled?: boolean; severity?: string; cooldown_sec?: number; recommended_action?: string },
    signal?: AbortSignal
  ) =>
    request<DecisionRule>(`/api/v1/rules/${encodeURIComponent(ruleId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
      signal,
    }),
  evaluateRules: (payload: Record<string, unknown>, signal?: AbortSignal) =>
    request<Record<string, unknown>>("/api/v1/rules/evaluate", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),

  // BioNovel Open-Set Discovery (Phase 3)
  fetchDiscoveryStatus: (signal?: AbortSignal) =>
    request<DiscoveryStatusResponse>("/api/v1/discovery/status", { signal }),
  buildDiscoveryReference: (rebuild = true, signal?: AbortSignal) =>
    request<ReferenceBuildResponse>("/api/v1/discovery/reference/build", {
      method: "POST",
      body: JSON.stringify({ rebuild }),
      signal,
    }),
  analyzeDiscovery: (payload: Record<string, unknown>, signal?: AbortSignal) =>
    request<DiscoveryAnalysisResponse>("/api/v1/discovery/analyze", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),

  // Scientific Investigation Copilot & Adaption Research Lab (Phase 4)
  researchQuality: () => request<ResearchQuality>("/api/v1/research/dataset-summary"),
  researchSearch: (q: string, category: string, signal?: AbortSignal) => {
    const params = new URLSearchParams({ q });
    if (category) params.set("category", category);
    return request<ResearchMatch[]>(`/api/v1/research/search?${params}`, { signal });
  },
  recommend: (payload: ResearchRequest, signal?: AbortSignal) =>
    request<ResearchAdvice>("/api/v1/research/recommend", {
      method: "POST", body: JSON.stringify(payload), signal,
    }),
  fetchResearchStatus: (signal?: AbortSignal) =>
    request<ResearchStatusResponse>("/api/v1/research/status", { signal }),
  fetchAdaptionStatus: (signal?: AbortSignal) =>
    request<AdaptionStatusResponse>("/api/v1/research/adaption/status", { signal }),
  fetchResearchEvaluation: (signal?: AbortSignal) =>
    request<AdaptionEvaluationResponse>("/api/v1/research/evaluation", { signal }),
  explainDiscovery: (
    discoveryResult: DiscoveryAnalysisResponse,
    topKExamples = 3,
    signal?: AbortSignal
  ) =>
    request<ScientificExplanationResponse>("/api/v1/research/explain", {
      method: "POST",
      body: JSON.stringify({
        discovery_result: discoveryResult,
        top_k_examples: topKExamples,
      }),
      signal,
    }),

  // Ghost Population bonus mission (Phase 4A)
  fetchGhostStatus: (signal?: AbortSignal) =>
    request<GhostStatusResponse>("/api/v1/ghost/status", { signal }),
  fetchGhostOverview: (signal?: AbortSignal) =>
    request<GhostOverviewResponse>("/api/v1/ghost/overview", { signal }),
  fetchGhostDataQuality: (signal?: AbortSignal) =>
    request<GhostDataQualityResponse>("/api/v1/ghost/data-quality", { signal }),
  fetchGhostBaseline: (signal?: AbortSignal) =>
    request<GhostBaselineResponse>("/api/v1/ghost/baseline", { signal }),
  fetchGhostSpecies: (signal?: AbortSignal) =>
    request<GhostSpeciesListResponse>("/api/v1/ghost/species", { signal }),
  fetchGhostFeatures: (
    params: {
      site_id?: string;
      wave?: string;
      region?: string;
      species_id?: string;
      split?: string;
      limit?: number;
      offset?: number;
    } = {},
    signal?: AbortSignal
  ) => {
    const qs = new URLSearchParams();
    if (params.wave) qs.set("wave", params.wave);
    if (params.region) qs.set("region", params.region);
    if (params.species_id) qs.set("species_id", params.species_id);
    if (params.split) qs.set("split", params.split);
    if (params.site_id) qs.set("site_id", params.site_id);
    if (params.limit != null) qs.set("limit", String(params.limit));
    if (params.offset != null) qs.set("offset", String(params.offset));
    const qstr = qs.toString();
    return request<GhostFeaturesPageResponse>(`/api/v1/ghost/features${qstr ? `?${qstr}` : ""}`, {
      signal,
    });
  },
  fetchGhostModelComparison: (signal?: AbortSignal) =>
    request<GhostModelComparisonResponse>("/api/v1/ghost/model-comparison", { signal }),
  fetchGhostEvaluation: (signal?: AbortSignal) =>
    request<GhostEvaluationResponse>("/api/v1/ghost/evaluation", { signal }),
  fetchGhostTrends: (signal?: AbortSignal) =>
    request<GhostSamplingBiasResponse>("/api/v1/ghost/trends", { signal }),
  fetchGhostVerificationPlan: (budget?: number, scope?: string, signal?: AbortSignal) => {
    const qs = new URLSearchParams();
    if (budget != null) qs.set("budget", String(budget));
    if (scope) qs.set("scope", scope);
    const qstr = qs.toString();
    return request<GhostVerificationPlanResponse>(
      `/api/v1/ghost/verification-plan${qstr ? `?${qstr}` : ""}`,
      { signal }
    );
  },
  fetchGhostPredictions: (
    params: {
      site_id?: string;
      species_id?: string;
      wave?: string;
      region?: string;
      partition?: string;
      limit?: number;
      offset?: number;
    } = {},
    signal?: AbortSignal
  ) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v != null && v !== "") qs.set(k, String(v));
    });
    const qstr = qs.toString();
    return request<{ total: number; items: GhostPredictionRecord[] }>(
      `/api/v1/ghost/predictions${qstr ? `?${qstr}` : ""}`,
      { signal }
    );
  },
  fetchGhostLocalLoss: (
    params: {
      site_id?: string;
      region?: string;
      species_id?: string;
      partition?: string;
      change_category?: string;
      limit?: number;
    } = {},
    signal?: AbortSignal
  ) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v != null && v !== "") qs.set(k, String(v));
    });
    const qstr = qs.toString();
    return request<{
      total: number;
      category_counts: Record<string, number>;
      items: GhostLocalLossRecord[];
    }>(`/api/v1/ghost/local-loss${qstr ? `?${qstr}` : ""}`, { signal });
  },
  fetchGhostUncertainty: (
    params: { region?: string; wave?: string; partition?: string; limit?: number } = {},
    signal?: AbortSignal
  ) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v != null && v !== "") qs.set(k, String(v));
    });
    const qstr = qs.toString();
    return request<{ total: number; items: GhostUncertaintyRecord[] }>(
      `/api/v1/ghost/uncertainty${qstr ? `?${qstr}` : ""}`,
      { signal }
    );
  },
};

export interface OrchestratedAnalysisResult {
  mode: AnalysisMode;
  sessionId: string;
  elapsedMs: number;
  stagesRun: string[];
  yoloImage?: ImageAnalysisResponse | null;
  yoloVideo?: VideoAnalysisResponse | null;
  wildlife?: WildlifeAnalysisResponse | null;
  audio?: AudioAnalysisResponse | null;
  birdnet?: BirdNetAnalysisResponse | null;
  fusion?: FusionResponse | null;
  discovery?: DiscoveryAnalysisResponse | null;
  anomalyCheck?: AnomalyResult | null;
  similarityCheck?: SimilarityResult | null;
  persistence?: {
    savedCount: number;
    triggeredAlertsCount: number;
  } | null;
  nonFatalWarnings: string[];
}

/**
 * Frontend orchestrator mapping Fast, Wildlife Discovery, and Deep Analysis modes
 * explicitly to real implemented FastAPI endpoints without faking backend automation.
 */
export async function orchestrateMultimodalAnalysis(
  params: {
    mode: AnalysisMode;
    image?: File | null;
    video?: File | null;
    audio?: File | null;
    pilotReady?: boolean;
    context: ObservationContext;
    confidenceThreshold: number;
    saveResults: boolean;
    onStage?: (stageLabel: string) => void;
  },
  signal?: AbortSignal
): Promise<OrchestratedAnalysisResult> {
  const t0 = performance.now();
  const sessionId = params.context.session_id || `ui-${Date.now()}`;
  const ctxWithSession: ObservationContext = { ...params.context, session_id: sessionId };
  const nonFatalWarnings: string[] = [];
  const stagesRun: string[] = [];

  let yoloImage: ImageAnalysisResponse | null = null;
  let yoloVideo: VideoAnalysisResponse | null = null;
  let wildlife: WildlifeAnalysisResponse | null = null;
  let audio: AudioAnalysisResponse | null = null;
  let birdnet: BirdNetAnalysisResponse | null = null;
  let fusion: FusionResponse | null = null;
  let discovery: DiscoveryAnalysisResponse | null = null;
  let anomalyCheck: AnomalyResult | null = null;
  let similarityCheck: SimilarityResult | null = null;
  let persistence: { savedCount: number; triggeredAlertsCount: number } | null = null;

  const collectedEvents: DetectionEvent[] = [];

  // Visual Execution
  if (params.image) {
    if (params.mode === "fast" || params.mode === "deep_analysis") {
      params.onStage?.("Running YOLO11n object detection...");
      stagesRun.push("YOLO11n Image");
      yoloImage = await apiClient.analyzeImage(
        params.image,
        { confidence_threshold: params.confidenceThreshold, save_annotated: true },
        signal
      );
      collectedEvents.push(...yoloImage.detections);
    }

    if (params.mode === "wildlife_discovery" || params.mode === "deep_analysis") {
      params.onStage?.("Running MegaDetector v5a + SpeciesNet...");
      try {
        wildlife = await apiClient.analyzeWildlife(
          params.image,
          {
            confidence_threshold: params.confidenceThreshold,
            latitude: ctxWithSession.latitude ?? undefined,
            longitude: ctxWithSession.longitude ?? undefined,
            save_annotated: true,
          },
          signal
        );
        stagesRun.push("MegaDetector + SpeciesNet");
        collectedEvents.push(...wildlife.detections);
      } catch (err) {
        if (err instanceof ApiError && err.isAborted) throw err;
        nonFatalWarnings.push(
          `SpeciesNet skipped/unavailable: ${err instanceof Error ? err.message : String(err)}`
        );
      }
    }
  }

  if (params.video) {
    params.onStage?.("Extracting frames & tracking objects (YOLO11n)...");
    stagesRun.push("YOLO11n Video Tracker");
    yoloVideo = await apiClient.analyzeVideo(
      params.video,
      { confidence_threshold: params.confidenceThreshold, save_annotated: true },
      signal
    );
    collectedEvents.push(...yoloVideo.detections);
  }

  // Acoustic Execution
  if (params.audio) {
    if (params.mode === "fast") {
      params.onStage?.("Running acoustic DSP + YAMNet (16 kHz)...");
      stagesRun.push("YAMNet (AudioSet 521)");
      audio = await apiClient.analyzeAudio(
        params.audio,
        {
          analysis_mode: "yamnet",
          confidence_threshold: params.confidenceThreshold,
          include_embeddings: true,
          sensor_zone: ctxWithSession.sensor_zone ?? undefined,
          session_id: sessionId,
        },
        signal
      );
      collectedEvents.push(...audio.predictions);
    } else if (params.mode === "wildlife_discovery") {
      params.onStage?.("Running BirdNET V2.4 species classification (48 kHz)...");
      stagesRun.push("BirdNET V2.4");
      birdnet = await apiClient.analyzeBirdNet(
        params.audio,
        {
          confidence_threshold: params.confidenceThreshold,
          latitude: ctxWithSession.latitude ?? undefined,
          longitude: ctxWithSession.longitude ?? undefined,
          apply_geo_filter: ctxWithSession.latitude != null && ctxWithSession.longitude != null,
          sensor_zone: ctxWithSession.sensor_zone ?? undefined,
          session_id: sessionId,
        },
        signal
      );
      collectedEvents.push(...birdnet.detection_events);
    } else {
      // deep_analysis: combined YAMNet (1024-D embeddings) + BirdNET V2.4 (48 kHz species)
      params.onStage?.("Running combined YAMNet (16 kHz + 1024-D) & BirdNET V2.4 (48 kHz)...");
      stagesRun.push("Combined Acoustic (YAMNet + BirdNET V2.4)");
      audio = await apiClient.analyzeAudio(
        params.audio,
        {
          analysis_mode: "combined",
          confidence_threshold: params.confidenceThreshold,
          include_embeddings: true,
          latitude: ctxWithSession.latitude ?? undefined,
          longitude: ctxWithSession.longitude ?? undefined,
          sensor_zone: ctxWithSession.sensor_zone ?? undefined,
          session_id: sessionId,
        },
        signal
      );
      collectedEvents.push(...audio.predictions);
    }
  }

  if (!yoloImage && !yoloVideo && !wildlife && !audio && !birdnet) {
    throw new Error(nonFatalWarnings.join(" ") || "No analysis pipeline ran. Check local models and file type.");
  }

  // Multimodal Evidence Fusion (fuses collected visual/acoustic events + signal summary cleanly)
  if (collectedEvents.length > 0 || audio?.summary_features) {
    params.onStage?.("Fusing multimodal evidence & resolving taxonomy...");
    stagesRun.push("Multimodal Fusion Engine");
    fusion = await apiClient.fuseEvents(
      {
        events: collectedEvents,
        context: ctxWithSession,
        audio_signal_summary: audio?.summary_features
          ? (audio.summary_features as unknown as Record<string, unknown>)
          : null,
      },
      false,
      signal
    );
  }

  // Optional Phase 6A ML Checks in Deep Analysis when real YAMNet embedding & baselines exist
  const meanEmb = audio?.recording_summary?.mean_embedding;
  if (params.pilotReady && params.mode === "deep_analysis" && meanEmb && meanEmb.length === 1024) {
    params.onStage?.("Querying acoustic similarity & anomaly baseline...");
    try {
      const embRecord = {
        source: params.audio?.name || "deep_analysis_audio",
        level: "recording",
        model_name: "yamnet-tflite",
        model_version: "1.0",
        embedding_dim: 1024,
        vector: meanEmb,
        sensor_zone: ctxWithSession.sensor_zone,
        labels: audio?.recording_summary.top_sounds.slice(0, 5).map((s) => s.label) || [],
      };
      similarityCheck = await apiClient.searchSimilarity(
        {
          query_embedding: embRecord,
          top_k: 5,
          exclude_same_source: true,
        },
        signal
      );
      stagesRun.push("Cosine Similarity Search");

      const analyticsSt = await apiClient.fetchAnalyticsStatus(signal);
      if (analyticsSt.persisted_anomaly_baselines.length > 0) {
        anomalyCheck = await apiClient.detectAnomalies(
          {
            baseline_name: analyticsSt.persisted_anomaly_baselines[0],
            embeddings: [embRecord],
          },
          signal
        );
        stagesRun.push(`IsolationForest (${analyticsSt.persisted_anomaly_baselines[0]})`);
      } else {
        nonFatalWarnings.push("No trained acoustic anomaly baseline exists yet; anomaly check skipped.");
      }
    } catch (err) {
      if (err instanceof ApiError && err.isAborted) throw err;
      nonFatalWarnings.push(`Phase 6A analytics check skipped: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  // BioNovel Open-Set Discovery Decision (Phase 3)
  try {
    params.onStage?.("Evaluating BioNovel open-set discovery decision...");
    stagesRun.push("BioNovel Discovery Engine");
    const visionEvents = [
      ...(yoloImage?.detections || []),
      ...(yoloVideo?.detections || []),
      ...(wildlife?.detections || []),
    ];
    const audioEvents = [
      ...(audio?.predictions || []),
      ...(birdnet?.detection_events || []),
    ];
    const embPayload =
      meanEmb && meanEmb.length === 1024
        ? {
            source: params.audio?.name || "audio_upload",
            level: "recording",
            model_name: "yamnet-tflite",
            model_version: "1.0",
            embedding_dim: 1024,
            vector: meanEmb,
            sensor_zone: ctxWithSession.sensor_zone,
            labels: audio?.recording_summary.top_sounds.slice(0, 5).map((s) => s.label) || [],
          }
        : null;
    discovery = await apiClient.analyzeDiscovery(
      {
        source: params.image?.name || params.video?.name || params.audio?.name || "multimodal_session",
        vision_detections: visionEvents,
        wildlife_detections: wildlife?.wildlife_detections ?? [],
        audio_predictions: audioEvents,
        birdnet_predictions: birdnet?.predictions || [],
        audio_summary_features: audio?.summary_features || null,
        audio_embedding: embPayload,
        fusion_response: fusion || null,
        image_quality: yoloImage?.image_dimensions
          ? {
              valid: true,
              width: yoloImage.image_dimensions.width,
              height: yoloImage.image_dimensions.height,
            }
          : null,
        context: ctxWithSession,
        anomaly_result: anomalyCheck || null,
      },
      signal
    );
  } catch (err) {
    if (err instanceof ApiError && err.isAborted) throw err;
    nonFatalWarnings.push(
      `BioNovel open-set decision unavailable: ${err instanceof Error ? err.message : String(err)}`
    );
  }

  // Explicit Persistence to SQLite when requested
  if (params.saveResults && (collectedEvents.length > 0 || (fusion?.observations?.length ?? 0) > 0)) {
    params.onStage?.("Persisting observations, embeddings & evaluating decision rules...");
    stagesRun.push("SQLite Persistence & Decision Rules");
    const saveRes = await apiClient.saveObservations(
      {
        session_id: sessionId,
        source_pipeline: `ui_${params.mode}`,
        sensor_id: ctxWithSession.sensor_id,
        sensor_zone: ctxWithSession.sensor_zone,
        capture_timestamp: ctxWithSession.capture_timestamp || ctxWithSession.recording_start_timestamp,
        latitude: ctxWithSession.latitude,
        longitude: ctxWithSession.longitude,
        events: collectedEvents,
        fused_observations: fusion?.observations || [],
        evaluate_rules: true,
      },
      signal
    );
    persistence = {
      savedCount: saveRes.saved_observations.length,
      triggeredAlertsCount: saveRes.triggered_alert_ids.length,
    };

    if (meanEmb && meanEmb.length === 1024) {
      await apiClient.storeEmbeddings(
        [
          {
            source: params.audio?.name || "audio_upload",
            observation_id: saveRes.saved_observations[0]?.observation_id ?? null,
            level: "recording",
            model_name: "yamnet-tflite",
            model_version: "1.0",
            embedding_dim: 1024,
            vector: meanEmb,
            sensor_zone: ctxWithSession.sensor_zone,
            labels: audio?.recording_summary.top_sounds.slice(0, 5).map((s) => s.label) || [],
          },
        ],
        signal
      );
    }
  }

  return {
    mode: params.mode,
    sessionId,
    elapsedMs: Math.round(performance.now() - t0),
    stagesRun,
    yoloImage,
    yoloVideo,
    wildlife,
    audio,
    birdnet,
    fusion,
    discovery,
    anomalyCheck,
    similarityCheck,
    persistence,
    nonFatalWarnings,
  };
}
