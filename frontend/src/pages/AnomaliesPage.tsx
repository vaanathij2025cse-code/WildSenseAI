import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Play, Radar, RefreshCw, Search } from "lucide-react";
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { appConfig } from "../config/appConfig";
import { apiClient } from "../services/apiClient";
import type {
  AnalyticsStatus,
  AnomalyResult,
  ClusterResult,
  EmbeddingRecord,
  SimilarityResult,
} from "../types/api";
import { useToast } from "../components/ToastProvider";
import {
  Card,
  EmptyState,
  ErrorBanner,
  IndeterminateProgress,
  MetricCard,
  SectionHeader,
} from "../components/ui";

const CLUSTER_COLORS = ["#34d399", "#38bdf8", "#a78bfa", "#fbbf24", "#f472b6", "#2dd4bf"];

export function AnomaliesPage() {
  const { pushToast } = useToast();
  const [status, setStatus] = useState<AnalyticsStatus | null>(null);
  const [embeddings, setEmbeddings] = useState<EmbeddingRecord[]>([]);
  const [eps, setEps] = useState(0.35);
  const [minSamples, setMinSamples] = useState(2);
  const [baselineName, setBaselineName] = useState("field_baseline");
  const [selectedEmbId, setSelectedEmbId] = useState("");

  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [clusterRes, setClusterRes] = useState<ClusterResult | null>(null);
  const [simRes, setSimRes] = useState<SimilarityResult | null>(null);
  const [trainRes, setTrainRes] = useState<AnomalyResult | null>(null);
  const [detectRes, setDetectRes] = useState<AnomalyResult | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [st, embs] = await Promise.all([
        apiClient.fetchAnalyticsStatus(),
        apiClient.listEmbeddings({ model_name: "yamnet-tflite", limit: 300 }),
      ]);
      setStatus(st);
      setEmbeddings(embs);
      if (embs.length > 0 && !selectedEmbId) {
        setSelectedEmbId(embs[0].embedding_id);
      }
      if (st.persisted_anomaly_baselines.length > 0) {
        setBaselineName(st.persisted_anomaly_baselines[0]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load analytics status.");
    } finally {
      setLoading(false);
    }
  }, [selectedEmbId]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const runCluster = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await apiClient.clusterEmbeddings({
        embeddings: embeddings.length > 0 ? embeddings : undefined,
        eps,
        min_samples: minSamples,
        model_name: "yamnet-tflite",
        include_pca: true,
      });
      setClusterRes(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "DBSCAN clustering failed.");
    } finally {
      setBusy(false);
    }
  };

  const runSimilarity = async () => {
    if (!selectedEmbId) return;
    setBusy(true);
    setError(null);
    try {
      const res = await apiClient.searchSimilarity({
        query_embedding_id: selectedEmbId,
        top_k: 5,
        exclude_same_source: true,
      });
      setSimRes(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Similarity search failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleTrainBaseline = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await apiClient.trainAnomalyBaseline({
        baseline_name: baselineName,
        embeddings,
        is_demonstration: true,
        notes: "Trained from stored UI embeddings",
      });
      setTrainRes(res);
      pushToast({
        type: res.status === "trained" ? "success" : "warning",
        title: `Baseline Status: ${res.status}`,
        message: res.warnings[0] || `Processed ${res.sample_count} embedding(s).`,
      });
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Baseline training failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleDetectAnomalies = async () => {
    if (embeddings.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      const res = await apiClient.detectAnomalies({
        baseline_name: baselineName,
        embeddings,
      });
      setDetectRes(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Anomaly detection failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} onRetry={loadData} />}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Stored YAMNet Embeddings"
          value={status?.stored_embeddings_count ?? 0}
          subtext="1024-D L2-normalized vectors"
          icon={Radar}
          tone="sage"
        />
        <MetricCard
          label="Persisted Anomaly Baselines"
          value={status?.persisted_anomaly_baselines.length ?? 0}
          subtext={status?.persisted_anomaly_baselines.join(", ") || "None trained yet"}
        />
        <MetricCard
          label="DBSCAN Clusters"
          value={clusterRes ? clusterRes.cluster_count : "—"}
          subtext={clusterRes ? `${clusterRes.noise_count} noise point(s)` : "Run clustering below"}
        />
        <MetricCard
          label="Flagged Acoustic Outliers"
          value={detectRes ? detectRes.anomaly_count : "—"}
          subtext={detectRes ? `Status: ${detectRes.status}` : "Requires persisted baseline"}
          tone={(detectRes?.anomaly_count ?? 0) > 0 ? "amber" : "default"}
        />
      </div>

      {loading ? (
        <IndeterminateProgress label="Loading stored embeddings and anomaly model baselines..." />
      ) : embeddings.length === 0 ? (
        <EmptyState
          icon={Radar}
          title="No Stored Acoustic Embeddings Available"
          description="Analyze audio clips in Acoustic Lab or Multimodal Analyzer with 'Save observations & store 1024-D YAMNet embedding' enabled to explore similarity, clustering, and anomaly baselines."
        />
      ) : (
        <>
          {/* DBSCAN + 2D PCA Explorer */}
          {appConfig.features.enableAcousticClustering && (
            <Card>
              <SectionHeader
                title="DBSCAN Cosine Clustering & Separate 2D PCA Projection"
                subtitle="Clustering runs strictly in normalized 1024-D space; clusters never assign species names automatically"
                right={
                  <button
                    type="button"
                    disabled={busy}
                    onClick={runCluster}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                  >
                    <Play className="h-3.5 w-3.5" /> Run DBSCAN + PCA
                  </button>
                }
              />

              <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
                <label className="text-xs">
                  <span className="text-slate-400">Cosine eps ({eps.toFixed(2)})</span>
                  <input
                    type="range"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={eps}
                    onChange={(e) => setEps(Number(e.target.value))}
                    className="mt-2 w-full accent-emerald-500"
                  />
                </label>
                <label className="text-xs">
                  <span className="text-slate-400">min_samples</span>
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={minSamples}
                    onChange={(e) => setMinSamples(Number(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
                  />
                </label>
                <div className="flex items-end">
                  <button
                    type="button"
                    onClick={loadData}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#24362e] bg-[#16241e] px-3 py-1.5 text-xs text-slate-200"
                  >
                    <RefreshCw className="h-3.5 w-3.5" /> Reload Store ({embeddings.length})
                  </button>
                </div>
              </div>

              {clusterRes && (
                <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
                  <div className="h-72 lg:col-span-2 rounded-xl border border-[#203029] bg-[#0b1310] p-2">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart>
                        <CartesianGrid stroke="#1d2d26" />
                        <XAxis
                          type="number"
                          dataKey="pca_x"
                          name="PCA-1"
                          tick={{ fill: "#94a3b8", fontSize: 10 }}
                        />
                        <YAxis
                          type="number"
                          dataKey="pca_y"
                          name="PCA-2"
                          tick={{ fill: "#94a3b8", fontSize: 10 }}
                        />
                        <Tooltip
                          cursor={{ strokeDasharray: "3 3" }}
                          contentStyle={{ backgroundColor: "#111c17", borderColor: "#24362e", fontSize: 12 }}
                          formatter={(value: unknown, name: unknown) => [String(value), String(name)]}
                        />
                        <Scatter name="Embeddings" data={clusterRes.points}>
                          {clusterRes.points.map((pt) => (
                            <Cell
                              key={pt.embedding_id}
                              fill={
                                pt.is_noise
                                  ? "#f87171"
                                  : CLUSTER_COLORS[pt.cluster_id % CLUSTER_COLORS.length]
                              }
                            />
                          ))}
                        </Scatter>
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="space-y-3 text-xs">
                    <p className="font-semibold text-slate-200">
                      Cluster Summaries (PCA Var:{" "}
                      {clusterRes.pca_explained_variance_ratio
                        .map((v) => `${(v * 100).toFixed(1)}%`)
                        .join(", ")}
                      )
                    </p>
                    {clusterRes.clusters.length === 0 ? (
                      <p className="text-slate-400">All points flagged as noise (-1) at current eps.</p>
                    ) : (
                      <div className="max-h-56 space-y-2 overflow-y-auto">
                        {clusterRes.clusters.map((c) => (
                          <div
                            key={c.cluster_id}
                            className="rounded-lg border border-[#24362e] bg-[#0e1713] p-2.5"
                          >
                            <div className="flex justify-between font-semibold">
                              <span>Cluster #{c.cluster_id} (size {c.size})</span>
                              <span className="font-mono text-emerald-300">
                                cos={c.mean_intra_cosine_similarity.toFixed(3)}
                              </span>
                            </div>
                            <p className="mt-1 text-[11px] text-slate-400">
                              Rep: {c.representative_source}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                    <p className="text-[11px] text-amber-200/80">{clusterRes.note}</p>
                  </div>
                </div>
              )}
            </Card>
          )}

          {/* Isolation Forest Baseline & Similarity Lookup */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {appConfig.features.enableBaselineTraining && (
              <Card>
                <SectionHeader
                  title="Isolation Forest Anomaly Baseline"
                  subtitle={`Minimum required baseline samples: ${String(status?.config.min_anomaly_samples ?? 12)}`}
                />
                <div className="mt-3 flex flex-wrap items-end gap-2">
                  <label className="min-w-[180px] flex-1 text-xs">
                    <span className="text-slate-400">Baseline Name</span>
                    <input
                      type="text"
                      value={baselineName}
                      onChange={(e) => setBaselineName(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
                    />
                  </label>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleTrainBaseline}
                    className="rounded-lg border border-emerald-500/40 bg-emerald-950/45 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-900/50"
                  >
                    Train Demo Baseline ({embeddings.length})
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleDetectAnomalies}
                    className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    Score Stored Audio
                  </button>
                </div>

                {trainRes && trainRes.status === "insufficient_baseline" && (
                  <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-950/35 p-3 text-xs text-amber-200">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                    <div>
                      <p className="font-semibold">Insufficient Baseline ({trainRes.sample_count} / {trainRes.min_required_samples})</p>
                      <p className="mt-0.5">{trainRes.warnings[0]}</p>
                    </div>
                  </div>
                )}

                {detectRes && (
                  <div className="mt-3 space-y-2 text-xs">
                    {detectRes.status === "model_not_trained" ? (
                      <p className="text-amber-300">{detectRes.warnings[0]}</p>
                    ) : (
                      <>
                        <p className="text-[11px] text-amber-200/85">
                          {detectRes.interpretation_warning}
                        </p>
                        <div className="max-h-56 space-y-1.5 overflow-y-auto">
                          {detectRes.items.map((it) => (
                            <div
                              key={it.embedding_id}
                              className="flex items-center justify-between rounded-lg border border-[#24362e] bg-[#0e1713] px-3 py-2"
                            >
                              <span className="truncate">{it.source}</span>
                              <span className={it.is_anomaly ? "font-semibold text-amber-300" : "text-emerald-300"}>
                                {it.is_anomaly ? "Unusual" : "Inlier"} • {it.anomaly_score.toFixed(3)}
                              </span>
                            </div>
                          ))}
                        </div>
                      </>
                    )}
                  </div>
                )}
              </Card>
            )}

            <Card>
              <SectionHeader title="Cosine Similarity Explorer" subtitle="Query any stored recording against reference corpus" />
              <div className="mt-3 flex flex-wrap items-end gap-2">
                <label className="min-w-[180px] flex-1 text-xs">
                  <span className="text-slate-400">Query Recording Embedding</span>
                  <select
                    value={selectedEmbId}
                    onChange={(e) => setSelectedEmbId(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
                  >
                    {embeddings.map((e) => (
                      <option key={e.embedding_id} value={e.embedding_id}>
                        {e.source} ({e.sensor_zone || "no-zone"})
                      </option>
                    ))}
                  </select>
                </label>
                <button
                  type="button"
                  disabled={busy || !selectedEmbId}
                  onClick={runSimilarity}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  <Search className="h-3.5 w-3.5" /> Search Neighbors
                </button>
              </div>
              {simRes && (
                <div className="mt-3 space-y-2 text-xs">
                  {simRes.matches.length === 0 ? (
                    <p className="text-slate-400">{simRes.warnings[0] || "No reference matches found."}</p>
                  ) : (
                    simRes.matches.map((m) => (
                      <div
                        key={m.embedding_id}
                        className="flex items-center justify-between rounded-lg border border-[#24362e] bg-[#0e1713] px-3 py-2"
                      >
                        <div className="min-w-0">
                          <p className="truncate font-medium text-slate-100">{m.source}</p>
                          <p className="truncate text-[11px] text-slate-400">
                            {m.labels.slice(0, 4).join(", ") || "—"}
                          </p>
                        </div>
                        <span className="ml-2 font-mono text-emerald-300">
                          cos={m.similarity_score.toFixed(4)}
                        </span>
                      </div>
                    ))
                  )}
                </div>
              )}
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
