import React, { useCallback, useEffect, useState } from "react";
import { RefreshCw, ShieldCheck } from "lucide-react";
import { appConfig } from "../config/appConfig";
import { apiClient } from "../services/apiClient";
import type {
  AcousticModelStatus,
  AnalyticsStatus,
  BirdNetModelStatus,
  DashboardSummaryResponse,
  DecisionRule,
  WildlifeModelStatus,
} from "../types/api";
import { useToast } from "../components/ToastProvider";
import {
  Card,
  ErrorBanner,
  IndeterminateProgress,
  ModelStatusPill,
  SectionHeader,
  SeverityBadge,
} from "../components/ui";

export function SettingsPage() {
  const { pushToast } = useToast();
  const [dashboard, setDashboard] = useState<DashboardSummaryResponse | null>(null);
  const [audioStatus, setAudioStatus] = useState<AcousticModelStatus | null>(null);
  const [birdnetStatus, setBirdnetStatus] = useState<BirdNetModelStatus | null>(null);
  const [wildlifeStatus, setWildlifeStatus] = useState<WildlifeModelStatus | null>(null);
  const [analyticsStatus, setAnalyticsStatus] = useState<AnalyticsStatus | null>(null);
  const [rules, setRules] = useState<DecisionRule[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [d, a, b, w, an, r] = await Promise.all([
        apiClient.fetchDashboardSummary(),
        apiClient.fetchAudioStatus(),
        apiClient.fetchBirdNetStatus(),
        apiClient.fetchWildlifeStatus(),
        apiClient.fetchAnalyticsStatus(),
        apiClient.listRules(),
      ]);
      setDashboard(d);
      setAudioStatus(a);
      setBirdnetStatus(b);
      setWildlifeStatus(w);
      setAnalyticsStatus(an);
      setRules(r);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load model/rule settings.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleToggleRule = async (rule: DecisionRule) => {
    try {
      const updated = await apiClient.patchRule(rule.rule_id, { enabled: !rule.enabled });
      setRules((prev) => prev.map((r) => (r.rule_id === rule.rule_id ? updated : r)));
      pushToast({
        type: "info",
        title: `${updated.name} ${updated.enabled ? "Enabled" : "Disabled"}`,
        message: "Updated configs/decision_rules.json cleanly.",
      });
    } catch (err) {
      pushToast({
        type: "error",
        title: "Rule Update Failed",
        message: err instanceof Error ? err.message : "Could not update rule.",
      });
    }
  };

  if (loading && !dashboard) {
    return <IndeterminateProgress label="Inspecting local models, runtimes, and rule configs..." />;
  }

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} onRetry={loadAll} />}

      {/* Real Model Availability & Runtimes */}
      <Card>
        <SectionHeader
          title="Offline AI Model Inventory & Runtimes"
          subtitle="All models load locally with network inference disabled"
          right={
            <button
              type="button"
              onClick={loadAll}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#24362e] bg-[#16241e] px-3 py-1.5 text-xs text-slate-200"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
          }
        />

        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3 text-xs">
          <div className="rounded-xl border border-[#24362e] bg-[#0e1713] p-3.5 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100">YOLO11n (Vision)</span>
              <ModelStatusPill name="COCO 80" available={Boolean(dashboard?.model_availability.yolo11n?.available)} />
            </div>
            <p className="text-slate-400">Runtime: Ultralytics + PyTorch (CPU)</p>
          </div>

          <div className="rounded-xl border border-[#24362e] bg-[#0e1713] p-3.5 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100">MegaDetector v5a + SpeciesNet</span>
              <ModelStatusPill name={wildlifeStatus?.model_version || "v4"} available={Boolean(wildlifeStatus?.model_available)} />
            </div>
            <p className="text-slate-400">Runtime: Isolated `.venv_speciesnet` worker • {wildlifeStatus?.detail}</p>
          </div>

          <div className="rounded-xl border border-[#24362e] bg-[#0e1713] p-3.5 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100">YAMNet (AudioSet 521)</span>
              <ModelStatusPill name={audioStatus?.runtime || "litert"} available={Boolean(audioStatus?.classifier_available)} />
            </div>
            <p className="text-slate-400">
              {audioStatus?.target_sample_rate_hz} Hz • 1024-D embeddings • {audioStatus?.detail}
            </p>
          </div>

          <div className="rounded-xl border border-[#24362e] bg-[#0e1713] p-3.5 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100">BirdNET {birdnetStatus?.model_version || "V2.4"}</span>
              <ModelStatusPill name={birdnetStatus?.runtime || "litert"} available={Boolean(birdnetStatus?.available)} />
            </div>
            <p className="text-slate-400">
              {birdnetStatus?.sample_rate_hz} Hz ({birdnetStatus?.window_sec}s) • Meta-model: {birdnetStatus?.meta_model_available ? "Yes" : "No"}
            </p>
            <p className="text-[11px] text-amber-300/90">Weights: {birdnetStatus?.weights_license}</p>
          </div>

          <div className="rounded-xl border border-[#24362e] bg-[#0e1713] p-3.5 space-y-1.5 md:col-span-2">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100">Phase 6A Statistical ML Baselines</span>
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
            </div>
            <p className="text-slate-400">
              scikit-learn {analyticsStatus?.libraries["scikit-learn"]} • Stored embeddings: {analyticsStatus?.stored_embeddings_count ?? 0} • Anomaly baselines:{" "}
              {analyticsStatus?.persisted_anomaly_baselines.join(", ") || "None trained yet"}
            </p>
          </div>
        </div>
      </Card>

      {/* Configurable Decision Rules */}
      {appConfig.features.enableRuleEditing && (
        <Card>
          <SectionHeader
            title="Declarative Decision Rule Profiles (`configs/decision_rules.json`)"
            subtitle="Enable or disable rules live without code edits; speculative high-risk rules default to disabled"
          />
          <div className="mt-4 space-y-2.5">
            {rules.map((rule) => (
              <div
                key={rule.rule_id}
                className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#24362e] bg-[#0e1713] p-3.5"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-semibold text-slate-100">{rule.name}</span>
                    <SeverityBadge severity={rule.severity} />
                    <span className="rounded bg-[#1a2b23] px-2 py-0.5 text-[10px] text-emerald-300">
                      {rule.profile.replace(/_/g, " ")}
                    </span>
                    <span className="text-[11px] text-slate-400">
                      Cooldown: {rule.cooldown_sec}s
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">{rule.description}</p>
                </div>

                <button
                  type="button"
                  onClick={() => handleToggleRule(rule)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors ${
                    rule.enabled
                      ? "border-emerald-500/40 bg-emerald-950/50 text-emerald-200 hover:bg-emerald-900/60"
                      : "border-slate-600/50 bg-slate-800/50 text-slate-300 hover:bg-slate-700/60"
                  }`}
                >
                  {rule.enabled ? "Enabled" : "Disabled"}
                </button>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
