import React, { useCallback, useEffect, useState } from "react";
import { BellRing, Check, CheckCircle2, HelpCircle, Play, X } from "lucide-react";
import { appConfig } from "../config/appConfig";
import { apiClient } from "../services/apiClient";
import type { AlertRecord, PersistentObservation } from "../types/api";
import { useToast } from "../components/ToastProvider";
import {
  Card,
  EmptyState,
  ErrorBanner,
  IndeterminateProgress,
  SectionHeader,
  SeverityBadge,
  TaxonomicRankBadge,
  VerificationBadge,
} from "../components/ui";

export function AlertsPage() {
  const { pushToast } = useToast();
  const [alerts, setAlerts] = useState<AlertRecord[]>([]);
  const [statusFilter, setStatusFilter] = useState("open");
  const [unverifiedObs, setUnverifiedObs] = useState<PersistentObservation[]>([]);
  const [reviewerId, setReviewerId] = useState("local-biologist");
  const [reviewTarget, setReviewTarget] = useState<PersistentObservation | null>(null);
  const [correctedCommon, setCorrectedCommon] = useState("");
  const [correctedSpecies, setCorrectedSpecies] = useState("");
  const [correctedRank, setCorrectedRank] = useState("");
  const [reviewNotes, setReviewNotes] = useState("");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [alRes, obsRes] = await Promise.all([
        apiClient.listAlerts({ status: statusFilter || undefined, limit: 100 }),
        apiClient.listObservations({ limit: 50, sort_by: "created_at", sort_order: "desc" }),
      ]);
      setAlerts(alRes.items);
      setUnverifiedObs(obsRes.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load alerts & review queue.");
    } finally {
      setLoading(false);
    }
  }, [statusFilter]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleAlertStatus = async (
    alertId: string,
    newStatus: "acknowledged" | "resolved" | "dismissed"
  ) => {
    try {
      await apiClient.updateAlertStatus(alertId, {
        status: newStatus,
        updated_by: reviewerId.trim() || "local-reviewer",
      });
      pushToast({ type: "success", title: `Alert ${newStatus}` });
      loadAll();
    } catch (err) {
      pushToast({
        type: "error",
        title: "Update Failed",
        message: err instanceof Error ? err.message : "Failed to update alert.",
      });
    }
  };

  const handleEvaluateRules = async () => {
    try {
      const res = await apiClient.evaluateRules({ persist_alerts: true, limit: 200 });
      const created = Array.isArray(res.created_alerts) ? res.created_alerts.length : 0;
      pushToast({
        type: "info",
        title: "Rules Evaluated",
        message: `Generated ${created} new alert(s).`,
      });
      loadAll();
    } catch (err) {
      pushToast({
        type: "error",
        title: "Evaluation Failed",
        message: err instanceof Error ? err.message : "Rule evaluation failed.",
      });
    }
  };

  const handleVerifySubmit = async (status: "confirmed" | "rejected" | "uncertain") => {
    if (!reviewTarget) return;
    if (!reviewerId.trim()) {
      pushToast({ type: "warning", title: "Reviewer tag required" });
      return;
    }
    try {
      await apiClient.verifyObservation(reviewTarget.observation_id, {
        status,
        corrected_common_name: correctedCommon.trim() || undefined,
        corrected_species: correctedSpecies.trim() || undefined,
        corrected_taxon_rank: correctedRank.trim() || undefined,
        review_notes: reviewNotes.trim() || undefined,
        reviewer_id: reviewerId.trim(),
      });
      pushToast({
        type: "success",
        title: `Observation marked ${status}`,
        message: "Original raw model predictions remain preserved separately.",
      });
      setReviewTarget(null);
      setCorrectedCommon("");
      setCorrectedSpecies("");
      setCorrectedRank("");
      setReviewNotes("");
      loadAll();
    } catch (err) {
      pushToast({
        type: "error",
        title: "Verification Failed",
        message: err instanceof Error ? err.message : "Failed to verify observation.",
      });
    }
  };

  return (
    <div className="space-y-6">
      <Card>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-end gap-3">
            <label className="text-xs">
              <span className="text-slate-400">{appConfig.terms.reviewerLabel}</span>
              <input
                type="text"
                value={reviewerId}
                onChange={(e) => setReviewerId(e.target.value)}
                className="mt-1 block rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
              />
            </label>
            <label className="text-xs">
              <span className="text-slate-400">Alert Status Filter</span>
              <select
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                className="mt-1 block rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
              >
                <option value="">All Statuses</option>
                <option value="open">Open</option>
                <option value="acknowledged">Acknowledged</option>
                <option value="resolved">Resolved</option>
                <option value="dismissed">Dismissed</option>
              </select>
            </label>
          </div>

          <button
            type="button"
            onClick={handleEvaluateRules}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
          >
            <Play className="h-3.5 w-3.5" /> Re-Evaluate Decision Rules
          </button>
        </div>
        <p className="mt-2 text-[11px] text-amber-200/80">
          Note: Reviewer ID is a local audit label only; no external user authentication is enabled in offline mode.
        </p>
      </Card>

      {error && <ErrorBanner message={error} onRetry={loadAll} />}
      {loading && <IndeterminateProgress label="Loading local alert queue & review candidates..." />}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Alert Queue */}
        <Card>
          <SectionHeader title="Decision Rule Alerts" subtitle={`${alerts.length} alert(s) shown`} />
          {alerts.length === 0 ? (
            <div className="mt-4">
              <EmptyState
                icon={BellRing}
                title="No Alerts in This View"
                description="Triggered decision rules appear here cleanly with supporting observation IDs and review actions."
              />
            </div>
          ) : (
            <div className="mt-4 space-y-3">
              {alerts.map((a) => (
                <div
                  key={a.alert_id}
                  className="rounded-xl border border-[#24362e] bg-[#0e1713] p-4 space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-100">{a.title}</span>
                    <div className="flex items-center gap-1.5">
                      <SeverityBadge severity={a.severity} />
                      <span className="rounded bg-[#1a2b23] px-2 py-0.5 text-[10px] uppercase text-slate-300">
                        {a.status}
                      </span>
                    </div>
                  </div>
                  <p className="text-xs leading-relaxed text-slate-300">{a.explanation}</p>
                  <p className="text-[11px] text-emerald-300/90">
                    Recommended: {a.recommended_action}
                  </p>
                  <p className="text-[11px] text-slate-400">
                    Observations: {a.observation_ids.length} • {new Date(a.created_at).toLocaleString()}
                  </p>
                  {a.status !== "resolved" && a.status !== "dismissed" && (
                    <div className="flex flex-wrap gap-2 pt-1">
                      {a.status === "open" && (
                        <button
                          type="button"
                          onClick={() => handleAlertStatus(a.alert_id, "acknowledged")}
                          className="rounded border border-emerald-500/40 bg-emerald-950/40 px-2.5 py-1 text-[11px] text-emerald-200 hover:bg-emerald-900/50"
                        >
                          Acknowledge
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => handleAlertStatus(a.alert_id, "resolved")}
                        className="rounded border border-teal-500/40 bg-teal-950/40 px-2.5 py-1 text-[11px] text-teal-200 hover:bg-teal-900/50"
                      >
                        Resolve
                      </button>
                      <button
                        type="button"
                        onClick={() => handleAlertStatus(a.alert_id, "dismissed")}
                        className="rounded border border-slate-600/50 bg-slate-800/50 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-slate-700/60"
                      >
                        Dismiss
                      </button>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </Card>

        {/* Human-in-the-loop Verification */}
        <div className="space-y-4">
          {appConfig.features.enableHumanVerification && reviewTarget && (
            <Card className="border-emerald-500/45">
              <SectionHeader
                title={`Reviewing: ${reviewTarget.effective_species || reviewTarget.effective_label}`}
                subtitle={`Original model prediction (${reviewTarget.model_species || reviewTarget.model_common_name || reviewTarget.canonical_label}) stays untouched`}
              />
              <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2 text-xs">
                <input
                  type="text"
                  placeholder="Corrected common name (optional)"
                  value={correctedCommon}
                  onChange={(e) => setCorrectedCommon(e.target.value)}
                  className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
                />
                <input
                  type="text"
                  placeholder="Corrected scientific species (optional)"
                  value={correctedSpecies}
                  onChange={(e) => setCorrectedSpecies(e.target.value)}
                  className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
                />
                <select
                  value={correctedRank}
                  onChange={(e) => setCorrectedRank(e.target.value)}
                  className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
                >
                  <option value="">Keep original rank ({reviewTarget.model_taxon_rank || "none"})</option>
                  <option value="species">species</option>
                  <option value="genus">genus</option>
                  <option value="family">family</option>
                  <option value="unknown">unknown</option>
                </select>
                <input
                  type="text"
                  placeholder="Review notes..."
                  value={reviewNotes}
                  onChange={(e) => setReviewNotes(e.target.value)}
                  className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
                />
              </div>
              <div className="mt-4 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => handleVerifySubmit("confirmed")}
                  className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  <Check className="h-3.5 w-3.5" /> Confirm
                </button>
                <button
                  type="button"
                  onClick={() => handleVerifySubmit("uncertain")}
                  className="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-950/40 px-3 py-1.5 text-xs font-medium text-amber-200"
                >
                  <HelpCircle className="h-3.5 w-3.5" /> Mark Uncertain
                </button>
                <button
                  type="button"
                  onClick={() => handleVerifySubmit("rejected")}
                  className="inline-flex items-center gap-1 rounded-lg border border-red-500/40 bg-red-950/40 px-3 py-1.5 text-xs font-medium text-red-200"
                >
                  <X className="h-3.5 w-3.5" /> Reject
                </button>
                <button
                  type="button"
                  onClick={() => setReviewTarget(null)}
                  className="ml-auto text-xs text-slate-400 hover:text-white"
                >
                  Cancel
                </button>
              </div>
            </Card>
          )}

          <Card>
            <SectionHeader title="Observations Available for Expert Review" />
            {unverifiedObs.length === 0 ? (
              <p className="mt-3 text-xs text-slate-400">No observations stored yet.</p>
            ) : (
              <div className="mt-3 max-h-[520px] space-y-2 overflow-y-auto">
                {unverifiedObs.map((obs) => (
                  <div
                    key={obs.observation_id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#24362e] bg-[#0e1713] px-3 py-2.5 text-xs"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="truncate font-semibold text-slate-100">
                          {obs.effective_species || obs.effective_label}
                        </span>
                        <TaxonomicRankBadge rank={obs.effective_taxon_rank} />
                      </div>
                      <p className="text-[11px] text-slate-400">
                        {obs.sensor_zone || "no-zone"} • {Math.round(obs.max_confidence * 100)}% • {obs.model_name}
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <VerificationBadge status={obs.verification_status} />
                      {appConfig.features.enableHumanVerification && (
                        <button
                          type="button"
                          onClick={() => {
                            setReviewTarget(obs);
                            setCorrectedCommon(obs.corrected_common_name || "");
                            setCorrectedSpecies(obs.corrected_species || "");
                            setCorrectedRank("");
                            setReviewNotes("");
                          }}
                          className="inline-flex items-center gap-1 rounded border border-[#2b4238] bg-[#16251f] px-2.5 py-1 text-[11px] text-emerald-200 hover:border-emerald-500/40"
                        >
                          <CheckCircle2 className="h-3 w-3" /> Review
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
