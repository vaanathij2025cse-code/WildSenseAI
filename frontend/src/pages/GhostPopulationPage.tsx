import { ResearchPanel } from "../components/ResearchPanel";
import type { GhostCase } from "../types/api";
import React, { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, CheckCircle2, Download, ShieldCheck, XCircle } from "lucide-react";
import { API_BASE_URL, apiClient } from "../services/apiClient";
import { GhostSpotlight } from "../components/FieldOverview";
import type {
  GhostBaselineResponse,
  GhostDataQualityResponse,
  GhostEvaluationResponse,
  GhostLocalLossRecord,
  GhostModelComparisonResponse,
  GhostOverviewResponse,
  GhostPredictionRecord,
  GhostSamplingBiasResponse,
  GhostSpeciesRecord,
  GhostStatusResponse,
  GhostUncertaintyRecord,
  GhostVerificationPlanResponse,
} from "../types/api";
import { Card, EmptyState, ErrorBanner, MetricCard, SectionHeader } from "../components/ui";

type TabKey =
  | "overview"
  | "occupancy"
  | "loss"
  | "bias"
  | "uncertainty"
  | "verification"
  | "evaluation";

const TABS: Array<{ key: TabKey; label: string }> = [
  { key: "overview", label: "Overview" },
  { key: "occupancy", label: "Occupancy Intelligence" },
  { key: "loss", label: "Species Loss" },
  { key: "bias", label: "Sampling Bias" },
  { key: "uncertainty", label: "Uncertainty" },
  { key: "verification", label: "Field Verification" },
  { key: "evaluation", label: "Model Evaluation" },
];

const fmtPct = (v?: number | null) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const fmtNum = (v?: number | null, d = 3) => (v == null ? "—" : v.toFixed(d));

function heatColor(prob: number): string {
  const p = Math.max(0, Math.min(1, prob));
  if (p >= 0.75) return "bg-emerald-500/75 text-slate-950";
  if (p >= 0.5) return "bg-emerald-500/40 text-emerald-100";
  if (p >= 0.25) return "bg-amber-500/30 text-amber-100";
  return "bg-slate-800/80 text-slate-400";
}

function SurveyReview({ records, focus }: { records: GhostCase[]; focus: GhostCase["focus"] }) {
  const [selected, setSelected] = useState("");
  const id = (r: GhostCase) => [r.site_id, r.species_id, r.wave ?? "W3"].join(" · ");
  const row = records.find(r => id(r) === selected) ?? records[0];
  if (!row) return null;
  return (
    <Card>
      <label className="flex flex-wrap items-center gap-3 text-xs font-medium text-slate-300">
        Review site and species
        <select value={id(row)} onChange={e => setSelected(e.target.value)}
          className="max-w-full rounded-lg border border-[#365446] bg-[#0b1310] px-3 py-2 text-sm">
          {records.map(r => <option key={id(r)}>{id(r)}</option>)}
        </select>
      </label>
      <ResearchPanel payload={{ ghost: { site_id: row.site_id, species_id: row.species_id, wave: row.wave, focus } }} />
    </Card>
  );
}

export function GhostPopulationPage() {
  const [tab, setTab] = useState<TabKey>(new URLSearchParams(location.search).get("tab")==="verification"?"verification":"overview");
  const [status, setStatus] = useState<GhostStatusResponse | null>(null);
  const [overview, setOverview] = useState<GhostOverviewResponse | null>(null);
  const [quality, setQuality] = useState<GhostDataQualityResponse | null>(null);
  const [baseline, setBaseline] = useState<GhostBaselineResponse | null>(null);
  const [speciesList, setSpeciesList] = useState<GhostSpeciesRecord[]>([]);
  const [modelComp, setModelComp] = useState<GhostModelComparisonResponse | null>(null);
  const [evaluation, setEvaluation] = useState<GhostEvaluationResponse | null>(null);
  const [trends, setTrends] = useState<GhostSamplingBiasResponse | null>(null);
  const [officialPlan, setOfficialPlan] = useState<GhostVerificationPlanResponse | null>(null);
  const [verPlan, setVerPlan] = useState<GhostVerificationPlanResponse | null>(null);
  const [localLoss, setLocalLoss] = useState<{
    total: number;
    category_counts: Record<string, number>;
    items: GhostLocalLossRecord[];
  } | null>(null);
  const [uncertainty, setUncertainty] = useState<GhostUncertaintyRecord[]>([]);
  const [heatmapPreds, setHeatmapPreds] = useState<GhostPredictionRecord[]>([]);
  const [trajPreds, setTrajPreds] = useState<GhostPredictionRecord[]>([]);

  // Interactive filters
  const [selSite, setSelSite] = useState("SITE-002");
  const [selSpecies, setSelSpecies] = useState("SP02");
  const [heatWave, setHeatWave] = useState("W3");
  const [heatRegion, setHeatRegion] = useState("NORTH");
  const [lossCategory, setLossCategory] = useState("");
  const [lossRegion, setLossRegion] = useState("");
  const [budgetInput, setBudgetInput] = useState(30);
  const [scopeInput, setScopeInput] = useState<"BLIND" | "ALL">("BLIND");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [modelsMissing, setModelsMissing] = useState(false);

  useEffect(() => {
    const ac = new AbortController();
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const st = await apiClient.fetchGhostStatus(ac.signal);
        setStatus(st);
        if (st.status === "ready") {
          const [ov, dq, bl, sp] = await Promise.all([
            apiClient.fetchGhostOverview(ac.signal),
            apiClient.fetchGhostDataQuality(ac.signal),
            apiClient.fetchGhostBaseline(ac.signal),
            apiClient.fetchGhostSpecies(ac.signal),
          ]);
          setOverview(ov);
          setQuality(dq);
          setBaseline(bl);
          setSpeciesList(sp.items);

          try {
            const [mc, ev, tr, vp, unc] = await Promise.all([
              apiClient.fetchGhostModelComparison(ac.signal),
              apiClient.fetchGhostEvaluation(ac.signal),
              apiClient.fetchGhostTrends(ac.signal),
              apiClient.fetchGhostVerificationPlan(30, "BLIND", ac.signal),
              apiClient.fetchGhostUncertainty({ limit: 5000 }, ac.signal),
            ]);
            setModelComp(mc);
            setEvaluation(ev);
            setTrends(tr);
            setOfficialPlan(vp);
            setVerPlan(vp);
            setUncertainty(unc.items);
            setModelsMissing(false);
          } catch {
            setModelsMissing(true);
          }
        }
      } catch (err) {
        if (!ac.signal.aborted) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (!ac.signal.aborted) setLoading(false);
      }
    };
    load();
    return () => ac.abort();
  }, []);

  useEffect(() => {
    if (modelsMissing || status?.status !== "ready") return;
    const ac = new AbortController();
    apiClient
      .fetchGhostPredictions({ site_id: selSite, species_id: selSpecies, limit: 20 }, ac.signal)
      .then((res) => setTrajPreds(res.items.sort((a, b) => a.wave.localeCompare(b.wave))))
      .catch(() => {});
    return () => ac.abort();
  }, [selSite, selSpecies, modelsMissing, status?.status]);

  useEffect(() => {
    if (modelsMissing || status?.status !== "ready") return;
    const ac = new AbortController();
    apiClient
      .fetchGhostPredictions({ wave: heatWave, region: heatRegion, limit: 500 }, ac.signal)
      .then((res) => setHeatmapPreds(res.items))
      .catch(() => {});
    return () => ac.abort();
  }, [heatWave, heatRegion, modelsMissing, status?.status]);

  useEffect(() => {
    if (modelsMissing || status?.status !== "ready") return;
    const ac = new AbortController();
    apiClient
      .fetchGhostLocalLoss(
        {
          region: lossRegion || undefined,
          change_category: lossCategory || undefined,
          limit: 60,
        },
        ac.signal
      )
      .then((res) => setLocalLoss(res))
      .catch(() => {});
    return () => ac.abort();
  }, [lossRegion, lossCategory, modelsMissing, status?.status]);

  const handleReoptimize = async (budget: number, scope: "BLIND" | "ALL") => {
    setBudgetInput(budget);
    setScopeInput(scope);
    try {
      const vp = await apiClient.fetchGhostVerificationPlan(budget, scope);
      setVerPlan(vp);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const waveEffortData = useMemo(() => {
    if (!baseline) return [];
    return Object.entries(baseline.by_wave).map(([wave, m]) => ({
      wave,
      detected: m.detected_pairs,
      occupied: m.occupied_pairs,
      effortPct:
        baseline.monitoring_effort_by_wave[wave]?.effort_ratio != null
          ? +(baseline.monitoring_effort_by_wave[wave].effort_ratio! * 100).toFixed(1)
          : 0,
    }));
  }, [baseline]);

  const regionChartData = useMemo(
    () =>
      (overview?.regions ?? []).map((r) => ({
        region: r.region,
        CAL: r.cal_sites,
        BLIND: r.blind_sites,
      })),
    [overview]
  );

  const heatmapSites = useMemo(
    () => Array.from(new Set(heatmapPreds.map((p) => p.site_id))).sort().slice(0, 15),
    [heatmapPreds]
  );
  const heatmapLookup = useMemo(() => {
    const m = new Map<string, GhostPredictionRecord>();
    heatmapPreds.forEach((p) => m.set(`${p.site_id}|${p.species_id}`, p));
    return m;
  }, [heatmapPreds]);

  const uncertaintyHistogram = useMemo(() => {
    const bins = Array.from({ length: 10 }, (_, i) => ({
      range: `${(i * 0.1).toFixed(1)}-${((i + 1) * 0.1).toFixed(1)}`,
      count: 0,
    }));
    uncertainty.forEach((u) => {
      const idx = Math.min(9, Math.max(0, Math.floor(u.predictive_entropy * 10)));
      bins[idx].count += 1;
    });
    return bins;
  }, [uncertainty]);

  if (loading) {
    return <p className="text-sm text-slate-400">Loading Ghost Population Ecological Intelligence…</p>;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-50">
            The Ghost Population — Ecological Intelligence Engine
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Offline namespace <code className="text-emerald-300">ghost_population</code> ·
            Detection-aware occupancy modeling, local loss detection, sampling-bias correction &amp;
            exact MILP field verification.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {evaluation && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-950/40 px-3 py-1 text-xs font-medium text-emerald-200">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Selected: {evaluation.selected_model}
            </span>
          )}
          {modelsMissing && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-950/40 px-3 py-1 text-xs font-medium text-amber-200">
              <AlertTriangle className="h-3.5 w-3.5" />
              Run scripts/train_ghost_models.py to generate Phase 4B–4D outputs
            </span>
          )}
        </div>
      </div>

      {error && <ErrorBanner message={error} />}

      {!status || status.status !== "ready" ? (
        <EmptyState
          icon={AlertTriangle}
          title="Ghost Population dataset not ready"
          description={status?.message || "Run scripts/prepare_ghost_dataset.py first."}
        />
      ) : (
        <>
          {/* Tab bar */}
          <div className="flex flex-wrap gap-1.5 border-b border-[#203029] pb-2">
            {TABS.map((t) => (
              <button
                key={t.key}
                type="button"
                onClick={() => setTab(t.key)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                  tab === t.key
                    ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/40"
                    : "text-slate-300 hover:bg-[#16241e] hover:text-white"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {/* 1. OVERVIEW */}
          {tab === "overview" && overview && (
            <div className="space-y-6">
              <GhostSpotlight trends={trends} plan={officialPlan}/>
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <MetricCard
                  label="Sites (CAL / BLIND)"
                  value={overview.total_sites}
                  subtext={`${overview.cal_sites} CAL · ${overview.blind_sites} BLIND (isolated)`}
                />
                <MetricCard
                  label="Occupancy Predictions"
                  value={evaluation ? evaluation.prediction_counts.total_predictions.toLocaleString() : "—"}
                  subtext={
                    evaluation
                      ? `${evaluation.prediction_counts.cal_oof_predictions.toLocaleString()} CAL OOF · ${evaluation.prediction_counts.blind_predictions.toLocaleString()} BLIND`
                      : "Pending training"
                  }
                />
                <MetricCard
                  label="Brier Improvement"
                  value={
                    evaluation?.brier_improvement_vs_naive != null
                      ? `+${evaluation.brier_improvement_vs_naive.toFixed(4)}`
                      : "—"
                  }
                  subtext="Reduction vs. Phase 4A naive baseline (lower Brier is better)"
                />
                <MetricCard
                  label="Field Audit Budget"
                  value={officialPlan ? `${officialPlan.total_cost ?? 0} / ${officialPlan.budget}` : "Unavailable"}
                  subtext={
                    officialPlan?.validation.feasible
                      ? `${officialPlan.selected_sites.length} sites · all region constraints met`
                      : "Constraints pending"
                  }
                />
              </div>

              {modelComp && evaluation && (
                <Card>
                  <SectionHeader title="Occupancy model comparison"
                    subtitle="Development scores on CAL sites grouped by site. Lowest Brier score wins." />
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-sm text-slate-200">
                      <thead><tr>{["Model", "Accuracy", "ROC-AUC", "Brier"].map(h =>
                        <th key={h} className="py-2 pr-4 text-slate-400">{h}</th>)}</tr></thead>
                      <tbody>{Object.values(modelComp.models).map(m => {
                        const selected = m.model_name === modelComp.selected_model;
                        const score = m.cal_oof_metrics;
                        return <tr key={m.model_name} className={selected ? "text-emerald-300" : ""}>
                          <td className="py-2 pr-4 capitalize">{m.model_name.replace(/_/g, " ")}{selected && " (selected)"}</td>
                          <td>{fmtPct(score.accuracy)}</td><td>{fmtNum(score.roc_auc, 4)}</td>
                          <td>{fmtNum(score.brier_score, 6)}</td>
                        </tr>;
                      })}</tbody>
                    </table>
                  </div>
                  {evaluation.accuracy_improvement_vs_naive != null &&
                    <p className="mt-3 text-sm text-emerald-300">Accuracy change vs. naive detection: {(100 * evaluation.accuracy_improvement_vs_naive).toFixed(2)} percentage points</p>}
                  {evaluation.nested_validation && (
                    <p className="mt-3 text-sm text-slate-300">
                      Nested CAL audit for fixed logistic regression. Raw Brier {fmtNum(evaluation.nested_validation.raw_brier, 6)},
                      sigmoid Brier {fmtNum(evaluation.nested_validation.sigmoid_brier, 6)}.
                      Local loss F1 {fmtNum(evaluation.nested_validation.loss_f1, 4)} over {evaluation.nested_validation.loss_pairs} pairs
                      with thresholds tuned inside each training fold.
                    </p>
                  )}
                </Card>
              )}
              {trends && (
                <Card>
                  <SectionHeader title="Regional changes and field verification"
                    subtitle="W3 minus W0. Richness is measured in species per site. Associations alone cannot establish causes." />
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-sm text-slate-200">
                      <thead><tr>{["Region", "Observed", "Estimated", "Effort ratio change", "Sites planned"].map(h =>
                        <th key={h} className="py-2 pr-3 text-slate-400">{h}</th>)}</tr></thead>
                      <tbody>{trends.regional_trend_classifications.map(r => (
                        <tr key={r.region}>
                          <td className="py-2 pr-3">{r.region}</td>
                          <td>{fmtNum(r.observed_richness_delta, 3)}</td>
                          <td>{fmtNum(r.corrected_richness_delta, 3)}</td>
                          <td>{fmtNum(r.effort_ratio_delta, 3)}</td>
                          <td>{officialPlan?.validation.region_counts?.[r.region] ?? "-"}</td>
                        </tr>
                      ))}</tbody>
                    </table>
                  </div>
                  {officialPlan && <p className="mt-3 text-sm text-slate-300">
                    Official MILP plan ({officialPlan.status}) covers {officialPlan.selected_sites.length} sites
                    for {officialPlan.total_cost}/{officialPlan.budget} units. Field observations are pending.
                  </p>}
                </Card>
              )}

              <div className="grid gap-6 lg:grid-cols-2">
                <Card>
                  <SectionHeader
                    title="CAL Detection vs. Actual Occupancy &amp; Effort"
                    subtitle="Compare recorded detections with CAL reference occupancy as survey effort changes."
                  />
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={waveEffortData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                        <XAxis dataKey="wave" stroke="#94a3b8" fontSize={12} />
                        <YAxis stroke="#94a3b8" fontSize={12} />
                        <Tooltip contentStyle={{ backgroundColor: "#111c17", border: "1px solid #284034" }} />
                        <Legend />
                        <Bar dataKey="detected" name="Raw Detected Pairs" fill="#f59e0b" />
                        <Bar dataKey="occupied" name="Actual Occupied (CAL)" fill="#10b981" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </Card>

                <Card>
                  <SectionHeader
                    title="Regional CAL / BLIND Site Distribution"
                    subtitle="No geographic coordinates invented; visualizations grouped by official monitoring region."
                  />
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={regionChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                        <XAxis dataKey="region" stroke="#94a3b8" fontSize={12} />
                        <YAxis stroke="#94a3b8" fontSize={12} />
                        <Tooltip contentStyle={{ backgroundColor: "#111c17", border: "1px solid #284034" }} />
                        <Legend />
                        <Bar dataKey="CAL" fill="#10b981" stackId="a" />
                        <Bar dataKey="BLIND" fill="#64748b" stackId="a" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </Card>
              </div>

              {quality && (
                <Card>
                  <SectionHeader title="Data Quality &amp; Cleaning Verification" />
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-[#203029] text-slate-400">
                        <tr>
                          <th className="py-2 pr-4">Table</th>
                          <th className="py-2 pr-4">Raw</th>
                          <th className="py-2 pr-4">Unique</th>
                          <th className="py-2 pr-4">Collapsed Dups</th>
                          <th className="py-2 pr-4">Quarantined</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a2822] text-slate-200">
                        {quality.tables.map((t) => (
                          <tr key={t.table}>
                            <td className="py-1.5 pr-4 font-mono text-emerald-300">{t.table}</td>
                            <td className="py-1.5 pr-4">{t.raw_rows.toLocaleString()}</td>
                            <td className="py-1.5 pr-4">{t.unique_rows.toLocaleString()}</td>
                            <td className="py-1.5 pr-4">{t.duplicate_rows_collapsed.toLocaleString()}</td>
                            <td className="py-1.5 pr-4">{t.quarantined_rows}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
              )}
            </div>
          )}

          {/* 2. OCCUPANCY INTELLIGENCE */}
          {tab === "occupancy" && (
            <div className="space-y-6">
              <Card>
                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <span className="font-medium text-slate-300">Inspect trajectory:</span>
                  <input
                    value={selSite}
                    onChange={(e) => setSelSite(e.target.value.toUpperCase())}
                    className="w-28 rounded-lg border border-[#284034] bg-[#0e1713] px-2.5 py-1.5 font-mono text-slate-200"
                    placeholder="SITE-002"
                  />
                  <select
                    value={selSpecies}
                    onChange={(e) => setSelSpecies(e.target.value)}
                    className="rounded-lg border border-[#284034] bg-[#0e1713] px-2.5 py-1.5 text-slate-200"
                  >
                    {speciesList.map((sp) => (
                      <option key={sp.species_id} value={sp.species_id}>
                        {sp.species_id} ({sp.guild})
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={() => {
                      setSelSite("SITE-002");
                      setSelSpecies("SP02");
                    }}
                    className="rounded-lg border border-emerald-500/40 bg-emerald-950/30 px-2.5 py-1.5 text-emerald-200 hover:bg-emerald-900/40"
                  >
                    Demo: SITE-002 / SP02
                  </button>
                </div>
                {trajPreds.length > 0 && trajPreds[0].site_id === selSite && trajPreds[0].species_id === selSpecies && (
                  <SurveyReview records={trajPreds} focus="occupancy" />
                )}
                {trajPreds.length > 0 ? (
                  <div className="mt-4 grid gap-6 lg:grid-cols-2">
                    <div className="h-60 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={trajPreds}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                          <XAxis dataKey="wave" stroke="#94a3b8" fontSize={12} />
                          <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 1]} />
                          <Tooltip contentStyle={{ backgroundColor: "#111c17", border: "1px solid #284034" }} />
                          <Legend />
                          <Line
                            type="monotone"
                            dataKey="occupancy_probability"
                            name="Occupancy Prob."
                            stroke="#10b981"
                            strokeWidth={2}
                          />
                          <Line
                            type="monotone"
                            dataKey="raw_detected_flag"
                            name="Raw Detection"
                            stroke="#f59e0b"
                            strokeDasharray="4 4"
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                    <div className="space-y-2 text-xs">
                      {trajPreds.map((p) => (
                        <div key={p.wave} className="rounded-lg border border-[#203029] bg-[#0e1713] p-2.5">
                          <div className="flex justify-between font-medium text-slate-200">
                            <span>
                              {p.wave} ({p.partition} · {p.prediction_source})
                            </span>
                            <span className="text-emerald-300">
                              P = {p.occupancy_probability.toFixed(3)} [{p.ci_lower_90.toFixed(2)},{" "}
                              {p.ci_upper_90.toFixed(2)}]
                            </span>
                          </div>
                          <p className="mt-1 text-slate-400">{p.evidence_summary}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : (
                  <p className="mt-3 text-xs text-slate-400">No prediction rows found for this selection.</p>
                )}
              </Card>

              <Card>
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <SectionHeader
                    title="Site × Species Occupancy Heatmap"
                    subtitle="Color encodes estimated occupancy probability (first 15 sites in selected region)."
                  />
                  <div className="flex gap-2 text-xs">
                    <select
                      value={heatRegion}
                      onChange={(e) => setHeatRegion(e.target.value)}
                      className="rounded-lg border border-[#284034] bg-[#0e1713] px-2 py-1 text-slate-200"
                    >
                      <option value="CENTRAL">CENTRAL</option>
                      <option value="NORTH">NORTH</option>
                      <option value="SOUTH">SOUTH</option>
                    </select>
                    <select
                      value={heatWave}
                      onChange={(e) => setHeatWave(e.target.value)}
                      className="rounded-lg border border-[#284034] bg-[#0e1713] px-2 py-1 text-slate-200"
                    >
                      {["W0", "W1", "W2", "W3"].map((w) => (
                        <option key={w} value={w}>
                          {w}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-[11px]">
                    <thead>
                      <tr className="text-slate-400">
                        <th className="py-1 pr-2 text-left">Site</th>
                        {speciesList.map((sp) => (
                          <th key={sp.species_id} className="px-1 py-1 text-center font-mono">
                            {sp.species_id}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {heatmapSites.map((sid) => (
                        <tr key={sid}>
                          <td className="py-0.5 pr-2 font-mono text-slate-300">{sid}</td>
                          {speciesList.map((sp) => {
                            const rec = heatmapLookup.get(`${sid}|${sp.species_id}`);
                            return (
                              <td key={sp.species_id} className="p-0.5 text-center">
                                <button
                                  type="button"
                                  onClick={() => {
                                    setSelSite(sid);
                                    setSelSpecies(sp.species_id);
                                  }}
                                  className={`w-full rounded px-1 py-1 font-mono ${
                                    rec ? heatColor(rec.occupancy_probability) : "bg-slate-900 text-slate-600"
                                  }`}
                                >
                                  {rec ? rec.occupancy_probability.toFixed(2) : "—"}
                                </button>
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </div>
          )}

          {/* 3. SPECIES LOSS */}
          {tab === "loss" && (
            <div className="space-y-6">
              <SurveyReview focus="loss" records={localLoss?.items ?? []} />
              {evaluation && (
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  <MetricCard
                    label="Loss Precision (CAL OOF)"
                    value={fmtPct(evaluation.local_loss_evaluation.supervised_loss_cal_oof.precision)}
                    subtext={`vs. naive ${fmtPct(evaluation.local_loss_evaluation.phase_4a_naive_baseline_reference.precision)}`}
                  />
                  <MetricCard
                    label="Loss Recall (CAL OOF)"
                    value={fmtPct(evaluation.local_loss_evaluation.supervised_loss_cal_oof.recall)}
                    subtext={`vs. naive ${fmtPct(evaluation.local_loss_evaluation.phase_4a_naive_baseline_reference.recall)}`}
                  />
                  <MetricCard
                    label="Loss F1 (CAL OOF)"
                    value={fmtPct(evaluation.local_loss_evaluation.supervised_loss_cal_oof.f1_score)}
                    subtext={`Development threshold ${evaluation.local_loss_evaluation.selected_threshold}`}
                  />
                  <MetricCard
                    label="Loss PR-AUC (CAL OOF)"
                    value={fmtNum(evaluation.local_loss_evaluation.supervised_loss_cal_oof.pr_auc)}
                    subtext="Site-grouped transition classifier"
                  />
                </div>
              )}
              <Card>
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <SectionHeader
                    title="W0 → W3 Potential Local Loss Ranking"
                    subtitle="Species are never classified as extinct; decline_score is distinct from supervised loss probability."
                  />
                  <div className="flex gap-2 text-xs">
                    <select
                      value={lossRegion}
                      onChange={(e) => setLossRegion(e.target.value)}
                      className="rounded-lg border border-[#284034] bg-[#0e1713] px-2 py-1 text-slate-200"
                    >
                      <option value="">All Regions</option>
                      <option value="CENTRAL">CENTRAL</option>
                      <option value="NORTH">NORTH</option>
                      <option value="SOUTH">SOUTH</option>
                    </select>
                    <select
                      value={lossCategory}
                      onChange={(e) => setLossCategory(e.target.value)}
                      className="rounded-lg border border-[#284034] bg-[#0e1713] px-2 py-1 text-slate-200"
                    >
                      <option value="">All Categories</option>
                      {Object.keys(localLoss?.category_counts ?? {}).map((c) => (
                        <option key={c} value={c}>
                          {c} ({localLoss?.category_counts[c]})
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[#203029] text-slate-400">
                      <tr>
                        <th className="py-2 pr-3">Site / Species</th>
                        <th className="py-2 pr-3">Region</th>
                        <th className="py-2 pr-3">Split</th>
                        <th className="py-2 pr-3">W0 → W3 Prob</th>
                        <th className="py-2 pr-3">Loss Prob</th>
                        <th className="py-2 pr-3">Decline Score</th>
                        <th className="py-2 pr-3">Category</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1a2822] text-slate-200">
                      {(localLoss?.items ?? []).slice(0, 30).map((r) => (
                        <tr key={`${r.site_id}-${r.species_id}`}>
                          <td className="py-1.5 pr-3 font-mono">
                            {r.site_id} / {r.species_id}
                          </td>
                          <td className="py-1.5 pr-3">{r.region}</td>
                          <td className="py-1.5 pr-3">{r.partition}</td>
                          <td className="py-1.5 pr-3">
                            {r.occ_prob_start.toFixed(2)} → {r.occ_prob_end.toFixed(2)}
                          </td>
                          <td className="py-1.5 pr-3 font-semibold text-amber-300">
                            {r.loss_probability.toFixed(3)}
                          </td>
                          <td className="py-1.5 pr-3">{r.decline_score.toFixed(3)}</td>
                          <td className="py-1.5 pr-3 text-slate-300">{r.change_category}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </div>
          )}

          {/* 4. SAMPLING BIAS */}
          {tab === "bias" && trends && (
            <div className="space-y-6">
              <SurveyReview focus="bias" records={uncertainty.filter(r => r.wave === "W3").slice(0, 150)} />
              <div className="grid gap-6 lg:grid-cols-3">
                {trends.regional_trend_classifications.map((tc) => (
                  <Card key={tc.region}>
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-semibold text-slate-100">{tc.region}</span>
                      <span className="rounded bg-emerald-950/60 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                        {tc.trend_classification}
                      </span>
                    </div>
                    <p className="mt-2 text-xs text-slate-300">{tc.supporting_evidence}</p>
                    <div className="mt-3 grid grid-cols-2 gap-2 text-[11px] text-slate-400">
                      <div>Raw Δ: {tc.observed_richness_delta.toFixed(2)}</div>
                      <div>Corrected Δ: {tc.corrected_richness_delta.toFixed(2)}</div>
                      <div>Effort Δ: {tc.effort_ratio_delta.toFixed(2)}</div>
                      <div>FW F2 Δ: {tc.firmware_f2_delta.toFixed(2)}</div>
                    </div>
                  </Card>
                ))}
              </div>
              <Card>
                <SectionHeader
                  title="Observed vs. Corrected Expected Species Richness (Region × Wave)"
                  subtitle="Statistical associations do not claim proven causation."
                />
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={trends.region_wave_summary.map((r) => ({
                        label: `${r.region} ${r.wave}`,
                        observed: r.observed_richness_mean,
                        corrected: r.corrected_richness_mean,
                        calActual: r.cal_actual_richness_mean,
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                      <XAxis dataKey="label" stroke="#94a3b8" fontSize={10} />
                      <YAxis stroke="#94a3b8" fontSize={12} />
                      <Tooltip contentStyle={{ backgroundColor: "#111c17", border: "1px solid #284034" }} />
                      <Legend />
                      <Line dataKey="observed" name="Observed Richness" stroke="#f59e0b" strokeWidth={2} />
                      <Line dataKey="corrected" name="Corrected Expected" stroke="#10b981" strokeWidth={2} />
                      <Line
                        dataKey="calActual"
                        name="Actual Richness (CAL)"
                        stroke="#38bdf8"
                        strokeDasharray="4 4"
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            </div>
          )}

          {/* 5. UNCERTAINTY */}
          {tab === "uncertainty" && evaluation && (
            <div className="space-y-6">
              <SurveyReview focus="uncertainty" records={uncertainty.slice(0, 150)} />
              <div className="grid gap-4 sm:grid-cols-3">
                <MetricCard
                  label="Mean Predictive Entropy"
                  value={fmtNum(evaluation.uncertainty_summary.mean_predictive_entropy)}
                  subtext={`P90: ${fmtNum(evaluation.uncertainty_summary.p90_predictive_entropy)}`}
                />
                <MetricCard
                  label="Mean 90% Bootstrap CI Width"
                  value={fmtNum(evaluation.uncertainty_summary.mean_bootstrap_ci_width_90)}
                  subtext={`${evaluation.uncertainty_summary.n_bootstrap} site-level bootstrap repetitions`}
                />
                <MetricCard
                  label="Top Uncertainty Driver"
                  value={Object.entries(evaluation.uncertainty_summary.driver_counts).sort((a,b) => b[1] - a[1])[0]?.[0] ?? "none"}
                  subtext="Based on missingness, effort, conflict & model disagreement"
                />
              </div>
              <Card>
                <SectionHeader
                  title="Predictive Entropy Distribution"
                  subtitle={evaluation.uncertainty_summary.note}
                />
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={uncertaintyHistogram}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                      <XAxis dataKey="range" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={12} />
                      <Tooltip contentStyle={{ backgroundColor: "#111c17", border: "1px solid #284034" }} />
                      <Bar dataKey="count" name="Predictions" fill="#38bdf8" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            </div>
          )}

          {/* 6. FIELD VERIFICATION */}
          {tab === "verification" && verPlan && (
            <div className="space-y-6">
              {verPlan.budget === 30 && verPlan.candidate_scope === "BLIND" && verPlan.status === "optimal" ? (
                <SurveyReview focus="verification" records={verPlan.selected_sites.flatMap(s =>
                  s.main_species_of_concern.map(species_id => ({ site_id: s.site_id, species_id })))} />
              ) : <p className="text-xs text-amber-200">Exploratory plan. Restore the official budget and BLIND scope for recommendations.</p>}
              <Card>
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <SectionHeader
                      title="Exact MILP Field-Verification Optimizer"
                      subtitle="Official constraints: budget = 30 resource units, ≥ 2 distinct sites per region (NORTH, CENTRAL, SOUTH)."
                    />
                  </div>
                  <div className="flex flex-wrap items-center gap-3 text-xs">
                    <label className="flex items-center gap-2 text-slate-300">
                      Budget:
                      <input
                        type="number"
                        min={0}
                        max={200}
                        value={budgetInput}
                        onChange={(e) => setBudgetInput(Number(e.target.value))}
                        className="w-20 rounded border border-[#284034] bg-[#0e1713] px-2 py-1 text-slate-100"
                      />
                    </label>
                    <select
                      value={scopeInput}
                      onChange={(e) => setScopeInput(e.target.value as "BLIND" | "ALL")}
                      className="rounded border border-[#284034] bg-[#0e1713] px-2 py-1 text-slate-100"
                    >
                      <option value="BLIND">BLIND (official default)</option>
                      <option value="ALL">ALL sites</option>
                    </select>
                    <button
                      type="button"
                      onClick={() => handleReoptimize(budgetInput, scopeInput)}
                      className="rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
                    >
                      Optimize
                    </button>
                  </div>
                </div>

                {/* Budget utilization bar + constraint badges */}
                <div className="mt-4">
                  <div className="mb-1 flex justify-between text-xs text-slate-300">
                    <span>
                      Budget used: {verPlan.validation.total_cost} / {verPlan.budget} (remaining{" "}
                      {verPlan.validation.remaining_budget})
                    </span>
                    <span>Total utility: {verPlan.validation.total_utility.toFixed(4)}</span>
                  </div>
                  <div className="h-3 w-full overflow-hidden rounded-full bg-[#0e1713] ring-1 ring-[#203029]">
                    <div
                      className="h-full bg-emerald-500 transition-all"
                      style={{
                        width: `${Math.min(100, verPlan.budget > 0 ? (verPlan.validation.total_cost / verPlan.budget) * 100 : 0)}%`,
                      }}
                    />
                  </div>
                  <div className="mt-3 flex flex-wrap gap-2 text-xs">
                    {Object.entries(verPlan.validation.region_counts).map(([reg, cnt]) => {
                      const ok = cnt >= verPlan.min_sites_per_region;
                      return (
                        <span
                          key={reg}
                          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 ${
                            ok
                              ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-200"
                              : "border-red-500/40 bg-red-950/40 text-red-200"
                          }`}
                        >
                          {ok ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}
                          {reg}: {cnt} (min {verPlan.min_sites_per_region})
                        </span>
                      );
                    })}
                    {verPlan.greedy_comparison && (
                      <span className="inline-flex items-center gap-1 rounded-full border border-sky-500/40 bg-sky-950/40 px-2.5 py-0.5 text-sky-200">
                        <ShieldCheck className="h-3 w-3" />
                        Exact vs. Greedy gain: +{verPlan.greedy_comparison.exact_utility_gain_over_greedy.toFixed(4)}
                      </span>
                    )}
                  </div>
                </div>

                {verPlan.status === "infeasible" ? (
                  <p className="mt-4 text-xs text-red-300">{verPlan.message}</p>
                ) : (
                  <div className="mt-4 overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-[#203029] text-slate-400">
                        <tr>
                          <th className="py-2 pr-3">Site</th>
                          <th className="py-2 pr-3">Region</th>
                          <th className="py-2 pr-3">Cost</th>
                          <th className="py-2 pr-3">Utility</th>
                          <th className="py-2 pr-3">Species of Concern</th>
                          <th className="py-2 pr-3">Reasoning</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a2822] text-slate-200">
                        {verPlan.selected_sites.map((s) => (
                          <tr key={s.site_id}>
                            <td className="py-1.5 pr-3 font-mono text-emerald-300">{s.site_id}</td>
                            <td className="py-1.5 pr-3">{s.region}</td>
                            <td className="py-1.5 pr-3">{s.audit_cost}</td>
                            <td className="py-1.5 pr-3 font-semibold">{s.priority_score.toFixed(4)}</td>
                            <td className="py-1.5 pr-3 font-mono">{s.main_species_of_concern.join(", ")}</td>
                            <td className="py-1.5 pr-3 text-slate-400">{s.scientific_reasoning}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </Card>
            </div>
          )}

          {/* 7. MODEL EVALUATION */}
          {tab === "evaluation" && modelComp && (
            <div className="space-y-6">
              <div className="flex flex-wrap gap-2">
                {[
                  ["model-comparison", "json"],
                  ["evaluation", "json"],
                  ["sampling-bias", "json"],
                  ["verification-plan", "json"],
                  ["verification-plan", "csv"],
                  ["predictions", "csv"],
                  ["blind-predictions", "csv"],
                  ["local-loss", "csv"],
                  ["uncertainty", "csv"],
                ].map(([art, fmt]) => (
                  <a
                    key={`${art}-${fmt}`}
                    href={`${API_BASE_URL}/api/v1/ghost/export?artifact=${art}&format=${fmt}`}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#284034] bg-[#14221c] px-2.5 py-1.5 text-xs text-slate-200 hover:border-emerald-500/50"
                  >
                    <Download className="h-3.5 w-3.5" />
                    {art}.{fmt}
                  </a>
                ))}
              </div>

              <Card>
                <SectionHeader
                  title="Model Comparison (CAL Out-of-Fold · GroupKFold-5 by site_id)"
                  subtitle={modelComp.estimator_note}
                />
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[#203029] text-slate-400">
                      <tr>
                        <th className="py-2 pr-3">Model</th>
                        <th className="py-2 pr-3">Brier</th>
                        <th className="py-2 pr-3">LogLoss</th>
                        <th className="py-2 pr-3">ROC-AUC</th>
                        <th className="py-2 pr-3">PR-AUC</th>
                        <th className="py-2 pr-3">Accuracy</th>
                        <th className="py-2 pr-3">Bal. Acc</th>
                        <th className="py-2 pr-3">F1</th>
                        <th className="py-2 pr-3">FPR / FNR</th>
                        <th className="py-2 pr-3">Calibrated</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1a2822] text-slate-200">
                      {Object.values(modelComp.models).map((info) => {
                        const m = info.cal_oof_metrics;
                        const sel = info.model_name === modelComp.selected_model;
                        return (
                          <tr key={info.model_name} className={sel ? "bg-emerald-950/25" : ""}>
                            <td className="py-2 pr-3 font-mono font-semibold text-emerald-300">
                              {info.model_name}
                              {sel ? " ★" : ""}
                            </td>
                            <td className="py-2 pr-3">{fmtNum(m.brier_score, 4)}</td>
                            <td className="py-2 pr-3">{fmtNum(m.log_loss, 4)}</td>
                            <td className="py-2 pr-3">{fmtNum(m.roc_auc, 4)}</td>
                            <td className="py-2 pr-3">{fmtNum(m.pr_auc, 4)}</td>
                            <td className="py-2 pr-3">{fmtPct(m.accuracy)}</td>
                            <td className="py-2 pr-3">{fmtPct(m.balanced_accuracy)}</td>
                            <td className="py-2 pr-3">{fmtPct(m.f1_score)}</td>
                            <td className="py-2 pr-3">
                              {fmtPct(m.false_positive_rate)} / {fmtPct(m.false_negative_rate)}
                            </td>
                            <td className="py-2 pr-3">{info.calibration_applied ? "Sigmoid" : "No"}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </Card>

              {modelComp.models[modelComp.selected_model]?.reliability_curve && (
                <Card>
                  <SectionHeader
                    title={`Reliability / Calibration Curve — ${modelComp.selected_model}`}
                    subtitle="Out-of-fold mean predicted probability vs. empirical CAL occupancy rate."
                  />
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={modelComp.models[modelComp.selected_model].reliability_curve!.filter(
                          (b) => b.count > 0
                        )}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                        <XAxis dataKey="bin" stroke="#94a3b8" fontSize={11} />
                        <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 1]} />
                        <Tooltip contentStyle={{ backgroundColor: "#111c17", border: "1px solid #284034" }} />
                        <Legend />
                        <Line dataKey="mean_predicted" name="Mean Predicted" stroke="#f59e0b" strokeWidth={2} />
                        <Line dataKey="empirical_rate" name="Empirical Rate" stroke="#10b981" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </Card>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
