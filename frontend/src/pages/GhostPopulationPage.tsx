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
import { Download, ShieldCheck, AlertTriangle } from "lucide-react";
import { API_BASE_URL, apiClient } from "../services/apiClient";
import type {
  GhostBaselineResponse,
  GhostDataQualityResponse,
  GhostFeaturesPageResponse,
  GhostOverviewResponse,
  GhostSpeciesRecord,
  GhostStatusResponse,
} from "../types/api";
import { Card, EmptyState, ErrorBanner, MetricCard, SectionHeader } from "../components/ui";

function fmtPct(v?: number | null): string {
  if (v == null) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

export function GhostPopulationPage() {
  const [status, setStatus] = useState<GhostStatusResponse | null>(null);
  const [overview, setOverview] = useState<GhostOverviewResponse | null>(null);
  const [quality, setQuality] = useState<GhostDataQualityResponse | null>(null);
  const [baseline, setBaseline] = useState<GhostBaselineResponse | null>(null);
  const [speciesList, setSpeciesList] = useState<GhostSpeciesRecord[]>([]);
  const [features, setFeatures] = useState<GhostFeaturesPageResponse | null>(null);

  const [waveFilter, setWaveFilter] = useState<string>("");
  const [regionFilter, setRegionFilter] = useState<string>("");
  const [speciesFilter, setSpeciesFilter] = useState<string>("");
  const [splitFilter, setSplitFilter] = useState<string>("");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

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
        }
      } catch (err) {
        if (!ac.signal.aborted) {
          setError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (!ac.signal.aborted) setLoading(false);
      }
    };
    load();
    return () => ac.abort();
  }, []);

  useEffect(() => {
    if (status?.status !== "ready") return;
    const ac = new AbortController();
    apiClient
      .fetchGhostFeatures(
        {
          wave: waveFilter || undefined,
          region: regionFilter || undefined,
          species_id: speciesFilter || undefined,
          split: splitFilter || undefined,
          limit: 12,
          offset: 0,
        },
        ac.signal
      )
      .then((res) => setFeatures(res))
      .catch(() => {
        if (!ac.signal.aborted) setFeatures(null);
      });
    return () => ac.abort();
  }, [status?.status, waveFilter, regionFilter, speciesFilter, splitFilter]);

  const waveChartData = useMemo(() => {
    if (!baseline) return [];
    return Object.entries(baseline.by_wave).map(([wave, m]) => ({
      wave,
      detected: m.detected_pairs,
      occupied: m.occupied_pairs,
      fprPct: m.false_positive_rate != null ? +(m.false_positive_rate * 100).toFixed(1) : 0,
      fnrPct: m.false_negative_rate != null ? +(m.false_negative_rate * 100).toFixed(1) : 0,
      effortPct:
        baseline.monitoring_effort_by_wave[wave]?.effort_ratio != null
          ? +(baseline.monitoring_effort_by_wave[wave].effort_ratio! * 100).toFixed(1)
          : 0,
      failedSurveys: baseline.monitoring_effort_by_wave[wave]?.failed_zero_effort_surveys ?? 0,
    }));
  }, [baseline]);

  const regionChartData = useMemo(() => {
    if (!overview) return [];
    return overview.regions.map((r) => ({
      region: r.region,
      CAL: r.cal_sites,
      BLIND: r.blind_sites,
    }));
  }, [overview]);

  const activeRegionMetrics =
    baseline && regionFilter ? baseline.by_region[regionFilter] : baseline?.overall;
  const activeWaveMetrics =
    baseline && waveFilter ? baseline.by_wave[waveFilter] : activeRegionMetrics;
  const activeMetrics =
    baseline && speciesFilter ? baseline.by_species[speciesFilter] : activeWaveMetrics;

  if (loading) {
    return <p className="text-sm text-slate-400">Loading Ghost Population Phase 4A audit…</p>;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-50">
            The Ghost Population — Sampling-Bias Audit (Phase 4A)
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Independent offline dataset namespace{" "}
            <code className="text-emerald-300">ghost_population</code>. Deterministic cleaning,
            strict CAL/BLIND isolation, and naive detection baseline.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-950/40 px-3 py-1 text-xs font-medium text-amber-200">
            <AlertTriangle className="h-3.5 w-3.5" />
            Corrected occupancy modeling pending Phase 4B
          </span>
          {status?.status === "ready" && (
            <>
              <a
                href={`${API_BASE_URL}/api/v1/ghost/reports/data-quality`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#284034] bg-[#14221c] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-emerald-500/50"
              >
                <Download className="h-3.5 w-3.5" />
                Data Quality JSON
              </a>
              <a
                href={`${API_BASE_URL}/api/v1/ghost/reports/baseline`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#284034] bg-[#14221c] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-emerald-500/50"
              >
                <Download className="h-3.5 w-3.5" />
                Baseline JSON
              </a>
            </>
          )}
        </div>
      </div>

      {error && <ErrorBanner message={error} />}

      {!status || status.status !== "ready" ? (
        <EmptyState
          icon={AlertTriangle}
          title="Ghost Population artifacts not ready"
          description={
            status?.message ||
            "Run scripts/prepare_ghost_dataset.py to ingest datasets/ghost_population/raw/."
          }
        />
      ) : (
        <>
          {/* Overview Cards */}
          {overview && (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <MetricCard
                label="Sites (CAL / BLIND)"
                value={`${overview.total_sites}`}
                subtext={`${overview.cal_sites} labelled CAL · ${overview.blind_sites} unlabelled BLIND`}
              />
              <MetricCard
                label="Unique Surveys"
                value={`${overview.unique_surveys.toLocaleString()}`}
                subtext={`${overview.valid_operational_surveys.toLocaleString()} valid · ${overview.failed_surveys} zero-effort`}
              />
              <MetricCard
                label="Detector Outputs"
                value={`${overview.unique_detector_outputs.toLocaleString()}`}
                subtext={`${overview.total_species} species × ${overview.waves.length} waves (${overview.feature_grid_rows.toLocaleString()} grid rows)`}
              />
              <MetricCard
                label="Isolation Check"
                value={overview.cal_blind_mutually_exclusive ? "Verified" : "Overlap"}
                subtext="Labels stored strictly apart from feature grid"
              />
            </div>
          )}

          {/* Filters */}
          <Card>
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="font-medium text-slate-300">Filter baseline &amp; features:</span>
              <select
                value={waveFilter}
                onChange={(e) => setWaveFilter(e.target.value)}
                className="rounded-lg border border-[#284034] bg-[#0e1713] px-2.5 py-1.5 text-slate-200"
              >
                <option value="">All Waves</option>
                {(overview?.waves ?? []).map((w) => (
                  <option key={w} value={w}>
                    {w}
                  </option>
                ))}
              </select>
              <select
                value={regionFilter}
                onChange={(e) => setRegionFilter(e.target.value)}
                className="rounded-lg border border-[#284034] bg-[#0e1713] px-2.5 py-1.5 text-slate-200"
              >
                <option value="">All Regions</option>
                {(overview?.regions ?? []).map((r) => (
                  <option key={r.region} value={r.region}>
                    {r.region}
                  </option>
                ))}
              </select>
              <select
                value={speciesFilter}
                onChange={(e) => setSpeciesFilter(e.target.value)}
                className="rounded-lg border border-[#284034] bg-[#0e1713] px-2.5 py-1.5 text-slate-200"
              >
                <option value="">All Species</option>
                {speciesList.map((sp) => (
                  <option key={sp.species_id} value={sp.species_id}>
                    {sp.species_id} ({sp.guild})
                  </option>
                ))}
              </select>
              <select
                value={splitFilter}
                onChange={(e) => setSplitFilter(e.target.value)}
                className="rounded-lg border border-[#284034] bg-[#0e1713] px-2.5 py-1.5 text-slate-200"
              >
                <option value="">All Splits (Features)</option>
                <option value="CAL">CAL</option>
                <option value="BLIND">BLIND</option>
              </select>
            </div>
          </Card>

          {/* Charts Row 1 */}
          <div className="grid gap-6 lg:grid-cols-2">
            <Card>
              <SectionHeader
                title="CAL Detection vs. Actual Occupancy by Wave"
                subtitle="Naive any-valid-visit detection overestimates occupancy when false positives rise."
              />
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={waveChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                    <XAxis dataKey="wave" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#111c17",
                        border: "1px solid #284034",
                        color: "#e2e8f0",
                      }}
                    />
                    <Legend />
                    <Bar dataKey="detected" name="Detected Pairs" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="occupied" name="Actual Occupied" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <SectionHeader
                title="False Positive & Missed Detection Trends (CAL)"
                subtitle="Both FPR and FNR escalate sharply by W3."
              />
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={waveChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                    <XAxis dataKey="wave" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} unit="%" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#111c17",
                        border: "1px solid #284034",
                        color: "#e2e8f0",
                      }}
                    />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="fprPct"
                      name="False Positive Rate (%)"
                      stroke="#f97316"
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="fnrPct"
                      name="False Negative Rate (%)"
                      stroke="#38bdf8"
                      strokeWidth={2}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          {/* Charts Row 2 */}
          <div className="grid gap-6 lg:grid-cols-2">
            <Card>
              <SectionHeader
                title="Monitoring Effort Ratio by Wave"
                subtitle="Active operational minutes divided by scheduled minutes (all sites)."
              />
              <div className="h-60 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={waveChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                    <XAxis dataKey="wave" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 100]} unit="%" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#111c17",
                        border: "1px solid #284034",
                        color: "#e2e8f0",
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="effortPct"
                      name="Effort Ratio (%)"
                      stroke="#34d399"
                      strokeWidth={2}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <SectionHeader
                title="Region Distribution & CAL/BLIND Coverage"
                subtitle="Equal 20 CAL / 20 BLIND sites per region verified from supplied labels."
              />
              <div className="h-60 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={regionChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#203029" />
                    <XAxis dataKey="region" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#111c17",
                        border: "1px solid #284034",
                        color: "#e2e8f0",
                      }}
                    />
                    <Legend />
                    <Bar dataKey="CAL" fill="#10b981" stackId="a" />
                    <Bar dataKey="BLIND" fill="#64748b" stackId="a" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          {/* Naive Baseline Metrics & Local Losses */}
          {baseline && activeMetrics && (
            <div className="grid gap-6 lg:grid-cols-2">
              <Card>
                <SectionHeader
                  title="Naive Baseline Metrics (CAL Only)"
                  subtitle={
                    speciesFilter
                      ? `Species: ${speciesFilter}`
                      : waveFilter
                        ? `Wave: ${waveFilter}`
                        : regionFilter
                          ? `Region: ${regionFilter}`
                          : "Overall CAL (all waves, regions, species)"
                  }
                />
                <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Accuracy</div>
                    <div className="mt-1 text-base font-semibold text-slate-100">
                      {fmtPct(activeMetrics.accuracy)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Precision</div>
                    <div className="mt-1 text-base font-semibold text-slate-100">
                      {fmtPct(activeMetrics.precision)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Recall</div>
                    <div className="mt-1 text-base font-semibold text-slate-100">
                      {fmtPct(activeMetrics.recall)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">F1 Score</div>
                    <div className="mt-1 text-base font-semibold text-slate-100">
                      {fmtPct(activeMetrics.f1_score)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Balanced Acc</div>
                    <div className="mt-1 text-base font-semibold text-slate-100">
                      {fmtPct(activeMetrics.balanced_accuracy)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Coverage</div>
                    <div className="mt-1 text-base font-semibold text-slate-100">
                      {activeMetrics.evaluated_pairs}/{activeMetrics.total_pairs}
                    </div>
                  </div>
                </div>
                <p className="mt-3 text-xs text-slate-400">
                  Confusion matrix: TP={activeMetrics.tp}, TN={activeMetrics.tn}, FP=
                  {activeMetrics.fp}, FN={activeMetrics.fn}. Excluded (no valid visit):{" "}
                  {activeMetrics.excluded_no_valid_visit}.
                </p>
              </Card>

              <Card>
                <SectionHeader
                  title="W0 → W3 Local Species Loss Audit (CAL)"
                  subtitle="Demonstrates why raw detection trends are misleading."
                />
                <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Actual Losses</div>
                    <div className="mt-1 text-base font-semibold text-emerald-300">
                      {baseline.local_loss_w0_w3.actual_local_losses}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Apparent Losses</div>
                    <div className="mt-1 text-base font-semibold text-amber-300">
                      {baseline.local_loss_w0_w3.apparent_local_losses}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Correctly Identified</div>
                    <div className="mt-1 text-base font-semibold text-slate-100">
                      {baseline.local_loss_w0_w3.correctly_identified_losses}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Loss Precision</div>
                    <div className="mt-1 text-base font-semibold text-slate-100">
                      {fmtPct(baseline.local_loss_w0_w3.local_loss_precision)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Loss Recall</div>
                    <div className="mt-1 text-base font-semibold text-slate-100">
                      {fmtPct(baseline.local_loss_w0_w3.local_loss_recall)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#203029] bg-[#0e1713] p-3">
                    <div className="text-slate-400">Missed Actual</div>
                    <div className="mt-1 text-base font-semibold text-red-300">
                      {baseline.local_loss_w0_w3.missed_actual_losses}
                    </div>
                  </div>
                </div>
              </Card>
            </div>
          )}

          {/* Data Quality Report Table */}
          {quality && (
            <Card>
              <SectionHeader
                title="Deterministic Data Quality & Deduplication Summary"
                subtitle={`ZIP SHA-256: ${quality.zip_sha256.slice(0, 16)}…`}
              />
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#203029] text-slate-400">
                    <tr>
                      <th className="py-2 pr-4">Table</th>
                      <th className="py-2 pr-4">Raw Rows</th>
                      <th className="py-2 pr-4">Unique</th>
                      <th className="py-2 pr-4">Collapsed Dups</th>
                      <th className="py-2 pr-4">Conflicts</th>
                      <th className="py-2 pr-4">Quarantined</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2822] text-slate-200">
                    {quality.tables.map((t) => (
                      <tr key={t.table}>
                        <td className="py-2 pr-4 font-mono text-emerald-300">{t.table}</td>
                        <td className="py-2 pr-4">{t.raw_rows.toLocaleString()}</td>
                        <td className="py-2 pr-4">{t.unique_rows.toLocaleString()}</td>
                        <td className="py-2 pr-4">{t.duplicate_rows_collapsed.toLocaleString()}</td>
                        <td className="py-2 pr-4">{t.conflicting_duplicate_keys}</td>
                        <td className="py-2 pr-4">{t.quarantined_rows}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-4 flex items-start gap-2 rounded-lg border border-emerald-500/20 bg-emerald-950/20 p-3 text-xs text-emerald-200">
                <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0" />
                <span>
                  {quality.cal_blind_isolation.derivation} Equivalent duplicates collapsed after ID
                  normalization; conflicting duplicates quarantined. Missing values are never
                  coerced to zero.
                </span>
              </div>
            </Card>
          )}

          {/* Feature Sample Preview */}
          {features && (
            <Card>
              <SectionHeader
                title="Aggregated Feature Grid Preview"
                subtitle={`Showing ${features.items.length} of ${features.total.toLocaleString()} (site, species, wave) rows — no ground-truth labels attached.`}
              />
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#203029] text-slate-400">
                    <tr>
                      <th className="py-2 pr-3">Site</th>
                      <th className="py-2 pr-3">Split</th>
                      <th className="py-2 pr-3">Species</th>
                      <th className="py-2 pr-3">Wave</th>
                      <th className="py-2 pr-3">Valid / Failed</th>
                      <th className="py-2 pr-3">Effort Ratio</th>
                      <th className="py-2 pr-3">Det. Rate</th>
                      <th className="py-2 pr-3">Mean Score</th>
                      <th className="py-2 pr-3">Canopy</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2822] text-slate-200">
                    {features.items.map((f) => (
                      <tr key={`${f.site_id}-${f.species_id}-${f.wave}`}>
                        <td className="py-1.5 pr-3 font-mono">{f.site_id}</td>
                        <td className="py-1.5 pr-3">{f.split}</td>
                        <td className="py-1.5 pr-3 font-mono">{f.species_id}</td>
                        <td className="py-1.5 pr-3">{f.wave}</td>
                        <td className="py-1.5 pr-3">
                          {f.valid_operational_surveys} / {f.failed_surveys}
                        </td>
                        <td className="py-1.5 pr-3">{fmtPct(f.operational_effort_ratio)}</td>
                        <td className="py-1.5 pr-3">{fmtPct(f.detection_rate)}</td>
                        <td className="py-1.5 pr-3">
                          {f.mean_valid_model_score != null
                            ? f.mean_valid_model_score.toFixed(3)
                            : "—"}
                        </td>
                        <td className="py-1.5 pr-3">
                          {f.canopy_fraction != null ? f.canopy_fraction.toFixed(3) : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
