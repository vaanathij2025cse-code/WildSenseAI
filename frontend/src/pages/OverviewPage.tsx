import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Welcome } from "../components/FieldOverview";
import {
  Activity,
  AudioLines,
  BellRing,
  Binoculars,
  CheckCircle2,
  Database,
  HelpCircle,
  RefreshCw,
  ScanSearch,
  Sparkles,
  Trees,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "../services/apiClient";
import type { DashboardSummaryResponse } from "../types/api";
import {
  Card,
  EmptyState,
  ErrorBanner,
  IndeterminateProgress,
  MetricCard,
  ModelStatusPill,
  SectionHeader,
  SeverityBadge,
  TaxonomicRankBadge,
  VerificationBadge,
} from "../components/ui";

export function OverviewPage() {
  const [summary, setSummary] = useState<DashboardSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadSummary = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.fetchDashboardSummary();
      setSummary(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard summary.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadSummary();
  }, []);

  if (loading && !summary) {
    return <IndeterminateProgress label="Loading live SQLite dashboard summary..." />;
  }

  if (error && !summary) {
    return <ErrorBanner message={error} onRetry={loadSummary} />;
  }

  const activityData = summary ? [...summary.recent_activity].reverse() : [];
  const modalityData = summary
    ? Object.entries(summary.observations_by_modality).map(([name, count]) => ({ name, count }))
    : [];
  const zoneData = summary
    ? Object.entries(summary.observations_by_sensor_zone).map(([zone, count]) => ({ zone, count }))
    : [];

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} onRetry={loadSummary} />}

      {/* Top Metrics */}
      <Welcome />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <MetricCard
          label="Total Observations"
          value={summary?.total_observations ?? 0}
          subtext="Persisted SQLite records"
          icon={Database}
        />
        <MetricCard
          label="Unique Species"
          value={summary?.unique_observed_species ?? 0}
          subtext={`${summary?.species_level_observations ?? 0} species-rank records`}
          icon={Trees}
          tone="sage"
        />
        <MetricCard
          label="Verified Species"
          value={summary?.verified_species_count ?? 0}
          subtext={`${summary?.verified_observations ?? 0} expert-confirmed`}
          icon={CheckCircle2}
          tone="sage"
        />
        <MetricCard
          label="Uncertain Records"
          value={summary?.uncertain_observations ?? 0}
          subtext="Need human review"
          icon={HelpCircle}
          tone={(summary?.uncertain_observations ?? 0) > 0 ? "amber" : "default"}
        />
        <MetricCard
          label="Open Alerts"
          value={summary?.open_alerts ?? 0}
          subtext="Local rule triggers"
          icon={BellRing}
          tone={(summary?.open_alerts ?? 0) > 0 ? "red" : "default"}
        />
      </div>

      {/* Model Readiness & Quick Shortcuts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <SectionHeader
            title="Offline AI Model Availability"
            subtitle="Verified against local disk assets without triggering inference"
            right={
              <button
                type="button"
                onClick={loadSummary}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#24362e] bg-[#16241e] px-2.5 py-1 text-xs text-slate-200 hover:bg-[#1d3028]"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
                Refresh
              </button>
            }
          />
          <div className="mt-3 flex flex-wrap gap-2">
            {summary &&
              Object.entries(summary.model_availability).map(([key, info]) => (
                <ModelStatusPill
                  key={key}
                  name={key==="speciesnet"?"MEGADETECTOR + SPECIESNET":key.replace(/_/g, " ").toUpperCase()}
                  available={Boolean(info.available)}
                />
              ))}
          </div>
        </Card>

        <Card>
          <SectionHeader title="Quick Analysis Shortcuts" />
          <div className="mt-3 grid grid-cols-2 gap-2">
            <Link
              to="/analyze"
              className="flex items-center gap-2 rounded-lg border border-emerald-500/35 bg-emerald-950/40 px-3 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-900/50"
            >
              <ScanSearch className="h-4 w-4 shrink-0" /> Multimodal
            </Link>
            <Link
              to="/wildlife"
              className="flex items-center gap-2 rounded-lg border border-[#24362e] bg-[#16241e] px-3 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500/40"
            >
              <Binoculars className="h-4 w-4 shrink-0 text-emerald-400" /> SpeciesNet
            </Link>
            <Link
              to="/acoustic"
              className="flex items-center gap-2 rounded-lg border border-[#24362e] bg-[#16241e] px-3 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500/40"
            >
              <AudioLines className="h-4 w-4 shrink-0 text-emerald-400" /> Acoustic Lab
            </Link>
            <Link
              to="/alerts"
              className="flex items-center gap-2 rounded-lg border border-[#24362e] bg-[#16241e] px-3 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500/40"
            >
              <BellRing className="h-4 w-4 shrink-0 text-amber-300" /> Review Queue
            </Link>
          </div>
        </Card>
      </div>

      {/* Empty state vs real charts */}
      {summary && summary.total_observations === 0 ? (
        <EmptyState
          icon={Sparkles}
          title="No Wildlife Observations Recorded Yet"
          description="Your local SQLite observation database is empty. Upload an image, video, or bioacoustic recording—or test a licensed local sample—to run real offline inference and populate biodiversity metrics."
          action={
            <Link
              to="/analyze"
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
            >
              <ScanSearch className="h-4 w-4" /> Analyze First Recording
            </Link>
          }
        />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <Card>
              <SectionHeader title="Recent Observation Activity" subtitle="Daily observation count" />
              <div className="mt-3 h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={activityData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f3129" />
                    <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <YAxis allowDecimals={false} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#111c17", borderColor: "#24362e", fontSize: 12 }}
                    />
                    <Bar dataKey="count" fill="#34d399" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <SectionHeader title="Modality Distribution" subtitle="Primary input channels" />
              <div className="mt-3 h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modalityData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f3129" />
                    <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis allowDecimals={false} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#111c17", borderColor: "#24362e", fontSize: 12 }}
                    />
                    <Bar dataKey="count" fill="#6ee7b7" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <SectionHeader title="Sensor Zone Activity" subtitle="Observations per spatial zone" />
              <div className="mt-3 h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={zoneData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f3129" />
                    <XAxis dataKey="zone" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <YAxis allowDecimals={false} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#111c17", borderColor: "#24362e", fontSize: 12 }}
                    />
                    <Bar dataKey="count" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card>
              <SectionHeader
                title="Recent Observations"
                right={
                  <Link to="/observations" className="text-xs text-emerald-400 hover:underline">
                    View all
                  </Link>
                }
              />
              <div className="mt-3 divide-y divide-[#1d2c25]">
                {summary?.recent_observations.slice(0, 6).map((obs) => (
                  <div key={obs.observation_id} className="flex items-center justify-between gap-3 py-2.5">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="truncate text-xs font-semibold text-slate-100">
                          {obs.effective_species || obs.effective_label}
                        </span>
                        <TaxonomicRankBadge rank={obs.effective_taxon_rank} />
                      </div>
                      <p className="mt-0.5 text-[11px] text-slate-400">
                        {obs.primary_modality} • {obs.sensor_zone || "unknown_zone"} •{" "}
                        {Math.round(obs.max_confidence * 100)}%
                      </p>
                    </div>
                    <VerificationBadge status={obs.verification_status} />
                  </div>
                ))}
              </div>
            </Card>

            <Card>
              <SectionHeader
                title="Recent Rule Alerts"
                right={
                  <Link to="/alerts" className="text-xs text-emerald-400 hover:underline">
                    Open queue
                  </Link>
                }
              />
              {summary?.recent_alerts.length === 0 ? (
                <p className="mt-4 text-xs text-slate-400">No alerts triggered yet.</p>
              ) : (
                <div className="mt-3 divide-y divide-[#1d2c25]">
                  {summary?.recent_alerts.slice(0, 6).map((a) => (
                    <div key={a.alert_id} className="flex items-start justify-between gap-3 py-2.5">
                      <div className="min-w-0">
                        <p className="truncate text-xs font-semibold text-slate-100">{a.title}</p>
                        <p className="mt-0.5 text-[11px] text-slate-400">
                          Rule: {a.rule_name} • Status: {a.status}
                        </p>
                      </div>
                      <SeverityBadge severity={a.severity} />
                    </div>
                  ))}
                </div>
              )}
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
