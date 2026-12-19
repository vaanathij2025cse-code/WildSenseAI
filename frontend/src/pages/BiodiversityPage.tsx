import React, { useCallback, useEffect, useState } from "react";
import { HelpCircle, RefreshCw, Trees } from "lucide-react";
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
import type { BiodiversitySummary, DetectionEvent } from "../types/api";
import {
  Card,
  EmptyState,
  ErrorBanner,
  IndeterminateProgress,
  MetricCard,
  SectionHeader,
} from "../components/ui";

export function BiodiversityPage() {
  const [sensorZone, setSensorZone] = useState("");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [summary, setSummary] = useState<BiodiversitySummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadBiodiversity = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const obsPage = await apiClient.listObservations({
        limit: 500,
        sensor_zone: sensorZone.trim() || undefined,
        start_date: startDate || undefined,
        end_date: endDate || undefined,
      });

      const events: DetectionEvent[] = [];
      const verifiedIds: string[] = [];
      for (const obs of obsPage.items) {
        if (obs.verification_status === "rejected") continue;
        events.push({
          event_id: obs.observation_id,
          modality: obs.primary_modality,
          label: obs.effective_label,
          species: obs.effective_species,
          confidence: obs.max_confidence,
          timestamp: obs.capture_timestamp || obs.created_at,
          source: obs.source_media_ref || obs.observation_id,
          bounding_boxes: [],
          model_name: obs.model_name,
          metadata: {
            taxon_rank: obs.effective_taxon_rank,
            sensor_zone: obs.sensor_zone,
            uncertain: obs.verification_status === "uncertain",
            expert_verified: obs.verification_status === "confirmed",
          },
        });
        if (obs.verification_status === "confirmed") {
          verifiedIds.push(obs.observation_id);
        }
      }

      const bio = await apiClient.computeBiodiversity({
        events,
        counting_unit: "deduped_source_presence",
        expert_verified_event_ids: verifiedIds,
      });
      setSummary(bio);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to compute biodiversity summary.");
    } finally {
      setLoading(false);
    }
  }, [sensorZone, startDate, endDate]);

  useEffect(() => {
    loadBiodiversity();
  }, [loadBiodiversity]);

  const speciesData = summary
    ? Object.entries(summary.species_counts).map(([species, count]) => ({ species, count }))
    : [];
  const temporalData = summary
    ? Object.entries(summary.temporal_activity_distribution).map(([hour, count]) => ({
        hour: hour === "unknown_timestamp" ? "Unknown" : `${hour}:00 UTC`,
        count,
      }))
    : [];
  const zoneData = summary
    ? Object.entries(summary.sensor_zone_activity_distribution).map(([zone, count]) => ({
        zone,
        count,
      }))
    : [];

  return (
    <div className="space-y-6">
      <Card>
        <SectionHeader
          title="Biodiversity & Ecological Activity Filters"
          subtitle="Metrics exclude unknowns, family-level rollups, and repeated audio windows"
          right={
            <button
              type="button"
              onClick={loadBiodiversity}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#24362e] bg-[#16241e] px-3 py-1.5 text-xs text-slate-200 hover:bg-[#1e3128]"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
            </button>
          }
        />
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <label className="text-xs">
            <span className="text-slate-400">Filter Sensor Zone</span>
            <input
              type="text"
              placeholder="All zones"
              value={sensorZone}
              onChange={(e) => setSensorZone(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
            />
          </label>
          <label className="text-xs">
            <span className="text-slate-400">Start Date (ISO)</span>
            <input
              type="date"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
            />
          </label>
          <label className="text-xs">
            <span className="text-slate-400">End Date (ISO)</span>
            <input
              type="date"
              value={endDate}
              onChange={(e) => setEndDate(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
            />
          </label>
        </div>
      </Card>

      {loading && <IndeterminateProgress label="Aggregating biodiversity indices..." />}
      {error && <ErrorBanner message={error} onRetry={loadBiodiversity} />}

      {summary && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="Observed Species Richness (S)"
              value={summary.observed_species_richness}
              subtext={`${summary.species_records_evaluated} deduplicated species units`}
              icon={Trees}
              tone="sage"
            />
            <MetricCard
              label="Shannon Index (H')"
              value={summary.shannon_diversity_index !== null && summary.shannon_diversity_index !== undefined ? summary.shannon_diversity_index.toFixed(4) : "Insufficient Data"}
              subtext="Natural log -Σ p_i ln(p_i)"
              icon={HelpCircle}
            />
            <MetricCard
              label="Gini-Simpson (1 - D)"
              value={summary.simpson_diversity_index !== null && summary.simpson_diversity_index !== undefined ? summary.simpson_diversity_index.toFixed(4) : "Insufficient Data"}
              subtext={summary.simpson_convention}
              icon={HelpCircle}
            />
            <MetricCard
              label="Diversity Provenance"
              value={summary.diversity_source.replace(/_/g, " ")}
              subtext={`Unit: ${summary.counting_unit}`}
            />
          </div>

          {summary.status === "insufficient_data" ? (
            <EmptyState
              icon={Trees}
              title="Insufficient Species-Level Observations"
              description="Shannon H' and Simpson diversity require at least one persisted species-rank observation (not only coarse categories, unknown labels, or family rollups)."
            />
          ) : (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
              <Card>
                <SectionHeader title="Species Observation Frequencies" />
                <div className="mt-3 h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={speciesData} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" stroke="#1f3129" />
                      <XAxis type="number" allowDecimals={false} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <YAxis dataKey="species" type="category" width={115} tick={{ fill: "#cbd5e1", fontSize: 10 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#111c17", borderColor: "#24362e", fontSize: 12 }}
                      />
                      <Bar dataKey="count" fill="#34d399" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>

              <Card>
                <SectionHeader title="Temporal Activity (UTC Hour)" />
                <div className="mt-3 h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={temporalData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1f3129" />
                      <XAxis dataKey="hour" tick={{ fill: "#94a3b8", fontSize: 10 }} />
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
                <SectionHeader title="Sensor-Zone Distribution" />
                <div className="mt-3 h-56">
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
          )}

          <Card>
            <SectionHeader title="Taxonomic Specificity & Modality Breakdown" />
            <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-2 text-xs">
              <div>
                <p className="mb-2 font-semibold text-slate-300">Taxonomic Specificity Counts</p>
                <div className="space-y-1">
                  {Object.entries(summary.species_vs_family_counts).map(([k, v]) => (
                    <div key={k} className="flex justify-between border-b border-[#1c2b24] py-1">
                      <span className="text-slate-400">{k.replace(/_/g, " ")}</span>
                      <span className="font-mono text-slate-100">{v}</span>
                    </div>
                  ))}
                </div>
              </div>
              <div>
                <p className="mb-2 font-semibold text-slate-300">Modality Contributions & Notes</p>
                <div className="space-y-1">
                  {Object.entries(summary.modality_contributions).map(([k, v]) => (
                    <div key={k} className="flex justify-between border-b border-[#1c2b24] py-1">
                      <span className="text-slate-400">{k}</span>
                      <span className="font-mono text-slate-100">{v}</span>
                    </div>
                  ))}
                </div>
                <p className="mt-3 text-[11px] leading-relaxed text-amber-200/80">
                  {summary.disclaimer}
                </p>
              </div>
            </div>
          </Card>
        </>
      )}
    </div>
  );
}
