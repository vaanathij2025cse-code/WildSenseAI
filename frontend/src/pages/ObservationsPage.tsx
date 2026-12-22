import { ResearchPanel } from "../components/ResearchPanel";
import React, { useCallback, useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Database, Download, Eye, Trash2 } from "lucide-react";
import { appConfig } from "../config/appConfig";
import { apiClient } from "../services/apiClient";
import type { PaginatedObservationsResponse, PersistentObservation } from "../types/api";
import { useToast } from "../components/ToastProvider";
import {
  Card,
  ConfirmDialog,
  EmptyState,
  ErrorBanner,
  IndeterminateProgress,
  SectionHeader,
  TaxonomicRankBadge,
  VerificationBadge,
} from "../components/ui";

export function ObservationsPage() {
  const { pushToast } = useToast();
  const [species, setSpecies] = useState("");
  const [taxonRank, setTaxonRank] = useState("");
  const [modality, setModality] = useState("");
  const [sensorZone, setSensorZone] = useState("");
  const [verificationStatus, setVerificationStatus] = useState("");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [sortBy, setSortBy] = useState("created_at");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("desc");
  const [offset, setOffset] = useState(0);
  const limit = 15;

  const [page, setPage] = useState<PaginatedObservationsResponse | null>(null);
  const [selectedObs, setSelectedObs] = useState<PersistentObservation | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<PersistentObservation | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadObservations = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.listObservations({
        limit,
        offset,
        sort_by: sortBy,
        sort_order: sortOrder,
        species: species || undefined,
        taxon_rank: taxonRank || undefined,
        modality: modality || undefined,
        sensor_zone: sensorZone || undefined,
        verification_status: verificationStatus || undefined,
        start_date: startDate || undefined,
        end_date: endDate || undefined,
      });
      setPage(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load observations.");
    } finally {
      setLoading(false);
    }
  }, [offset, sortBy, sortOrder, species, taxonRank, modality, sensorZone, verificationStatus, startDate, endDate]);

  useEffect(() => {
    loadObservations();
  }, [loadObservations]);

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    try {
      await apiClient.deleteObservation(deleteTarget.observation_id);
      pushToast({
        type: "success",
        title: "Observation Deleted",
        message: `Removed ${deleteTarget.effective_species || deleteTarget.effective_label}.`,
      });
      if (selectedObs?.observation_id === deleteTarget.observation_id) {
        setSelectedObs(null);
      }
      setDeleteTarget(null);
      loadObservations();
    } catch (err) {
      pushToast({
        type: "error",
        title: "Delete Failed",
        message: err instanceof Error ? err.message : "Could not delete record.",
      });
    }
  };

  const exportParams = {
    species: species || undefined,
    taxon_rank: taxonRank || undefined,
    modality: modality || undefined,
    sensor_zone: sensorZone || undefined,
    verification_status: verificationStatus || undefined,
    start_date: startDate || undefined,
    end_date: endDate || undefined,
  };

  return (
    <div className="space-y-6">
      <Card>
        <SectionHeader
          title="Filter & Export Observation History"
          subtitle="All queries execute directly against local SQLite storage"
          right={
            appConfig.features.enableExport && (
              <div className="flex items-center gap-2">
                <a
                  href={apiClient.exportObservationsUrl({ format: "csv", ...exportParams })}
                  download
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#24362e] bg-[#16241e] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-emerald-500/40"
                >
                  <Download className="h-3.5 w-3.5" /> CSV
                </a>
                <a
                  href={apiClient.exportObservationsUrl({ format: "json", ...exportParams })}
                  download
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#24362e] bg-[#16241e] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-emerald-500/40"
                >
                  <Download className="h-3.5 w-3.5" /> JSON
                </a>
              </div>
            )
          }
        />

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <input
            type="text"
            placeholder="Search species / label..."
            value={species}
            onChange={(e) => {
              setOffset(0);
              setSpecies(e.target.value);
            }}
            className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-xs text-slate-100"
          />
          <select
            value={taxonRank}
            onChange={(e) => {
              setOffset(0);
              setTaxonRank(e.target.value);
            }}
            className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-xs text-slate-100"
          >
            <option value="">All Taxonomic Ranks</option>
            <option value="species">species</option>
            <option value="family">family</option>
            <option value="order">order</option>
            <option value="class">class</option>
          </select>
          <select
            value={modality}
            onChange={(e) => {
              setOffset(0);
              setModality(e.target.value);
            }}
            className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-xs text-slate-100"
          >
            <option value="">All Modalities</option>
            <option value="image">image</option>
            <option value="video">video</option>
            <option value="audio">audio</option>
          </select>
          <select
            value={verificationStatus}
            onChange={(e) => {
              setOffset(0);
              setVerificationStatus(e.target.value);
            }}
            className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-xs text-slate-100"
          >
            <option value="">All Verification States</option>
            <option value="unverified">unverified</option>
            <option value="confirmed">confirmed</option>
            <option value="uncertain">uncertain</option>
            <option value="rejected">rejected</option>
          </select>
          <input
            type="text"
            placeholder="Filter sensor zone..."
            value={sensorZone}
            onChange={(e) => {
              setOffset(0);
              setSensorZone(e.target.value);
            }}
            className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-xs text-slate-100"
          />
          <input
            type="date"
            value={startDate}
            onChange={(e) => {
              setOffset(0);
              setStartDate(e.target.value);
            }}
            className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-xs text-slate-100"
          />
          <input
            type="date"
            value={endDate}
            onChange={(e) => {
              setOffset(0);
              setEndDate(e.target.value);
            }}
            className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-xs text-slate-100"
          />
          <select
            value={`${sortBy}:${sortOrder}`}
            onChange={(e) => {
              const [sb, so] = e.target.value.split(":");
              setSortBy(sb);
              setSortOrder(so as "asc" | "desc");
            }}
            className="rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-xs text-slate-100"
          >
            <option value="created_at:desc">Newest First</option>
            <option value="created_at:asc">Oldest First</option>
            <option value="max_confidence:desc">Highest Confidence</option>
            <option value="species:asc">Species A–Z</option>
          </select>
        </div>
      </Card>

      {error && <ErrorBanner message={error} onRetry={loadObservations} />}
      {loading && <IndeterminateProgress label="Querying persisted SQLite observations..." />}

      {page && page.items.length === 0 ? (
        <EmptyState
          icon={Database}
          title="No Matching Observations"
          description="No persisted observations match your active filters, or no observations have been saved yet."
        />
      ) : (
        page && (
          <Card>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#24362e] text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Taxon / Label</th>
                    <th className="py-2 pr-3">Rank</th>
                    <th className="py-2 pr-3">Modality</th>
                    <th className="py-2 pr-3">Zone</th>
                    <th className="py-2 pr-3">Confidence</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Captured / Saved</th>
                    <th className="py-2 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2922]">
                  {page.items.map((obs) => (
                    <tr key={obs.observation_id} className="hover:bg-[#14221c]">
                      <td className="py-2.5 pr-3">
                        <p className="font-semibold text-slate-100">{obs.effective_label}</p>
                        {obs.effective_species && (
                          <p className="text-[11px] italic text-emerald-300">{obs.effective_species}</p>
                        )}
                      </td>
                      <td className="py-2.5 pr-3">
                        <TaxonomicRankBadge rank={obs.effective_taxon_rank} />
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">{obs.modalities.join("+")}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{obs.sensor_zone || "—"}</td>
                      <td className="py-2.5 pr-3 tabular-nums">{Math.round(obs.max_confidence * 100)}%</td>
                      <td className="py-2.5 pr-3">
                        <VerificationBadge status={obs.verification_status} />
                      </td>
                      <td className="py-2.5 pr-3 text-[11px] text-slate-400">
                        {new Date(obs.capture_timestamp || obs.created_at).toLocaleString()}
                      </td>
                      <td className="py-2.5 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => setSelectedObs(obs)}
                            className="rounded border border-[#24362e] bg-[#16241e] p-1 text-slate-200 hover:border-emerald-500/40"
                            title="Inspect observation"
                          >
                            <Eye className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => setDeleteTarget(obs)}
                            className="rounded border border-red-500/30 bg-red-950/30 p-1 text-red-200 hover:bg-red-900/40"
                            title="Delete observation"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-4 flex items-center justify-between border-t border-[#1d2d26] pt-3 text-xs text-slate-400">
              <span>
                Showing {offset + 1}–{Math.min(offset + limit, page.total)} of {page.total}
              </span>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={offset === 0}
                  onClick={() => setOffset(Math.max(0, offset - limit))}
                  className="inline-flex items-center gap-1 rounded border border-[#24362e] bg-[#16241e] px-2.5 py-1 disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" /> Prev
                </button>
                <button
                  type="button"
                  disabled={offset + limit >= page.total}
                  onClick={() => setOffset(offset + limit)}
                  className="inline-flex items-center gap-1 rounded border border-[#24362e] bg-[#16241e] px-2.5 py-1 disabled:opacity-40"
                >
                  Next <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </Card>
        )
      )}

      {selectedObs && (
        <Card>
          <SectionHeader
            title={`Observation Detail • ${selectedObs.observation_id}`}
            right={
              <button
                type="button"
                onClick={() => setSelectedObs(null)}
                className="text-xs text-slate-400 hover:text-white"
              >
                Close
              </button>
            }
          />
          <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 text-xs">
            <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3 space-y-1.5">
              <p className="font-semibold text-slate-200">Original Raw Model Output (Immutable)</p>
              <p>Label: {selectedObs.model_common_name || selectedObs.canonical_label}</p>
              <p>Species: {selectedObs.model_species || "None"}</p>
              <p>Rank: {selectedObs.model_taxon_rank || "Coarse / unspecified"}</p>
              <p>Model: {selectedObs.model_name}</p>
              <p>Scores: {JSON.stringify(selectedObs.model_scores)}</p>
            </div>
            <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3 space-y-1.5">
              <p className="font-semibold text-slate-200">Reviewer Corrections & Audit History</p>
              <p>Status: {selectedObs.verification_status}</p>
              <p>Corrected Label: {selectedObs.corrected_common_name || "—"}</p>
              <p>Corrected Species: {selectedObs.corrected_species || "—"}</p>
              {selectedObs.verification_history.length === 0 ? (
                <p className="text-slate-400">No review actions recorded yet.</p>
              ) : (
                <ul className="space-y-1 pt-1 text-[11px] text-slate-300">
                  {selectedObs.verification_history.map((h) => (
                    <li key={h.verification_id}>
                      [{new Date(h.created_at).toLocaleString()}] {h.reviewer_id}: {h.status}{" "}
                      {h.review_notes ? `— "${h.review_notes}"` : ""}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
          <ResearchPanel payload={{ observation_id: selectedObs.observation_id }} />
        </Card>
      )}

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete Observation?"
        message={`Delete '${deleteTarget?.effective_species || deleteTarget?.effective_label}' (${deleteTarget?.observation_id}) from SQLite? Referencing alert links will be detached safely.`}
        confirmLabel="Delete Observation"
        danger
        onConfirm={handleConfirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />
    </div>
  );
}
