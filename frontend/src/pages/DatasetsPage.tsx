import { useEffect, useState } from "react";
import { Files, RefreshCw, ShieldCheck } from "lucide-react";
import { Card, EmptyState, ErrorBanner, MetricCard, SectionHeader } from "../components/ui";
import { apiClient } from "../services/apiClient";
import type {
  DatasetPage,
  DatasetQuality,
  DatasetSummary,
  DiscoveryStatusResponse,
} from "../types/api";

const pageSize = 20;
const button = "rounded-lg border border-[#365446] px-3 py-2 text-xs font-medium text-emerald-100 hover:bg-emerald-900/40 disabled:opacity-40";
type View = { summary: DatasetSummary; quality: DatasetQuality; page: DatasetPage };

function Counts({ title, counts }: { title: string; counts: Record<string, number> }) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  return (
    <Card>
      <SectionHeader title={title} />
      <dl className="mt-3 max-h-56 space-y-2 overflow-y-auto text-sm">
        {entries.map(([key, count]) => (
          <div key={key} className="flex justify-between gap-3 border-t border-[#24362e] pt-2">
            <dt className="break-all text-slate-300">{key.replaceAll("_", " ")}</dt>
            <dd className="font-mono text-emerald-200">{count.toLocaleString()}</dd>
          </div>
        ))}
        {!entries.length && <div className="text-slate-400">None recorded</div>}
      </dl>
    </Card>
  );
}

export function DatasetsPage() {
  const [view, setView] = useState<View | null>(null);
  const [discoveryStatus, setDiscoveryStatus] = useState<DiscoveryStatusResponse | null>(null);
  const [manifest, setManifest] = useState("");
  const [offset, setOffset] = useState(0);
  const [issues, setIssues] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setBusy(true);
    Promise.all([
      apiClient.datasetSummary(),
      apiClient.datasetQuality(),
      apiClient.datasetSamples(offset, pageSize, issues),
      apiClient.fetchDiscoveryStatus().catch(() => null),
    ])
      .then(([summary, quality, page, discStatus]) => {
        if (!active) return;
        if (summary.revision !== quality.revision || summary.revision !== page.revision) {
          throw new Error("The catalogue changed during loading. Refresh to see the latest revision.");
        }
        if (offset && !page.items.length) {
          setOffset(0);
          return;
        }
        setView({ summary, quality, page });
        setDiscoveryStatus(discStatus);
      })
      .catch((e) => {
        if (active) {
          setView(null);
          setError(e.message);
        }
      })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [refresh, offset, issues]);

  const reload = () => { setError(""); setRefresh((n) => n + 1); };
  async function run(action: () => Promise<unknown>) {
    setBusy(true);
    setError("");
    try {
      await action();
      setOffset(0);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Dataset request failed");
    } finally {
      setRefresh((n) => n + 1);
    }
  }

  if (!view) return error ? <ErrorBanner message={error} onRetry={reload} /> :
    <p role="status" className="text-slate-400">Loading catalogue…</p>;
  const { summary, quality, page } = view;
  const plan = summary.split_plan;
  return (
    <div className="space-y-5" aria-busy={busy}>
      {error && <ErrorBanner message={error} onRetry={reload} />}
      <Card>
        <SectionHeader title="Local catalogue"
          subtitle={summary.manifest_path ? summary.manifest_path + " · Revision " + summary.revision :
            "Place a CSV or JSONL manifest and its media under the configured datasets directory."}
          right={<button className={button} disabled={busy} onClick={reload}>
            <RefreshCw className="mr-2 inline h-3 w-3" />Refresh</button>} />
        <form className="mt-4 flex flex-wrap gap-2" onSubmit={(event) => {
          event.preventDefault();
          if (summary.total && !window.confirm("Replace the active catalogue, raw annotations and split plan? Keep the original manifest for recovery.")) return;
          void run(() => apiClient.importDataset(manifest.trim(), summary.revision));
        }}>
          <input required maxLength={512} aria-label="Relative manifest path" placeholder="Relative path to CSV or JSONL"
            value={manifest} onChange={(e) => setManifest(e.target.value)}
            className="min-w-0 flex-auto rounded-lg border border-[#365446] bg-[#0e1713] px-3 py-2 text-sm" />
          <button type="submit" disabled={busy || !manifest.trim()} className={button + " bg-emerald-900/60"}>
            {summary.total ? "Replace catalogue" : "Import manifest"}
          </button>
          <button type="button" disabled={busy || !summary.total} className={button}
            onClick={() => run(apiClient.validateDataset)}>Revalidate</button>
          <button type="button" disabled={busy || !summary.eligible || !!plan} className={button}
            onClick={() => run(apiClient.prepareDatasetSplits)}>Prepare splits</button>
        </form>
        {busy && <p role="status" className="mt-3 text-xs text-emerald-200">Updating catalogue…</p>}
      </Card>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Imported rows" value={summary.total} icon={Files} />
        <MetricCard label="Eligible rows" value={summary.eligible} icon={ShieldCheck} tone="sage"
          subtext={summary.unique_hashes + " distinct eligible hashes"} />
        <MetricCard label="Excluded rows" value={quality.invalid} tone={quality.invalid ? "red" : "default"} />
        <MetricCard label="Duplicate rows" value={quality.duplicate_rows}
          subtext={quality.duplicate_groups + " repeated hashes"} />
      </div>
      {discoveryStatus && (
        <Card>
          <SectionHeader
            title="BioNovel Reference Index Status"
            subtitle={`Policy ${discoveryStatus.calibration_status.policy_version} (${discoveryStatus.calibration_status.status}) · Visual embeddings: ${discoveryStatus.visual_embedding_status.replace(/_/g, " ")}`}
            right={
              <button
                type="button"
                disabled={busy || !summary.eligible || !plan}
                className={button}
                onClick={() => run(() => apiClient.buildDiscoveryReference(true))}
              >
                Build Reference Index
              </button>
            }
          />
          <div className="mt-3 grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-2.5">
              <div className="text-slate-400">Index State</div>
              <div className="mt-1 font-mono text-emerald-300">
                {discoveryStatus.reference_status.replace(/_/g, " ")}
              </div>
            </div>
            <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-2.5">
              <div className="text-slate-400">Reference Entries</div>
              <div className="mt-1 font-mono text-slate-100">
                {discoveryStatus.reference_metadata?.total_entries ?? 0} total (
                {discoveryStatus.reference_metadata?.acoustic_embedding_entries ?? 0} YAMNet 1024-D)
              </div>
            </div>
            <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-2.5">
              <div className="text-slate-400">Held-Out Excluded</div>
              <div className="mt-1 font-mono text-amber-200">
                {discoveryStatus.reference_metadata?.held_out_species.join(", ") || "none"}
              </div>
            </div>
            <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-2.5">
              <div className="text-slate-400">Calibration Records</div>
              <div className="mt-1 font-mono text-slate-100">
                {discoveryStatus.calibration_status.calibration_sample_count} (uncalibrated)
              </div>
            </div>
          </div>
        </Card>
      )}
      {!summary.total ? <EmptyState icon={Files} title="No imported records"
        description="Import a local manifest to inspect sources, validate media and prepare independent evaluation groups." /> : <>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          <Counts title="Sources" counts={summary.sources} />
          <Counts title="Modalities" counts={summary.modalities} />
          <Counts title="Eligible classes" counts={summary.classes} />
          <Counts title="Errors" counts={quality.errors} />
          <Counts title="Warnings" counts={quality.warnings} />
          <Counts title="Eligible splits" counts={summary.splits} />
        </div>
        <Card>
          <SectionHeader title="Sample review"
            subtitle={plan ? "Seed " + plan.seed + " · Held out for test — " + (plan.held_out_species.join(", ") || "none") :
              "Split preparation groups matching hashes and recording sessions. Use calibration alone for tuning."}
            right={<label className="text-xs text-slate-300"><input type="checkbox" checked={issues}
              disabled={busy} onChange={(e) => { setOffset(0); setIssues(e.target.checked); }} /> Findings only</label>} />
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead><tr>{["Row / source", "Media or table", "Label", "License", "Split / group", "Findings"].map(
                h => <th key={h} className="p-2 text-slate-400">{h}</th>)}</tr></thead>
              <tbody>{page.items.map(s => <tr key={s.sample_id} className="border-t border-[#24362e]">
                <td className="p-2">#{s.row_number} {s.source_dataset} · {s.source_record_id}</td>
                <td className="max-w-56 break-all p-2">{s.modality} · {s.relative_path}</td>
                <td className="p-2">{s.scientific_name || s.biological_label || "—"}</td>
                <td className="p-2">{s.license || "—"}</td>
                <td className="p-2">{s.split || "—"} {s.evaluation_group}</td>
                <td className="p-2"><div className="text-red-300">{s.errors.join(", ")}</div>
                  <div className="text-amber-200">{s.warnings.join(", ")}</div></td>
              </tr>)}</tbody>
            </table>
          </div>
          <div className="mt-3 flex items-center justify-end gap-3 text-xs text-slate-400">
            {page.total ? `${offset + 1}–${offset + page.items.length} of ${page.total}` : "No matches"}
            <button className={button} disabled={busy || !offset} onClick={() => setOffset(offset - pageSize)}>Previous</button>
            <button className={button} disabled={busy || offset + pageSize >= page.total}
              onClick={() => setOffset(offset + pageSize)}>Next</button>
          </div>
        </Card>
      </>}
    </div>
  );
}
