import { useEffect, useState } from "react";
import { Archive, ArrowLeft, ArrowRight, Binoculars, Database, RefreshCw, Search } from "lucide-react";
import type { AdaptionEvaluationResponse, ChallengeMetrics, GhostCase, PaginatedObservationsResponse, ResearchMatch, ResearchProvenance, ResearchQuality } from "../types/api";
import { apiClient } from "../services/apiClient";
import { Card, SectionHeader, ErrorBanner } from "./ui";
import { Matches, ResearchPanel } from "./ResearchPanel";

const input = "min-w-0 max-w-full rounded-lg border border-[#365446] bg-[#0b1310] px-3 py-2 text-sm text-slate-100";
const button = "cursor-pointer rounded-lg border border-[#365446] px-3 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-900/40 disabled:opacity-40";

function ObservationExplorer() {
  const [history, setHistory] = useState<PaginatedObservationsResponse>();
  const [offset, setOffset] = useState(0);
  const [ghost, setGhost] = useState<GhostCase[]>([]);
  const [source, setSource] = useState<"history" | "ghost">("history");
  const [choice, setChoice] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(true);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const ac = new AbortController();
    setBusy(true);
    setError("");
    setChoice("");
    (async () => {
      if (source === "history") {
        const page = await apiClient.listObservations({ offset, limit: 50 }, ac.signal);
        setHistory(page);
        setChoice(page.items[0]?.observation_id ?? "");
      } else {
        const plan = await apiClient.fetchGhostVerificationPlan(undefined, undefined, ac.signal);
        setGhost(plan.selected_sites.flatMap(s => s.main_species_of_concern.map(species_id => ({
          site_id: s.site_id, species_id, focus: "verification" as const,
        }))));
        setChoice("0");
      }
    })().catch(e => {
      if (!ac.signal.aborted) setError(source === "ghost" ? "Official plan unavailable. Prepare the Ghost dataset and models." : e.message);
    }).finally(() => { if (!ac.signal.aborted) setBusy(false); });
    return () => ac.abort();
  }, [source, offset, retry]);
  const selected = history?.items.find(r => r.observation_id === choice);
  const site = ghost[Number(choice)];
  return (
    <Card className="min-w-0">
      <SectionHeader title="Investigation explorer" subtitle="Select a saved model result or a site in the official verification plan." />
      <div className="my-4 flex flex-wrap gap-2">
        {(["history", "ghost"] as const).map(key => (
          <button type="button" key={key} aria-pressed={key === source}
            className={button + " flex items-center gap-2 aria-pressed:border-emerald-400/50 aria-pressed:bg-emerald-400/10"}
            onClick={() => setSource(key)}>
            {key === "history" ? <><Archive size={15} /> Saved observations</> : <><Binoculars size={15} /> Ghost field plan</>}
          </button>
        ))}
      </div>
      {busy ? <p role="status">Loading records…</p> : error ? <ErrorBanner message={error} onRetry={() => setRetry(x => x + 1)} /> :
        source === "history" && !history?.items.length ? (
          <p className="rounded-xl border border-dashed border-[#365446] p-5 text-sm text-slate-400">No saved records. Save an analysis or select the Ghost field plan.</p>
        ) : source === "ghost" && !ghost.length ? <p>No sites are currently allocated.</p> : (
          <>
            <div className="flex flex-wrap gap-2">
              <select className={input + " flex-1"} aria-label="Investigation record" value={choice} onChange={e => setChoice(e.target.value)}>
                {source === "history" ? history?.items.map(r => (
                  <option key={r.observation_id} value={r.observation_id}>{r.model_species || r.canonical_label} · {r.primary_modality} · {r.observation_id.slice(0, 8)}</option>
                )) : ghost.map((g, i) => <option key={i} value={i}>{g.site_id} · {g.species_id} · W3</option>)}
              </select>
              {source === "history" && history && history.total > history.limit && <>
                <button aria-label="Previous observations" className={button} disabled={!offset} onClick={() => setOffset(offset - history.limit)}><ArrowLeft size={15} /></button>
                <button aria-label="Next observations" className={button} disabled={offset + history.limit >= history.total} onClick={() => setOffset(offset + history.limit)}><ArrowRight size={15} /></button>
              </>}
            </div>
            {source === "history" && selected && (
              <>
                <p className="mt-3 text-xs text-slate-400">{selected.model_name} · model score {selected.max_confidence} · {selected.verification_status}</p>
                <ResearchPanel payload={{ observation_id: selected.observation_id }} />
              </>
            )}
            {source === "ghost" && site && <ResearchPanel payload={{ ghost: site }} />}
          </>
        )}
    </Card>
  );
}

function SearchExamples({ categories }: { categories: string[] }) {
  const [q, setQ] = useState("");
  const [category, setCategory] = useState("");
  const [hits, setHits] = useState<ResearchMatch[]>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  return (
    <Card>
      <SectionHeader title="Search synthetic examples" subtitle="Inspect validated methods, category and example IDs." />
      <form className="my-3 flex flex-wrap gap-2" onSubmit={async e => {
        e.preventDefault();
        setError("");
        setBusy(true);
        try { setHits(await apiClient.researchSearch(q, category)); }
        catch (err) { setError(err instanceof Error ? err.message : "Search unavailable"); }
        finally { setBusy(false); }
      }}>
        <input type="search" aria-label="Search instructions" placeholder="Describe a survey issue" minLength={2} maxLength={600}
               className={input + " flex-auto"} value={q} disabled={busy} onChange={e => { setQ(e.target.value); setHits(undefined); }} />
        <select className={input} aria-label="Scenario category" value={category} disabled={busy} onChange={e => { setCategory(e.target.value); setHits(undefined); }}>
          <option value="">All categories</option>
          {categories.map(c => <option key={c} value={c}>{c.replaceAll("_", " ")}</option>)}
        </select>
        <button type="submit" disabled={busy || q.trim().length < 2} className={button}><Search className="mr-2 inline" size={15} />{busy ? "Searching…" : "Search"}</button>
      </form>
      {error && <p role="alert">{error}</p>}
      {hits && (hits.length ? <Matches rows={hits} /> : <p>No compatible example met the similarity threshold.</p>)}
    </Card>
  );
}

function Evaluation({ report }: { report: NonNullable<AdaptionEvaluationResponse["research_challenge"]> }) {
  const fields: [keyof ChallengeMetrics, string, string][] = [
    ["relevant_at_one", "Relevant method at 1", "%"],
    ["relevant_at_k", "Relevant method at " + report.k, "%"], ["retrieval_coverage", "Retrieval coverage", "%"],
    ["valid_output", "Valid structure", "%"], ["recommendation_coverage", "Category and actions", "%"],
    ["expected_method_coverage", "Expected method in guidance", "%"],
    ["required_fields_complete", "Complete output", "%"], ["appropriate_abstention", "Appropriate abstention", "%"],
    ["missing_evidence_handling", "Missing evidence", "%"], ["unsupported_discovery_claims", "Discovery claims", ""],
    ["unsupported_extinction_claims", "Extinction claims", ""], ["mean_retrieval_ms", "Mean retrieval", " ms"],
    ["mean_latency_ms", "Mean guidance time", " ms"],
  ];
  return (
    <Card>
      <SectionHeader title="Independent challenge results" subtitle={report.challenge_size + " cases · " + report.retrieval_cases + " retrieval cases · " + report.missing_evidence_cases + " with missing evidence"} />
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-right text-xs tabular-nums">
          <thead className="text-emerald-200"><tr><th className="text-left">Automated check</th><th>Rules</th><th>Assisted</th></tr></thead>
          <tbody>{fields.map(([key, label, unit]) => (
            <tr key={key} className="border-b border-[#24362e]">
              <td className="py-2 text-left text-slate-300">{label}</td>
              {[report.baseline, report.assisted].map((group, n) => {
                const v = group[key];
                return <td key={n}>{typeof v !== "number" ? "—" : unit === "%" ? +(v * 100).toFixed(1) + "%" : v + unit}</td>;
              })}
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-slate-400">{report.assisted.reason && "Assisted run unavailable. " + report.assisted.reason + ". "}These checks measure workflow behavior. Scientific accuracy needs independent expert review.</p>
    </Card>
  );
}

export function ResearchExplorer({ provenance: p, quality, report, refresh, busy }: {
  provenance: ResearchProvenance; quality: ResearchQuality; report?: AdaptionEvaluationResponse["research_challenge"];
  refresh: () => void; busy: boolean;
}) {
  const categories = Object.entries(quality.category_distribution).sort((a, b) => b[1] - a[1]);
  return (
    <>
      <Card className="border-[#315444]">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="mb-2 flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-emerald-300"><Database size={15} /> Adaption AI · Offline retrieval</div>
            <h2 className="text-xl font-semibold">{p.status}</h2>
            <p className="mt-1 text-sm text-slate-300">{p.verified ? "Scientific recommendation examples generated using Adaption AI." : "Rule-based guidance is available. Synthetic retrieval is inactive."}</p>
          </div>
          <button type="button" onClick={refresh} className={button} disabled={busy}><RefreshCw size={14} className="mr-2 inline" />Refresh</button>
        </div>
        <dl className="mt-4 grid grid-cols-2 gap-3 border-t border-[#284034] pt-3 sm:grid-cols-4">
          {Object.entries({
            "Source rows": quality.total_rows,
            "Validated": quality.accepted_rows,
            "Rejected": quality.rejected_rows,
            "Duplicates": quality.duplicate_rows,
          }).map(([label, n]) =>
            <div key={label}><dt className="text-xs text-slate-400">{label}</dt><dd className="text-xl font-semibold tabular-nums">{n.toLocaleString()}</dd></div>)}
        </dl>
        {quality.sources && quality.sources.length > 0 && (
          <div className="mt-4 space-y-2">
            <div className="text-xs font-medium text-emerald-200">
              Source exports ({quality.sources.length}) ·
              {quality.cross_dataset_duplicate_rows != null && ` Cross-dataset duplicates: ${quality.cross_dataset_duplicate_rows} ·`}
              {" "}Priorities: {Object.entries(quality.priority_distribution).map(([k, v]) => `${k} ${v}`).join(" · ") || "none"}
            </div>
            <div className="grid gap-3 md:grid-cols-2">
              {quality.sources.map(src => (
                <div key={src.sha256} className="rounded-lg border border-[#284034] bg-emerald-950/30 p-3 text-xs text-emerald-100 [overflow-wrap:anywhere]">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <strong className="font-mono">{src.source_filename}</strong>
                    <span className="tabular-nums text-emerald-300">
                      {src.accepted_rows.toLocaleString()} / {src.total_rows.toLocaleString()} accepted
                    </span>
                  </div>
                  <p className="mt-1 text-slate-300">
                    Rejected {src.rejected_rows.toLocaleString()} · Duplicates {src.duplicate_rows.toLocaleString()}
                    {src.cross_dataset_duplicate_rows > 0 ? ` (${src.cross_dataset_duplicate_rows} cross-dataset)` : ""}
                    {src.structured_completion_percentage != null ? ` · ${src.structured_completion_percentage}% structured` : ""}
                  </p>
                  {src.sha256 === "10258b0a347fb3593c2df59cd878f78e8bf795f063531fc0383e7da80a7b0a23" && (
                    <p className="mt-1 text-slate-400">User-supplied platform metrics: Quality 9.5 · Grade A · Diversity 0.12 (synthetic data only).</p>
                  )}
                  <p className="mt-1 font-mono text-[10px] text-slate-400">SHA-256 {src.sha256}</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </Card>
      <div className="grid items-start gap-5 xl:grid-cols-[1.55fr_1fr]">
        <ObservationExplorer />
        <Card className="min-w-0 space-y-3 text-xs text-slate-300">
          <SectionHeader title="Scenarios and provenance" />
          {categories.length ? categories.map(([category,count]) => (
            <div key={category}>
              <div className="mb-1 flex justify-between gap-2"><span className="capitalize">{category.replaceAll("_"," ")}</span><span>{count}</span></div>
              <div className="h-1 rounded bg-[#24362e]"><div className="h-1 rounded bg-emerald-400" style={{width: (100*count/quality.accepted_rows) + "%"}} /></div>
            </div>
          )) : <p>No validated scenarios. Import the downloaded export to see the distribution.</p>}
          <div className="space-y-1 border-t border-[#24362e] pt-3 [overflow-wrap:anywhere]">
            <p>{p.source_filename ?? "No active export"} · {p.origin.replaceAll("_"," ")}</p>
            {p.sha256 && <p className="font-mono text-[11px] text-slate-400">SHA-256 {p.sha256}</p>}
            <p>TF-IDF · minimum cosine {p.threshold} · {p.indexed_rows} indexed</p>
            {quality.structured_completion_percentage != null && <p>{quality.structured_completion_percentage}% structured completions</p>}
            {Object.entries(quality.rejection_reasons).map(([reason,n]) => <p key={reason}>{reason.replaceAll("_"," ")} · {n}</p>)}
          </div>
          <p className="text-slate-400">Synthetic methods cannot confirm identity or absence. Model outputs and the official field budget stay unchanged.</p>
        </Card>
      </div>
      {p.verified && <SearchExamples categories={categories.map(([c]) => c)} />}
      {report ? <Evaluation report={report} /> : <Card>Run the offline importer to evaluate the current dataset.</Card>}
    </>
  );
}
