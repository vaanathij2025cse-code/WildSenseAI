import { useEffect, useRef, useState } from "react";
import { ClipboardList, FlaskConical } from "lucide-react";
import { apiClient } from "../services/apiClient";
import type { ResearchAdvice, ResearchMatch, ResearchRequest } from "../types/api";
import { ErrorBanner } from "./ui";

export function Matches({ rows }: { rows: ResearchMatch[] }) {
  return (
    <div className="space-y-2 text-xs text-slate-300">
      {rows.map(row => (
        <div key={row.record_id} className="rounded-lg border border-[#284034] bg-[#0e1713] p-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-emerald-200">
              Synthetic · {row.category.replaceAll("_", " ")}
              {row.source_filename ? ` · ${row.source_filename}` : ""}
            </span>
            <span className="font-mono text-slate-400">{row.record_id} · cosine {row.similarity.toFixed(3)}</span>
          </div>
          {row.methods.map(item => <p key={item}>{item}</p>)}
        </div>
      ))}
      {rows.length > 0 && <p>Cosine measures text similarity. It does not measure prediction confidence.</p>}
    </div>
  );
}

function Reasons({ title, rows }: { title: string; rows: string[] }) {
  if (!rows.length) return null;
  return (
    <section className="space-y-1">
      <h4 className="font-medium text-emerald-200">{title}</h4>
      {rows.map((item, i) => <p key={i}>{item}</p>)}
    </section>
  );
}

export function ResearchPanel({ payload }: { payload: ResearchRequest }) {
  // A new observation must never inherit advice or in-flight requests from the last one.
  return <Review key={JSON.stringify(payload)} payload={payload} />;
}

function Review({ payload }: { payload: ResearchRequest }) {
  const [advice, setAdvice] = useState<ResearchAdvice>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  async function run() {
    const controller = new AbortController();
    active.current = controller;
    setError("");
    setBusy(true);
    setAdvice(undefined);
    try {
      setAdvice(await apiClient.recommend(payload, controller.signal));
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "Review unavailable");
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="mt-4 min-w-0 space-y-3 rounded-xl border border-[#315444] bg-[#0c1812] p-4 text-sm leading-relaxed text-slate-200 [overflow-wrap:anywhere]" aria-busy={busy}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="flex items-center gap-2 font-semibold text-emerald-200">
          <FlaskConical size={17} /> AI Research Assistant
        </h3>
        <button type="button" className="flex items-center gap-2 rounded-lg bg-emerald-300 px-3 py-2 text-xs font-semibold text-emerald-950 hover:bg-emerald-200 disabled:opacity-60"
                onClick={run} disabled={busy}>
          <ClipboardList size={15} />{busy ? "Reviewing evidence…" : advice ? "Review again" : "Generate recommendations"}
        </button>
      </div>
      {error && <ErrorBanner message={error} onRetry={run} />}
      {advice && (
        <div className="space-y-3" aria-live="polite">
          <div className="flex flex-wrap items-center gap-2 border-t border-[#254435] pt-3 text-xs">
            <span className="rounded bg-[#22392e] px-2 py-1 font-medium capitalize">{advice.verification_priority} priority</span>
            {advice.expert_review_required && <span className="text-amber-200">Expert review required</span>}
            {advice.abstained && <span className="text-amber-200">Interpretation withheld</span>}
            <span className="text-slate-400">{advice.observation_assessment}</span>
          </div>
          <p>{advice.scientific_interpretation}</p>
          <ol className="space-y-2">
            {advice.recommended_actions.map((action, i) => (
              <li className="flex gap-3" key={action}><span className="shrink-0 font-mono text-emerald-300">{String(i + 1).padStart(2, "0")}</span>{action}</li>
            ))}
          </ol>
          <p className="text-xs text-slate-400">{advice.provenance.verified && advice.retrieved_examples.length
            ? "Scientific recommendation examples generated using Adaption AI."
            : "Rule guidance · " + (advice.fallback_reason ?? advice.provenance.status)}</p>
          {advice.retrieved_examples.length>0 && <div className="flex flex-wrap gap-2">
            {advice.retrieved_examples.map(h=><span className="rounded bg-[#20382f] px-2 py-1 font-mono text-xs text-emerald-100" key={h.record_id}>
              {h.record_id}{h.source_filename ? ` · ${h.source_filename}` : ""} · cosine {h.similarity.toFixed(3)}
            </span>)}
          </div>}
          <details className="group border-t border-[#254435] pt-3 text-xs text-slate-300">
            <summary className="cursor-pointer font-semibold text-emerald-200">Why this recommendation?</summary>
            <div className="my-3 grid gap-4 md:grid-cols-2">
              <Reasons title="Supporting evidence" rows={advice.supporting_evidence} />
              <Reasons title="Sources of uncertainty" rows={advice.uncertainty_factors} />
              <Reasons title="Missing evidence" rows={advice.missing_evidence} />
              <Reasons title="Possible sampling bias" rows={advice.possible_sampling_bias} />
              <Reasons title="Scientific limits" rows={advice.limitations} />
            </div>
            <Matches rows={advice.retrieved_examples} />
            {advice.provenance.sha256 && <p className="mt-2 font-mono text-slate-400">{advice.provenance.source_filename} · SHA-256 {advice.provenance.sha256}</p>}
          </details>
        </div>
      )}
    </section>
  );
}
