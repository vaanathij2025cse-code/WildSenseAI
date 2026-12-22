import { ResearchExplorer } from "../components/ResearchExplorer";
import { useEffect, useState } from "react";
import { BookOpenCheck, CheckCircle2, FileCode2, FlaskConical, RefreshCw, ShieldAlert } from "lucide-react";
import { Card, EmptyState, ErrorBanner, MetricCard, SectionHeader } from "../components/ui";
import { apiClient } from "../services/apiClient";
import type {
  AdaptionEvaluationResponse,
  AdaptionStatusResponse,
  ReasoningEvaluatorMetrics,
  ResearchStatusResponse,
  ResearchQuality,
} from "../types/api";

function fmtRate(val?: number | null): string {
  if (val === undefined || val === null) return "not evaluated";
  return `${Math.round(val * 1000) / 10}%`;
}

function MetricsColumn({ title, metrics }: { title: string; metrics: ReasoningEvaluatorMetrics }) {
  return (
    <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-4 space-y-2.5 text-xs">
      <div className="flex items-center justify-between">
        <span className="font-semibold text-slate-100">{title}</span>
        <span
          className={`rounded px-2 py-0.5 text-[10px] font-medium uppercase ${
            metrics.status === "evaluated"
              ? "bg-emerald-950/60 text-emerald-300"
              : "bg-amber-950/60 text-amber-200"
          }`}
        >
          {metrics.status.replace(/_/g, " ")} (N={metrics.denominator})
        </span>
      </div>
      {metrics.reason && <p className="text-[11px] text-amber-200/90">{metrics.reason}</p>}
      {metrics.status === "evaluated" && (
        <dl className="grid grid-cols-1 gap-1.5 pt-1">
          {[
            ["Structured output validity", metrics.structured_output_validity_rate],
            ["Category consistency", metrics.category_consistency_rate],
            ["Evidence grounding", metrics.evidence_grounding_rate],
            ["Unsupported claim rate", metrics.unsupported_claim_rate],
            ["Contradiction handling", metrics.contradiction_handling_rate],
            ["Uncertainty completeness", metrics.uncertainty_completeness_rate],
            ["Investigation relevance", metrics.investigation_relevance_rate],
            ["Retrieval coverage", metrics.retrieval_coverage_rate],
            ["Duplicate rate", metrics.duplicate_rate],
          ].map(([label, val]) => (
            <div key={String(label)} className="flex justify-between border-t border-[#1e2e27] pt-1">
              <dt className="text-slate-400">{label}</dt>
              <dd className="font-mono text-slate-200">{fmtRate(val as number | null | undefined)}</dd>
            </div>
          ))}
        </dl>
      )}
    </div>
  );
}

import { Science } from "../components/FieldOverview";
export function ResearchLabPage() {
  const [research, setResearch] = useState<ResearchStatusResponse | null>(null);
  const [adaption, setAdaption] = useState<AdaptionStatusResponse | null>(null);
  const [evaluation, setEvaluation] = useState<AdaptionEvaluationResponse | null>(null);
  const [quality, setQuality] = useState<ResearchQuality>();
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setBusy(true);
    setError(null);
    try {
      const [resSt, adpSt, evalRes, dataset] = await Promise.all([
        apiClient.fetchResearchStatus(),
        apiClient.fetchAdaptionStatus(),
        apiClient.fetchResearchEvaluation(),
        apiClient.researchQuality(),
      ]);
      setResearch(resSt);
      setQuality(dataset);
      setAdaption(adpSt);
      setEvaluation(evalRes);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load Research Lab status.");
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  if (!research || !adaption || !quality) {
    return error ? (
      <ErrorBanner message={error} onRetry={() => void load()} />
    ) : (
      <p role="status" className="text-xs text-slate-400">
        Loading Adaption Research Lab…
      </p>
    );
  }

  return (
    <div className="space-y-6" aria-busy={busy}>
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}

      <Science challenge={evaluation?.research_challenge}/>
      <ResearchExplorer
        key={research.research_dataset.status + research.research_dataset.sha256}
        provenance={research.research_dataset} quality={quality}
        report={evaluation?.research_challenge} refresh={load} busy={busy}
      />
      <details className="space-y-4">
        <summary className="cursor-pointer text-sm text-slate-400">Phase 4 development corpus and earlier evaluation</summary>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Adaption State"
          value={adaption.integration_state.replace(/_/g, " ")}
          icon={FlaskConical}
          tone={adaption.integration_state === "integration_verified" ? "sage" : "amber"}
          subtext={
            adaption.credentials_configured
              ? "API credentials configured (approval required)"
              : "ADAPTION_API_KEY not configured"
          }
        />
        <MetricCard
          label="Dev Reasoning Records"
          value={adaption.original_record_count}
          icon={FileCode2}
          subtext={`${adaption.real_record_count} real · ${adaption.synthetic_record_count} synthetic`}
        />
        <MetricCard
          label="Adapted Output Records"
          value={adaption.adapted_record_count}
          icon={CheckCircle2}
          tone={adaption.adapted_record_count > 0 ? "sage" : "default"}
          subtext={
            adaption.artifact_sha256
              ? `SHA-256 ${adaption.artifact_sha256.slice(0, 12)}…`
              : "Awaiting real Adaption artifact"
          }
        />
        <MetricCard
          label="Eval Set (Isolated)"
          value={adaption.eval_record_count}
          icon={BookOpenCheck}
          subtext={
            evaluation?.leakage_verified
              ? "Zero leakage verified (test set untouched)"
              : "Isolated evaluation corpus"
          }
        />
      </div>

      <Card>
        <SectionHeader
          title="Adaption AI Integration & Credit Safety"
          subtitle={`Endpoint: ${adaption.api_base_url} · Copilot mode: ${research.active_reasoning_source.replace(/_/g, " ")}`}
          right={
            <button
              type="button"
              disabled={busy}
              onClick={() => void load()}
              className="rounded-lg border border-[#365446] px-3 py-1.5 text-xs font-medium text-emerald-100 hover:bg-emerald-900/40 disabled:opacity-40"
            >
              <RefreshCw className="mr-1.5 inline h-3 w-3" />
              Refresh
            </button>
          }
        />

        <div className="mt-4 grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3">
            <div className="text-slate-400">Dataset ID</div>
            <div className="mt-1 font-mono text-slate-100">
              {adaption.adaption_dataset_id ?? "not uploaded"}
            </div>
          </div>
          <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3">
            <div className="text-slate-400">Run ID & Operation</div>
            <div className="mt-1 font-mono text-slate-100">
              {adaption.adaption_run_id
                ? `${adaption.adaption_run_id} (${adaption.actual_operation ?? "adapt"})`
                : adaption.actual_operation ?? "not executed"}
            </div>
          </div>
          <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3">
            <div className="text-slate-400">Job Processing Status</div>
            <div className="mt-1 font-mono text-amber-200">
              {adaption.job_status ?? "awaiting_real_adaption_execution"}
            </div>
          </div>
          <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3">
            <div className="text-slate-400">Credits (Estimated / Consumed)</div>
            <div className="mt-1 font-mono text-slate-100">
              {adaption.estimated_credits ?? "unavailable"} /{" "}
              {adaption.actual_credits_consumed ?? "unavailable"}
            </div>
          </div>
        </div>

        {adaption.notes.length > 0 && (
          <ul className="mt-3 space-y-1 text-xs text-amber-200/90">
            {adaption.notes.map((n, i) => (
              <li key={i} className="flex items-start gap-1.5">
                <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{n}</span>
              </li>
            ))}
          </ul>
        )}

        <div className="mt-4 rounded-lg border border-[#24362e] bg-[#0e1713] p-3 text-xs">
          <div className="font-semibold text-slate-200">
            Manual Dashboard / CLI Approval Workflow (Upload File: {adaption.adaption_upload_path ?? "not generated"})
          </div>
          <ol className="mt-1.5 space-y-1 text-slate-400">
            {adaption.manual_dashboard_instructions.map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ol>
        </div>
      </Card>

      {evaluation && (
        <Card>
          <SectionHeader
            title="Before-and-After Scientific Reasoning Evaluation"
            subtitle={`Isolated eval set: ${evaluation.eval_dataset_path ?? "missing"} (N=${evaluation.eval_denominator}) · Leakage verified: ${evaluation.leakage_verified ? "yes" : "no"}`}
          />
          <div className="mt-4 grid gap-4 md:grid-cols-2">
            <MetricsColumn title="Baseline (Local Grounded Copilot)" metrics={evaluation.baseline_metrics} />
            <MetricsColumn
              title="Adaption-Enhanced Retrieval"
              metrics={evaluation.adaption_enhanced_metrics}
            />
          </div>
        </Card>
      )}

      <Card>
        <SectionHeader
          title="Sample Scientific Reasoning Corpus Records"
          subtitle="Demonstrates grounded BioNovel context-to-explanation structure (test split strictly excluded)"
        />
        {research.sample_examples.length === 0 ? (
          <div className="mt-3">
            <EmptyState
              icon={FlaskConical}
              title="No reasoning records prepared"
              description="Run scripts/prepare_adaption_dataset.py --legacy-dev to build and validate the development and evaluation reasoning sets."
            />
          </div>
        ) : (
          <div className="mt-3 grid gap-3 md:grid-cols-2">
            {research.sample_examples.map((ex) => (
              <div
                key={ex.record_id}
                className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3 text-xs space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-emerald-300">{ex.record_id}</span>
                  <span className="rounded bg-[#1a2c24] px-2 py-0.5 text-[10px] text-slate-300">
                    {ex.decision_category.replace(/_/g, " ")} · {ex.synthetic_status.replace(/_/g, " ")}
                  </span>
                </div>
                <p className="text-slate-300">{ex.evidence_summary}</p>
                <p className="text-[11px] text-slate-400">
                  <strong className="text-slate-300">Next step:</strong> {ex.recommended_investigation}
                </p>
              </div>
            ))}
          </div>
        )}
      </Card>

      <Card>
        <SectionHeader title="Known Scientific & Platform Limitations" />
        <ul className="mt-2 space-y-1 text-xs text-slate-400">
          {research.known_limitations.map((lim, i) => (
            <li key={i}>• {lim}</li>
          ))}
        </ul>
      </Card>
      </details>
    </div>
  );
}
