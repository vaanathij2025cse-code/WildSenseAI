import React from "react";
import { AlertCircle, CheckCircle2, HelpCircle, Loader2, ShieldAlert, XCircle } from "lucide-react";

export function Card({
  children,
  className = "",
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`rounded-xl border border-[#24362e] bg-[#111c17] p-4 shadow-sm ${className}`}
    >
      {children}
    </div>
  );
}

export function SectionHeader({
  title,
  subtitle,
  right,
}: {
  title: string;
  subtitle?: string;
  right?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div>
        <h2 className="text-base font-semibold tracking-tight text-slate-100">{title}</h2>
        {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
      </div>
      {right && <div className="flex items-center gap-2">{right}</div>}
    </div>
  );
}

export function MetricCard({
  label,
  value,
  subtext,
  icon: Icon,
  tone = "default",
}: {
  label: string;
  value: string | number;
  subtext?: string;
  icon?: React.ComponentType<{ className?: string }>;
  tone?: "default" | "sage" | "amber" | "red";
}) {
  const toneBorder =
    tone === "red"
      ? "border-red-500/30"
      : tone === "amber"
        ? "border-amber-500/30"
        : tone === "sage"
          ? "border-emerald-500/30"
          : "border-[#24362e]";
  const iconColor =
    tone === "red"
      ? "text-red-400"
      : tone === "amber"
        ? "text-amber-400"
        : tone === "sage"
          ? "text-emerald-400"
          : "text-slate-400";

  return (
    <div className={`rounded-xl border ${toneBorder} bg-[#111c17] p-4`}>
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">{label}</span>
        {Icon && <Icon className={`h-4 w-4 ${iconColor}`} />}
      </div>
      <div className="mt-2 text-2xl font-semibold tabular-nums text-slate-50">{value}</div>
      {subtext && <p className="mt-1 text-xs text-slate-400">{subtext}</p>}
    </div>
  );
}

export function ModelStatusPill({
  name,
  available,
  detail,
}: {
  name: string;
  available: boolean;
  detail?: string;
}) {
  return (
    <span
      title={detail}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
        available
          ? "border-emerald-500/35 bg-emerald-950/50 text-emerald-300"
          : "border-amber-500/35 bg-amber-950/40 text-amber-300"
      }`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${available ? "bg-emerald-400" : "bg-amber-400"}`}
      />
      {name}
    </span>
  );
}

export function ConfidenceBar({ value, label }: { value: number; label?: string }) {
  const clamped = Math.max(0, Math.min(1, value));
  const pct = Math.round(clamped * 100);
  const barColor =
    clamped >= 0.75 ? "bg-emerald-500" : clamped >= 0.45 ? "bg-emerald-400/80" : "bg-amber-400";

  return (
    <div className="w-full min-w-[90px]">
      <div className="flex items-center justify-between text-[11px] tabular-nums text-slate-300">
        <span>{label ?? "Confidence"}</span>
        <span className="font-medium">{pct}%</span>
      </div>
      <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#1a2b23]">
        <div className={`h-full rounded-full ${barColor}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

export function TaxonomicRankBadge({ rank }: { rank?: string | null }) {
  const norm = (rank || "coarse").toLowerCase();
  const style =
    norm === "species" || norm === "subspecies"
      ? "border-emerald-500/35 bg-emerald-950/50 text-emerald-300"
      : norm === "genus" || norm === "family" || norm === "order" || norm === "class"
        ? "border-amber-500/35 bg-amber-950/40 text-amber-200"
        : "border-slate-600/50 bg-slate-800/60 text-slate-300";
  return (
    <span className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide ${style}`}>
      {norm}
    </span>
  );
}

export function EvidenceRelationshipBadge({ relationship }: { relationship: string }) {
  const norm = relationship.toLowerCase();
  const cls =
    norm === "corroborating"
      ? "border-emerald-500/40 bg-emerald-950/50 text-emerald-300"
      : norm === "compatible" || norm === "co_occurring"
        ? "border-teal-500/35 bg-teal-950/40 text-teal-200"
        : norm === "conflicting"
          ? "border-red-500/40 bg-red-950/50 text-red-200"
          : "border-slate-600/50 bg-slate-800/50 text-slate-300";
  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${cls}`}>
      {relationship.replace(/_/g, " ")}
    </span>
  );
}

export function SeverityBadge({ severity }: { severity: string }) {
  const norm = severity.toLowerCase();
  const cls =
    norm === "high"
      ? "border-red-500/50 bg-red-950/60 text-red-200"
      : norm === "medium"
        ? "border-amber-500/45 bg-amber-950/50 text-amber-200"
        : norm === "low"
          ? "border-emerald-500/35 bg-emerald-950/40 text-emerald-200"
          : "border-slate-600/50 bg-slate-800/60 text-slate-300";
  return (
    <span className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-semibold uppercase ${cls}`}>
      {norm === "high" && <ShieldAlert className="h-3 w-3" />}
      {norm}
    </span>
  );
}

export function VerificationBadge({ status }: { status: string }) {
  const norm = status.toLowerCase();
  if (norm === "confirmed") {
    return (
      <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/40 bg-emerald-950/50 px-2 py-0.5 text-xs font-medium text-emerald-300">
        <CheckCircle2 className="h-3 w-3" /> Confirmed
      </span>
    );
  }
  if (norm === "rejected") {
    return (
      <span className="inline-flex items-center gap-1 rounded-md border border-red-500/40 bg-red-950/50 px-2 py-0.5 text-xs font-medium text-red-300">
        <XCircle className="h-3 w-3" /> Rejected
      </span>
    );
  }
  if (norm === "uncertain") {
    return (
      <span className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-950/40 px-2 py-0.5 text-xs font-medium text-amber-200">
        <HelpCircle className="h-3 w-3" /> Uncertain
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-md border border-slate-600/50 bg-slate-800/50 px-2 py-0.5 text-xs font-medium text-slate-300">
      Unverified
    </span>
  );
}

export function IndeterminateProgress({
  label,
  elapsedSec,
}: {
  label: string;
  elapsedSec?: number;
}) {
  return (
    <div className="flex items-center gap-3 rounded-xl border border-emerald-500/30 bg-[#13221b] px-4 py-3 text-sm text-emerald-100">
      <Loader2 className="h-4 w-4 animate-spin text-emerald-400" />
      <div className="min-w-0 flex-1">
        <p className="font-medium">{label}</p>
        {elapsedSec !== undefined && (
          <p className="text-xs tabular-nums text-emerald-300/80">
            Elapsed: {elapsedSec.toFixed(1)}s (CPU execution; progress is indeterminate)
          </p>
        )}
      </div>
    </div>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[#2b4238] bg-[#0e1713] px-6 py-10 text-center">
      <div className="flex h-11 w-11 items-center justify-center rounded-full border border-[#24362e] bg-[#14221b] text-emerald-400">
        <Icon className="h-5 w-5" />
      </div>
      <h3 className="mt-3 text-sm font-semibold text-slate-100">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-slate-400">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  title = "Request Error",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/40 bg-red-950/35 px-4 py-3 text-xs text-red-100">
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
        <div>
          <p className="font-semibold text-red-200">{title}</p>
          <p className="mt-0.5 text-red-100/90">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="rounded-lg border border-red-400/40 bg-red-900/40 px-3 py-1.5 font-medium text-red-100 hover:bg-red-800/50"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function ConfirmDialog({
  open,
  title,
  message,
  confirmLabel = "Confirm",
  danger = false,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  danger?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs">
      <div className="w-full max-w-md rounded-xl border border-[#2b4238] bg-[#111c17] p-5 shadow-2xl">
        <h3 className="text-base font-semibold text-slate-100">{title}</h3>
        <p className="mt-2 text-xs leading-relaxed text-slate-300">{message}</p>
        <div className="mt-5 flex justify-end gap-2">
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg border border-[#24362e] bg-[#17251f] px-3.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-[#1f3129]"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold text-white ${
              danger ? "bg-red-600 hover:bg-red-500" : "bg-emerald-600 hover:bg-emerald-500"
            }`}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
