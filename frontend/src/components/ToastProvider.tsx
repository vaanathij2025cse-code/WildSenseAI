import React, { createContext, useCallback, useContext, useState } from "react";
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from "lucide-react";

export type ToastType = "success" | "info" | "warning" | "error";

interface ToastItem {
  id: string;
  type: ToastType;
  title: string;
  message?: string;
}

interface ToastContextValue {
  pushToast: (toast: Omit<ToastItem, "id">) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const dismiss = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback((toast: Omit<ToastItem, "id">) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { ...toast, id }]);
    window.setTimeout(() => dismiss(id), 5000);
  }, [dismiss]);

  return (
    <ToastContext.Provider value={{ pushToast }}>
      {children}
      <div className="fixed bottom-4 right-4 z-50 flex w-full max-w-sm flex-col gap-2 px-4 sm:px-0">
        {toasts.map((t) => {
          const styles =
            t.type === "error"
              ? "border-red-500/40 bg-[#1f1215] text-red-100"
              : t.type === "warning"
                ? "border-amber-500/40 bg-[#1e1a10] text-amber-100"
                : t.type === "success"
                  ? "border-emerald-500/40 bg-[#102119] text-emerald-100"
                  : "border-slate-600/50 bg-[#131f1a] text-slate-100";
          const Icon =
            t.type === "error"
              ? XCircle
              : t.type === "warning"
                ? AlertTriangle
                : t.type === "success"
                  ? CheckCircle2
                  : Info;
          return (
            <div
              key={t.id}
              className={`flex items-start gap-3 rounded-xl border p-3.5 shadow-xl backdrop-blur ${styles}`}
              role="status"
            >
              <Icon className="mt-0.5 h-4 w-4 shrink-0" />
              <div className="min-w-0 flex-1 text-xs">
                <p className="font-semibold text-sm">{t.title}</p>
                {t.message && <p className="mt-0.5 text-slate-300">{t.message}</p>}
              </div>
              <button
                type="button"
                onClick={() => dismiss(t.id)}
                className="rounded p-0.5 text-slate-400 hover:bg-white/10 hover:text-white"
                aria-label="Dismiss notification"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast() {
  const ctx = useContext(ToastContext);
  if (!ctx) {
    throw new Error("useToast must be used within ToastProvider");
  }
  return ctx;
}
