import React, { useEffect, useId, useMemo, useState } from "react";
import { FileAudio, FileImage, FileVideo, Sparkles, Trash2, UploadCloud } from "lucide-react";
import type { SampleMediaItem } from "../types/api";
import { apiClient } from "../services/apiClient";
import { appConfig } from "../config/appConfig";

interface UploadDropzoneProps {
  modality: "image" | "video" | "audio";
  file: File | null;
  onFileChange: (file: File | null) => void;
  accept: string;
  title: string;
  hint: string;
  maxSizeMb?: number;
  disabled?: boolean;
}

export function UploadDropzone({
  modality,
  file,
  onFileChange,
  accept,
  title,
  hint,
  maxSizeMb = 100,
  disabled = false,
}: UploadDropzoneProps) {
  const inputId = useId();
  const [dragging, setDragging] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [samples, setSamples] = useState<SampleMediaItem[]>([]);
  const [showSamples, setShowSamples] = useState(false);
  const [loadingSample, setLoadingSample] = useState<string | null>(null);

  const previewUrl = useMemo(() => {
    if (!file) return null;
    if (modality === "image" || modality === "video" || modality === "audio") {
      return URL.createObjectURL(file);
    }
    return null;
  }, [file, modality]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    if (!appConfig.features.enableSampleMediaPicker || !showSamples || samples.length > 0) return;
    apiClient
      .listSampleMedia()
      .then((res) => setSamples(res.items.filter((i) => i.modality === modality)))
      .catch(() => setSamples([]));
  }, [showSamples, modality, samples.length]);

  const validateAndAccept = (candidate: File | null) => {
    setValidationError(null);
    if (!candidate) {
      onFileChange(null);
      return;
    }
    const allowedExts = accept
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter((s) => s.startsWith("."));
    const ext = candidate.name.includes(".")
      ? `.${candidate.name.split(".").pop()?.toLowerCase()}`
      : "";
    if (allowedExts.length > 0 && !allowedExts.includes(ext)) {
      setValidationError(`Unsupported format '${ext || "unknown"}'. Allowed: ${allowedExts.join(", ")}`);
      return;
    }
    if (candidate.size <= 0) {
      setValidationError("Selected file is empty (0 bytes).");
      return;
    }
    if (candidate.size > maxSizeMb * 1024 * 1024) {
      setValidationError(`File exceeds ${maxSizeMb} MB limit.`);
      return;
    }
    onFileChange(candidate);
  };

  const handleSamplePick = async (item: SampleMediaItem) => {
    setLoadingSample(item.relative_path);
    setValidationError(null);
    try {
      const f = await apiClient.fetchSampleAsFile(item);
      validateAndAccept(f);
      setShowSamples(false);
    } catch (err) {
      setValidationError(err instanceof Error ? err.message : "Failed to load sample media.");
    } finally {
      setLoadingSample(null);
    }
  };

  const ModalityIcon =
    modality === "image" ? FileImage : modality === "video" ? FileVideo : FileAudio;

  return (
    <div className="space-y-2">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (disabled) return;
          const dropped = e.dataTransfer.files?.[0] || null;
          validateAndAccept(dropped);
        }}
        className={`rounded-xl border border-dashed p-4 transition-colors ${
          dragging
            ? "border-emerald-400 bg-emerald-950/35"
            : "border-[#2a4036] bg-[#0e1713] hover:border-emerald-500/50"
        } ${disabled ? "opacity-60" : ""}`}
      >
        <input
          id={inputId}
          type="file"
          accept={accept}
          disabled={disabled}
          className="hidden"
          onChange={(e) => {
            const chosen = e.target.files?.[0] || null;
            validateAndAccept(chosen);
            e.target.value = "";
          }}
        />

        {!file ? (
          <div className="flex flex-col items-center py-3 text-center">
            <ModalityIcon className="h-6 w-6 text-emerald-400/90" />
            <p className="mt-2 text-xs font-semibold text-slate-200">{title}</p>
            <p className="mt-0.5 text-[11px] text-slate-400">{hint}</p>
            <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
              <label
                htmlFor={inputId}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-950/50 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-900/60"
              >
                <UploadCloud className="h-3.5 w-3.5" /> Choose file
              </label>
              {appConfig.features.enableSampleMediaPicker && (
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => setShowSamples((s) => !s)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#2a4036] bg-[#15221c] px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-[#1b2c24]"
                >
                  <Sparkles className="h-3.5 w-3.5 text-amber-300" />
                  {showSamples ? "Hide Samples" : "Use Licensed Sample"}
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                <ModalityIcon className="h-4 w-4 shrink-0 text-emerald-400" />
                <div className="min-w-0">
                  <p className="truncate text-xs font-semibold text-slate-100">{file.name}</p>
                  <p className="text-[11px] text-slate-400">
                    {(file.size / 1024).toFixed(1)} KB
                  </p>
                </div>
              </div>
              <button
                type="button"
                disabled={disabled}
                onClick={() => validateAndAccept(null)}
                className="inline-flex items-center gap-1 rounded-lg border border-red-500/30 bg-red-950/30 px-2.5 py-1 text-[11px] font-medium text-red-200 hover:bg-red-900/40"
              >
                <Trash2 className="h-3 w-3" /> Remove
              </button>
            </div>
            {modality === "image" && previewUrl && (
              <img
                src={previewUrl}
                alt={file.name}
                className="max-h-48 w-full rounded-lg border border-[#24362e] bg-black/40 object-contain"
              />
            )}
            {modality === "video" && previewUrl && (
              <video
                src={previewUrl}
                controls
                className="max-h-48 w-full rounded-lg border border-[#24362e] bg-black"
              />
            )}
            {modality === "audio" && previewUrl && (
              <audio src={previewUrl} controls className="h-9 w-full" />
            )}
          </div>
        )}
      </div>

      {showSamples && !file && (
        <div className="rounded-xl border border-[#24362e] bg-[#0d1511] p-2.5">
          <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-400">
            <span>Local Licensed Demonstration Assets (`sample_inputs/`)</span>
            <span className="rounded bg-amber-950/60 px-1.5 py-0.5 text-[10px] text-amber-300">
              Demo Only
            </span>
          </div>
          {samples.length === 0 ? (
            <p className="text-xs text-slate-500">No {modality} samples found locally.</p>
          ) : (
            <div className="grid max-h-36 grid-cols-1 gap-1 overflow-y-auto sm:grid-cols-2">
              {samples.map((s) => (
                <button
                  key={s.relative_path}
                  type="button"
                  disabled={loadingSample === s.relative_path}
                  onClick={() => handleSamplePick(s)}
                  className="flex items-center justify-between rounded-lg border border-[#24362e] bg-[#14201a] px-2.5 py-1.5 text-left text-xs text-slate-200 hover:border-emerald-500/40 hover:bg-[#192821]"
                >
                  <span className="truncate">{s.name}</span>
                  <span className="ml-2 shrink-0 text-[10px] text-slate-400">
                    {loadingSample === s.relative_path ? "Loading..." : `${(s.size_bytes / 1024).toFixed(0)} KB`}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {validationError && (
        <p className="text-xs text-red-300">{validationError}</p>
      )}
    </div>
  );
}
