import { ResearchPanel } from "../components/ResearchPanel";
import React, { useState } from "react";
import { Binoculars, Columns2, HelpCircle, Play } from "lucide-react";
import { appConfig } from "../config/appConfig";
import { apiClient, resolveMediaUrl } from "../services/apiClient";
import type { ImageAnalysisResponse, WildlifeAnalysisResponse } from "../types/api";
import { useToast } from "../components/ToastProvider";
import { UploadDropzone } from "../components/UploadDropzone";
import {
  Card,
  ConfidenceBar,
  ErrorBanner,
  IndeterminateProgress,
  SectionHeader,
  TaxonomicRankBadge,
} from "../components/ui";

import { DiscoveryLab } from "../components/DiscoveryLab";
export function WildlifePage() {
  const { pushToast } = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [country, setCountry] = useState("");
  const [sensorZone, setSensorZone] = useState(appConfig.defaultSensorZone);
  const [threshold, setThreshold] = useState(0.2);
  const [topK, setTopK] = useState(5);
  const [compareYolo, setCompareYolo] = useState(true);
  const [saveResult, setSaveResult] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [wildlifeRes, setWildlifeRes] = useState<WildlifeAnalysisResponse | null>(null);
  const [yoloRes, setYoloRes] = useState<ImageAnalysisResponse | null>(null);
  const [origUrl, setOrigUrl] = useState<string | null>(null);

  const handleAnalyze = async () => {
    if (!file || loading) return;
    setLoading(true);
    setError(null);
    setWildlifeRes(null);
    setYoloRes(null);
    if (origUrl) URL.revokeObjectURL(origUrl);
    setOrigUrl(URL.createObjectURL(file));

    try {
      const wRes = await apiClient.analyzeWildlife(file, {
        confidence_threshold: threshold,
        top_k: topK,
        country: country.trim() || undefined,
        save_annotated: true,
        save_result: saveResult,
        sensor_zone: sensorZone.trim() || undefined,
      });
      setWildlifeRes(wRes);

      if (compareYolo) {
        const yRes = await apiClient.analyzeImage(file, {
          confidence_threshold: threshold,
          save_annotated: true,
        });
        setYoloRes(yRes);
      }
      pushToast({
        type: "success",
        title: "Wildlife Discovery Complete",
        message: `${wRes.total_detections} wildlife detection(s) in ${wRes.inference_latency_ms} ms.`,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "SpeciesNet analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const annotatedUrl = resolveMediaUrl(wildlifeRes?.annotated_image_path);
  const yoloAnnotatedUrl = resolveMediaUrl(yoloRes?.annotated_image_path);

  return (
    <div className="space-y-6">
      <DiscoveryLab kind="image" />
      <Card>
        <SectionHeader
          title="SpeciesNet v4 + MegaDetector v5a Wildlife Discovery"
          subtitle="Distinguishes confirmed taxonomic species from genus/family/class rollups and uncertain results"
        />
        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <UploadDropzone
            modality="image"
            file={file}
            onFileChange={setFile}
            accept=".jpg,.jpeg,.png"
            title="Upload camera trap or field wildlife photo"
            hint="Supports species outside YOLO's COCO class list (e.g., tigers, leopards, gaur, tahr)"
            disabled={loading}
          />
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="text-xs">
              <span className="text-slate-400">ISO Alpha-3 Country (optional geofence)</span>
              <input
                type="text"
                placeholder="e.g. IND, USA (leave blank for global)"
                value={country}
                onChange={(e) => setCountry(e.target.value.toUpperCase())}
                className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
              />
            </label>
            <label className="text-xs">
              <span className="text-slate-400">{appConfig.terms.zoneLabel}</span>
              <input
                type="text"
                value={sensorZone}
                onChange={(e) => setSensorZone(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
              />
            </label>
            <label className="text-xs">
              <span className="text-slate-400">Min Confidence ({threshold.toFixed(2)})</span>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="mt-2.5 w-full accent-emerald-500"
              />
            </label>
            <label className="text-xs">
              <span className="text-slate-400">Top-K Candidate Species</span>
              <input
                type="number"
                min={1}
                max={15}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
              />
            </label>
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={compareYolo}
                onChange={(e) => setCompareYolo(e.target.checked)}
                className="accent-emerald-500"
              />
              Compare alongside YOLO11n COCO
            </label>
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={saveResult}
                onChange={(e) => setSaveResult(e.target.checked)}
                className="accent-emerald-500"
              />
              Save detections & candidates
            </label>
          </div>
        </div>
        <div className="mt-4">
          <button
            type="button"
            disabled={!file || loading}
            onClick={handleAnalyze}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            <Play className="h-4 w-4" /> Identify Wildlife
          </button>
        </div>
        {loading && (
          <div className="mt-4">
            <IndeterminateProgress label="Running local SpeciesNet worker (CPU)..." />
          </div>
        )}
        {error && (
          <div className="mt-4">
            <ErrorBanner message={error} onRetry={handleAnalyze} />
          </div>
        )}
      </Card>

      {wildlifeRes && (
        <div className="space-y-6">
          <ResearchPanel payload={{ analysis: {
            source: wildlifeRes.source, vision_detections: wildlifeRes.detections,
            wildlife_detections: wildlifeRes.wildlife_detections,
          } }} />
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {origUrl && (
              <Card>
                <SectionHeader title="Original Uploaded Image" subtitle={wildlifeRes.source} />
                <img
                  src={origUrl}
                  alt="Original wildlife upload"
                  className="mt-3 max-h-80 w-full rounded-lg border border-[#24362e] bg-black object-contain"
                />
              </Card>
            )}
            {annotatedUrl && (
              <Card>
                <SectionHeader
                  title="MegaDetector + SpeciesNet Output"
                  subtitle={`Latency: ${wildlifeRes.inference_latency_ms} ms • Model: ${wildlifeRes.model_status.model_version ?? "v4"}`}
                />
                <img
                  src={annotatedUrl}
                  alt="SpeciesNet annotated output"
                  className="mt-3 max-h-80 w-full rounded-lg border border-[#24362e] bg-black object-contain"
                />
              </Card>
            )}
          </div>

          <Card>
            <SectionHeader
              title="Taxonomic Detections & Top-K Candidates"
              subtitle="Family, order, class, and coarse predictions are explicitly marked non-species"
            />
            {wildlifeRes.wildlife_detections.length === 0 ? (
              <p className="mt-3 text-xs text-slate-400">No wildlife detections found above threshold.</p>
            ) : (
              <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
                {wildlifeRes.wildlife_detections.map((d) => (
                  <div
                    key={d.detection_index}
                    className="rounded-xl border border-[#24362e] bg-[#0e1713] p-4 space-y-3"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div>
                        <div className="flex items-center gap-2">
                          <Binoculars className="h-4 w-4 text-emerald-400" />
                          <span className="text-sm font-semibold text-slate-100">
                            {d.common_name || d.classification_label}
                          </span>
                          <TaxonomicRankBadge rank={d.taxon_rank} />
                        </div>
                        {d.scientific_name && (
                          <p className="mt-0.5 text-xs italic text-emerald-300/90">
                            {d.scientific_name}
                          </p>
                        )}
                      </div>
                      {d.is_uncertain_or_unknown && (
                        <span className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-950/40 px-2 py-0.5 text-[11px] text-amber-200">
                          <HelpCircle className="h-3 w-3" /> Uncertain / Non-Species
                        </span>
                      )}
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      <ConfidenceBar label={`Detector (${d.detector_category})`} value={d.detector_confidence} />
                      <ConfidenceBar
                        label="Classifier"
                        value={d.classification_confidence ?? d.detector_confidence}
                      />
                    </div>

                    {d.top_k_candidates.length > 0 && (
                      <div className="border-t border-[#1e2d26] pt-2">
                        <p className="mb-1 text-[11px] font-medium uppercase text-slate-400">
                          Top-K Candidates
                        </p>
                        <div className="space-y-1">
                          {d.top_k_candidates.map((c, idx) => (
                            <div key={idx} className="flex items-center justify-between text-xs">
                              <span className="truncate text-slate-300">
                                {c.common_name || c.label}{" "}
                                {c.scientific_name && (
                                  <span className="italic text-slate-400">({c.scientific_name})</span>
                                )}
                              </span>
                              <div className="ml-2 flex items-center gap-1.5 shrink-0">
                                <TaxonomicRankBadge rank={c.taxon_rank} />
                                <span className="tabular-nums text-emerald-300">
                                  {Math.round(c.confidence * 100)}%
                                </span>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </Card>

          {yoloRes && (
            <Card>
              <SectionHeader
                title="YOLO11n COCO Comparison"
                subtitle="Side-by-side comparison showing coarse COCO classes vs SpeciesNet taxonomic recovery"
                right={<Columns2 className="h-4 w-4 text-emerald-400" />}
              />
              <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
                <div>
                  <p className="mb-2 text-xs font-medium text-slate-300">
                    YOLO11n Objects ({yoloRes.total_count}):{" "}
                    {Object.entries(yoloRes.counts_by_label)
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(", ") || "None detected (outside 80 COCO classes)"}
                  </p>
                  {yoloAnnotatedUrl && (
                    <img
                      src={yoloAnnotatedUrl}
                      alt="YOLO comparison"
                      className="max-h-64 w-full rounded-lg border border-[#24362e] bg-black object-contain"
                    />
                  )}
                </div>
                <div className="space-y-2 text-xs text-slate-300">
                  <p className="font-semibold text-slate-100">Model Provenance</p>
                  <pre className="max-h-56 overflow-auto rounded-lg border border-[#24362e] bg-[#09110e] p-3 text-[11px] text-slate-300">
                    {JSON.stringify(wildlifeRes.model_provenance, null, 2)}
                  </pre>
                </div>
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}
