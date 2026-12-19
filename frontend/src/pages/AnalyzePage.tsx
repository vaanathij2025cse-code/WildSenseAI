import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Play, RotateCcw, StopCircle, Zap } from "lucide-react";
import { appConfig, type AnalysisMode } from "../config/appConfig";
import {
  ApiError,
  orchestrateMultimodalAnalysis,
  resolveMediaUrl,
  type OrchestratedAnalysisResult,
} from "../services/apiClient";
import { useToast } from "../components/ToastProvider";
import { UploadDropzone } from "../components/UploadDropzone";
import {
  Card,
  ConfidenceBar,
  ErrorBanner,
  EvidenceRelationshipBadge,
  IndeterminateProgress,
  SectionHeader,
  TaxonomicRankBadge,
} from "../components/ui";

const MODE_DESCRIPTIONS: Record<
  AnalysisMode,
  { title: string; subtitle: string; badge: string }
> = {
  fast: {
    title: "Fast Mode",
    subtitle: "YOLO11n visual detection + YAMNet (AudioSet 521) + Multimodal Fusion",
    badge: "Low Latency CPU",
  },
  wildlife_discovery: {
    title: "Wildlife Discovery Mode",
    subtitle: "MegaDetector v5a + SpeciesNet taxonomy + BirdNET V2.4 (48 kHz) + Fusion",
    badge: "Taxonomic Focus",
  },
  deep_analysis: {
    title: "Deep Analysis Mode",
    subtitle: "YOLO11n + SpeciesNet + Combined Audio (YAMNet + BirdNET) + Similarity/Anomaly + Fusion",
    badge: "Full Multimodal Stack",
  },
};

export function AnalyzePage() {
  const { pushToast } = useToast();
  const [mode, setMode] = useState<AnalysisMode>(appConfig.defaultAnalysisMode);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);

  const [sensorId, setSensorId] = useState("node-01");
  const [sensorZone, setSensorZone] = useState(appConfig.defaultSensorZone);
  const [captureTimestamp, setCaptureTimestamp] = useState("");
  const [latitude, setLatitude] = useState("");
  const [longitude, setLongitude] = useState("");
  const [sharedSessionConfirmed, setSharedSessionConfirmed] = useState(false);
  const [confidenceThreshold, setConfidenceThreshold] = useState(
    appConfig.defaultConfidenceThreshold
  );
  const [saveResults, setSaveResults] = useState(true);

  const [running, setRunning] = useState(false);
  const [stageText, setStageText] = useState("");
  const [elapsedSec, setElapsedSec] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<OrchestratedAnalysisResult | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!running) return;
    const t0 = performance.now();
    const id = window.setInterval(() => {
      setElapsedSec((performance.now() - t0) / 1000);
    }, 100);
    return () => window.clearInterval(id);
  }, [running]);

  const handleRun = async () => {
    if (running) return;
    if (!imageFile && !videoFile && !audioFile) {
      setError("Upload at least one image, video, or audio file before running analysis.");
      return;
    }
    if ((latitude.trim() !== "") !== (longitude.trim() !== "")) {
      setError("Both latitude and longitude must be provided together.");
      return;
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setRunning(true);
    setError(null);
    setResult(null);
    setElapsedSec(0);
    setStageText("Initializing frontend orchestration...");

    try {
      const capIso = captureTimestamp
        ? new Date(captureTimestamp).toISOString()
        : undefined;
      const res = await orchestrateMultimodalAnalysis(
        {
          mode,
          image: imageFile,
          video: videoFile,
          audio: audioFile,
          confidenceThreshold,
          saveResults,
          context: {
            sensor_id: sensorId.trim() || undefined,
            sensor_zone: sensorZone.trim() || undefined,
            capture_timestamp: capIso,
            recording_start_timestamp: audioFile || videoFile ? capIso : undefined,
            latitude: latitude.trim() ? Number(latitude) : undefined,
            longitude: longitude.trim() ? Number(longitude) : undefined,
            user_confirmed_shared_session: sharedSessionConfirmed,
          },
          onStage: setStageText,
        },
        controller.signal
      );
      setResult(res);
      pushToast({
        type: "success",
        title: "Analysis Complete",
        message: `Completed ${res.stagesRun.length} stage(s) in ${(res.elapsedMs / 1000).toFixed(2)}s.${
          res.persistence ? ` Saved ${res.persistence.savedCount} observation(s).` : ""
        }`,
      });
    } catch (err) {
      if (err instanceof ApiError && err.isAborted && !err.isTimeout) {
        setError(err.message);
        pushToast({ type: "warning", title: "Client Request Cancelled", message: err.message });
      } else {
        const msg = err instanceof Error ? err.message : "Analysis failed.";
        setError(msg);
        pushToast({ type: "error", title: "Analysis Failed", message: msg });
      }
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
  };

  const wildlifeImgUrl = resolveMediaUrl(result?.wildlife?.annotated_image_path);
  const yoloImgUrl = resolveMediaUrl(result?.yoloImage?.annotated_image_path);

  return (
    <div className="space-y-6">
      {/* Analysis Mode Selector */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {(Object.keys(MODE_DESCRIPTIONS) as AnalysisMode[]).map((mKey) => {
          const info = MODE_DESCRIPTIONS[mKey];
          const active = mode === mKey;
          return (
            <button
              key={mKey}
              type="button"
              disabled={running}
              onClick={() => setMode(mKey)}
              className={`rounded-xl border p-4 text-left transition-all ${
                active
                  ? "border-emerald-400/70 bg-emerald-950/35 ring-1 ring-emerald-500/30"
                  : "border-[#24362e] bg-[#111c17] hover:border-[#365246]"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold text-slate-100">{info.title}</span>
                <span className="rounded bg-[#1a2c24] px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                  {info.badge}
                </span>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{info.subtitle}</p>
            </button>
          );
        })}
      </div>

      {/* Media Inputs & Metadata */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card>
          <SectionHeader title="Visual Image" subtitle="JPG, JPEG, PNG" />
          <div className="mt-3">
            <UploadDropzone
              modality="image"
              file={imageFile}
              onFileChange={setImageFile}
              accept=".jpg,.jpeg,.png"
              title="Drop camera trap or field photo"
              hint="Supports YOLO11n, MegaDetector & SpeciesNet"
              disabled={running}
            />
          </div>
        </Card>

        <Card>
          <SectionHeader title="Video Clip (Optional)" subtitle="MP4, AVI, MOV, MKV" />
          <div className="mt-3">
            <UploadDropzone
              modality="video"
              file={videoFile}
              onFileChange={setVideoFile}
              accept=".mp4,.avi,.mov,.mkv,.webm"
              title="Drop field video clip"
              hint="Frame extraction & YOLO IoU tracking"
              disabled={running}
            />
          </div>
        </Card>

        <Card>
          <SectionHeader title="Acoustic Recording" subtitle="WAV, MP3, FLAC" />
          <div className="mt-3">
            <UploadDropzone
              modality="audio"
              file={audioFile}
              onFileChange={setAudioFile}
              accept=".wav,.mp3,.flac"
              title="Drop bioacoustic recording"
              hint="YAMNet (16 kHz) & BirdNET V2.4 (48 kHz)"
              disabled={running}
            />
          </div>
        </Card>
      </div>

      {/* Observation Context & Execution Controls */}
      <Card>
        <SectionHeader
          title="Capture Context & Orchestration Settings"
          subtitle="Explicit capture metadata prevents false simultaneous-recording assumptions during fusion"
        />
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <label className="text-xs">
            <span className="text-slate-400">Sensor ID</span>
            <input
              type="text"
              value={sensorId}
              onChange={(e) => setSensorId(e.target.value)}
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
            <span className="text-slate-400">Capture Timestamp (local → UTC)</span>
            <input
              type="datetime-local"
              value={captureTimestamp}
              onChange={(e) => setCaptureTimestamp(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
            />
          </label>
          <label className="text-xs">
            <span className="text-slate-400">Confidence Threshold ({confidenceThreshold.toFixed(2)})</span>
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={confidenceThreshold}
              onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
              className="mt-2.5 w-full accent-emerald-500"
            />
          </label>
          <label className="text-xs">
            <span className="text-slate-400">Latitude (optional WGS84)</span>
            <input
              type="number"
              step="any"
              placeholder="e.g. 11.4"
              value={latitude}
              onChange={(e) => setLatitude(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
            />
          </label>
          <label className="text-xs">
            <span className="text-slate-400">Longitude (optional WGS84)</span>
            <input
              type="number"
              step="any"
              placeholder="e.g. 76.7"
              value={longitude}
              onChange={(e) => setLongitude(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
            />
          </label>
          <label className="flex items-center gap-2 pt-4 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={sharedSessionConfirmed}
              onChange={(e) => setSharedSessionConfirmed(e.target.checked)}
              className="accent-emerald-500"
            />
            Confirm shared observation session
          </label>
          {appConfig.features.enableAutoSaveOption && (
            <label className="flex items-center gap-2 pt-4 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={saveResults}
                onChange={(e) => setSaveResults(e.target.checked)}
                className="accent-emerald-500"
              />
              Save observations & evaluate rules
            </label>
          )}
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={running}
            onClick={handleRun}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            {running ? "Running Analysis..." : `Run ${MODE_DESCRIPTIONS[mode].title}`}
          </button>

          {running && (
            <button
              type="button"
              onClick={handleCancel}
              className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-950/40 px-3 py-2 text-xs font-medium text-red-200 hover:bg-red-900/50"
              title="Cancels the HTTP request in the browser; active backend CPU inference completes on the worker."
            >
              <StopCircle className="h-4 w-4" /> Cancel Client Request
            </button>
          )}

          {!running && error && (
            <button
              type="button"
              onClick={handleRun}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#24362e] bg-[#16241e] px-3 py-2 text-xs font-medium text-slate-200"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Retry
            </button>
          )}
        </div>

        {running && (
          <div className="mt-4">
            <IndeterminateProgress label={stageText} elapsedSec={elapsedSec} />
          </div>
        )}
        {error && (
          <div className="mt-4">
            <ErrorBanner message={error} onRetry={handleRun} />
          </div>
        )}
      </Card>

      {/* Results View */}
      {result && (
        <div className="space-y-6">
          <Card>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs text-emerald-300">
                <CheckCircle2 className="h-4 w-4" />
                <span className="font-semibold">
                  Stages executed: {result.stagesRun.join(" → ")}
                </span>
              </div>
              <span className="text-xs tabular-nums text-slate-400">
                Total elapsed: {(result.elapsedMs / 1000).toFixed(2)}s
              </span>
            </div>
            {result.nonFatalWarnings.map((w, i) => (
              <div
                key={i}
                className="mt-2 flex items-center gap-2 rounded-lg border border-amber-500/35 bg-amber-950/30 px-3 py-2 text-xs text-amber-200"
              >
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                {w}
              </div>
            ))}
          </Card>

          {/* Annotated Media Output */}
          {(wildlifeImgUrl || yoloImgUrl) && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {wildlifeImgUrl && (
                <Card>
                  <SectionHeader
                    title="MegaDetector + SpeciesNet Annotated Output"
                    subtitle={`${result.wildlife?.total_detections ?? 0} detections (${result.wildlife?.inference_latency_ms} ms)`}
                  />
                  <img
                    src={wildlifeImgUrl}
                    alt="SpeciesNet annotated wildlife output"
                    className="mt-3 max-h-80 w-full rounded-lg border border-[#24362e] bg-black object-contain"
                  />
                </Card>
              )}
              {yoloImgUrl && (
                <Card>
                  <SectionHeader
                    title="YOLO11n Annotated Output"
                    subtitle={`${result.yoloImage?.total_count ?? 0} objects (${result.yoloImage?.device})`}
                  />
                  <img
                    src={yoloImgUrl}
                    alt="YOLO annotated output"
                    className="mt-3 max-h-80 w-full rounded-lg border border-[#24362e] bg-black object-contain"
                  />
                </Card>
              )}
            </div>
          )}

          {/* Multimodal Fusion Evidence Cards */}
          {result.fusion && (
            <Card>
              <SectionHeader
                title="Multimodal Evidence Fusion"
                subtitle={`${result.fusion.total_observations} fused observations from ${result.fusion.total_input_events} model events`}
              />
              {result.fusion.observations.length === 0 ? (
                <p className="mt-3 text-xs text-slate-400">No fused observations emitted above thresholds.</p>
              ) : (
                <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
                  {result.fusion.observations.map((obs) => (
                    <div
                      key={obs.observation_id}
                      className="rounded-xl border border-[#24362e] bg-[#0e1713] p-4 space-y-2.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <span className="text-sm font-semibold text-slate-100">
                            {obs.species || obs.canonical_label}
                          </span>
                          {obs.species && (
                            <span className="ml-2 text-xs italic text-emerald-300/90">
                              ({obs.canonical_label})
                            </span>
                          )}
                        </div>
                        <EvidenceRelationshipBadge relationship={obs.evidence_relationship} />
                      </div>
                      <p className="text-xs leading-relaxed text-slate-300">{obs.reasoning_summary}</p>
                      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                        {Object.entries(obs.individual_model_scores).map(([mName, score]) => (
                          <ConfidenceBar key={mName} label={mName} value={score} />
                        ))}
                      </div>
                      {obs.warnings.length > 0 && (
                        <ul className="space-y-1 border-t border-[#1e2e27] pt-2 text-[11px] text-amber-200/90">
                          {obs.warnings.map((w, idx) => (
                            <li key={idx}>• {w}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </Card>
          )}

          {/* SpeciesNet Wildlife Detections Table */}
          {result.wildlife && result.wildlife.wildlife_detections.length > 0 && (
            <Card>
              <SectionHeader title="SpeciesNet Taxonomic Identifications" />
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#24362e] text-[11px] uppercase text-slate-400">
                    <tr>
                      <th className="py-2 pr-4">Detector</th>
                      <th className="py-2 pr-4">Common Name</th>
                      <th className="py-2 pr-4">Scientific Name</th>
                      <th className="py-2 pr-4">Rank</th>
                      <th className="py-2">Confidence</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2922]">
                    {result.wildlife.wildlife_detections.map((d) => (
                      <tr key={d.detection_index}>
                        <td className="py-2.5 pr-4">{d.detector_category}</td>
                        <td className="py-2.5 pr-4 font-semibold text-slate-100">
                          {d.common_name || d.classification_label}
                        </td>
                        <td className="py-2.5 pr-4 italic text-emerald-300/90">
                          {d.scientific_name || "—"}
                        </td>
                        <td className="py-2.5 pr-4">
                          <TaxonomicRankBadge rank={d.taxon_rank} />
                        </td>
                        <td className="py-2.5">
                          <ConfidenceBar value={d.classification_confidence ?? d.detector_confidence} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          {/* Acoustic Intervals */}
          {(result.birdnet || result.audio) && (
            <Card>
              <SectionHeader
                title="Acoustic Window Classifications"
                subtitle="Window detections indicate sound activity intervals, not individual animal abundance"
              />
              <div className="mt-3 max-h-64 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#24362e] text-[11px] uppercase text-slate-400">
                    <tr>
                      <th className="py-2 pr-3">Window</th>
                      <th className="py-2 pr-3">Model</th>
                      <th className="py-2 pr-3">Label</th>
                      <th className="py-2 pr-3">Species</th>
                      <th className="py-2">Confidence</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2922]">
                    {(result.birdnet?.detection_events || result.audio?.predictions || []).map((ev) => (
                      <tr key={ev.event_id}>
                        <td className="py-2 pr-3 tabular-nums text-slate-400">
                          {String(ev.metadata.start_sec ?? 0)}s – {String(ev.metadata.end_sec ?? "?")}s
                        </td>
                        <td className="py-2 pr-3 text-slate-300">{ev.model_name}</td>
                        <td className="py-2 pr-3 font-medium text-slate-100">{ev.label}</td>
                        <td className="py-2 pr-3 italic text-emerald-300">{ev.species || "—"}</td>
                        <td className="py-2">{Math.round(ev.confidence * 100)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          {/* Phase 6A ML checks in Deep Analysis */}
          {(result.similarityCheck || result.anomalyCheck) && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {result.similarityCheck && (
                <Card>
                  <SectionHeader
                    title="Acoustic Similarity Matches"
                    subtitle={result.similarityCheck.disclaimer}
                  />
                  {result.similarityCheck.matches.length === 0 ? (
                    <p className="mt-3 text-xs text-slate-400">
                      No stored reference embeddings available to compare against yet.
                    </p>
                  ) : (
                    <ul className="mt-3 space-y-2 text-xs">
                      {result.similarityCheck.matches.map((m) => (
                        <li
                          key={m.embedding_id}
                          className="flex items-center justify-between rounded-lg border border-[#24362e] bg-[#0e1713] px-3 py-2"
                        >
                          <span>{m.source}</span>
                          <span className="font-mono text-emerald-300">
                            cos={m.similarity_score.toFixed(4)}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </Card>
              )}
              {result.anomalyCheck && (
                <Card>
                  <SectionHeader
                    title={`Anomaly Baseline (${result.anomalyCheck.baseline_name})`}
                    subtitle={result.anomalyCheck.interpretation_warning}
                  />
                  <div className="mt-3 space-y-2 text-xs">
                    {result.anomalyCheck.items.map((it) => (
                      <div
                        key={it.embedding_id}
                        className="flex items-center justify-between rounded-lg border border-[#24362e] bg-[#0e1713] px-3 py-2"
                      >
                        <span>{it.source}</span>
                        <span className={it.is_anomaly ? "font-semibold text-amber-300" : "text-emerald-300"}>
                          {it.is_anomaly ? "Unusual deviation" : "Within baseline"} (score {it.anomaly_score.toFixed(3)})
                        </span>
                      </div>
                    ))}
                  </div>
                </Card>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
