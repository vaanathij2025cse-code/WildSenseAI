import {usePilot} from "../components/usePilot";
import { DemoPicker, FieldReport, compareFile, type Review } from "../components/FieldWorkspace";
import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Play, RotateCcw, StopCircle, Zap } from "lucide-react";
import { appConfig, type AnalysisMode } from "../config/appConfig";
import {
  ApiError,
  apiClient,
  orchestrateMultimodalAnalysis,
  resolveMediaUrl,
  type OrchestratedAnalysisResult,
} from "../services/apiClient";
import { ResearchPanel } from "../components/ResearchPanel";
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
  const pilotReady=usePilot();
  const { pushToast } = useToast();
  const [mode, setMode] = useState<AnalysisMode>(appConfig.defaultAnalysisMode);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);

  const [sensorId, setSensorId] = useState("");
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
  const [reviews, setReviews] = useState<Review[]>([]);
  const separate=[audioFile,imageFile,videoFile].filter(Boolean).length>1 && !sharedSessionConfirmed;
  function reset(){
    setImageFile(null);setVideoFile(null);setAudioFile(null);setReviews([]);setError(null);
    setSharedSessionConfirmed(false);setLatitude("");setLongitude("");setCaptureTimestamp("");
    setSensorId("");setSensorZone("");
  }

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

    if (latitude.trim() && (Math.abs(Number(latitude))>90 || Math.abs(Number(longitude))>180 ||
          !Number.isFinite(Number(latitude)+Number(longitude)))) {
      setError("Enter valid latitude and longitude.");return;
    }
    const controller = new AbortController();
    abortRef.current = controller;
    setRunning(true);
    setError(null);
    setReviews([]);
    setElapsedSec(0);
    setStageText("Preparing local analysis...");

    try {
      const capIso = captureTimestamp
        ? new Date(captureTimestamp).toISOString()
        : undefined;
      const jobs = separate ? [
        {image:imageFile,video:null,audio:null,title:"Image observation"},
        {image:null,video:videoFile,audio:null,title:"Video observation"},
        {image:null,video:null,audio:audioFile,title:"Audio observation"}
      ].filter(j=>j.image||j.video||j.audio) : [{image:imageFile,video:videoFile,audio:audioFile,title:sharedSessionConfirmed?"Confirmed session":"Observation"}];
      for (const job of jobs) {
      const matches:Review["matches"]=[];
      if (pilotReady) {
        for (const kind of ["image", "audio"] as const) {
          const file = job[kind];
          if (!file) continue;
          setStageText(`Comparing ${kind} with local references...`);
          try {
            matches.push(await compareFile(kind, file, controller.signal));
          } catch (error) {
            if (controller.signal.aborted) throw error;
            matches.push(null);
          }
        }
      }
      const res = await orchestrateMultimodalAnalysis(
        {
          mode, pilotReady,
          image: job.image,
          video: job.video,
          audio: job.audio,
          confidenceThreshold,
          saveResults,
          context: {
            sensor_id: sensorId.trim() || undefined,
            sensor_zone: sensorZone.trim() || undefined,
            capture_timestamp: capIso,
            recording_start_timestamp: job.audio || job.video ? capIso : undefined,
            latitude: latitude.trim() ? Number(latitude) : undefined,
            longitude: longitude.trim() ? Number(longitude) : undefined,
            user_confirmed_shared_session: sharedSessionConfirmed,
          },
          onStage: setStageText,
        },
        controller.signal
      );
      setReviews(old=>[...old,{analysis:res,matches,audio:job.audio,title:job.title,generated:new Date().toISOString()}]);
      pushToast({
        type: "success",
        title: "Analysis Complete",
        message: `Completed ${res.stagesRun.length} stage(s) in ${(res.elapsedMs / 1000).toFixed(2)}s.${
          res.persistence ? ` Saved ${res.persistence.savedCount} observation(s).` : ""
        }`,
      });
      }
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

  return (
    <div className="space-y-6">
      {pilotReady ? <DemoPicker disabled={running} choose={(kind,file)=>{
        reset();setSaveResults(false);setMode(kind==="image"?"fast":"deep_analysis");
        if(kind==="image")setImageFile(file);else setAudioFile(file);
      }}/> : <p className="panel-inset">Local uploads work with the corresponding installed model. Restore datasets/pilot and run scripts/prepare_discovery_intelligence.py for demos and reference matches. <a className="underline" href="/saved-results">Saved aggregate results</a></p>}
      {separate && <p role="status" className="panel-inset text-amber-200">These files will be analysed independently. Confirm a shared session only if they document the same event.</p>}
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
              maxSizeMb={24}
              onFileChange={file=>{setImageFile(file);setSharedSessionConfirmed(false);setReviews([]);setError(null)}}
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
              maxSizeMb={100}
              onFileChange={file=>{setVideoFile(file);setSharedSessionConfirmed(false);setReviews([]);setError(null)}}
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
              maxSizeMb={64}
              onFileChange={file=>{setAudioFile(file);setSharedSessionConfirmed(false);setReviews([]);setError(null)}}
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
          title="Observation details and analysis settings"
          subtitle="Optional capture metadata. Leave unknown fields blank."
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

          <button type="button" disabled={running} className="action" onClick={reset}>Reset and analyse another</button>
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
      {reviews.map(review=>{
        const result=review.analysis;
        const wildlifeImgUrl = resolveMediaUrl(result?.wildlife?.annotated_image_path);
        const yoloImgUrl = resolveMediaUrl(result?.yoloImage?.annotated_image_path);
        const clip = result.yoloVideo;
        const clipUrl = resolveMediaUrl(clip?.annotated_video_path);

        return <div key={result.sessionId} className="space-y-6">
          <FieldReport review={review}/>
          {clip && <Card>
            <SectionHeader title="Video tracking" subtitle={clip.model_name+" · "+clip.frames_processed+" frames sampled · "+clip.unique_track_count+" tracks. Track IDs can change when an animal leaves the frame."}/>
            {clipUrl && <a className="action mt-3" href={clipUrl} download>Download annotated clip</a>}
            {!clip.tracks.length ? <p>No tracks at the selected threshold.</p> :
              <div className="mt-3 max-h-72 overflow-auto"><table className="w-full text-left text-sm">
                <thead><tr><th>Track</th><th>Label</th><th>Frame range</th><th>Peak confidence</th></tr></thead>
                <tbody>{clip.tracks.map(t=><tr key={t.track_id}>
                  <td>{t.track_id}</td><td>{t.species||t.label}</td><td>{t.first_frame} – {t.last_frame}</td><td>{(100*t.max_confidence).toFixed(1)}%</td>
                </tr>)}</tbody>
              </table></div>}
          </Card>}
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

          {/* BioNovel Open-Set Discovery Decision */}
          {result.discovery && (
            <Card>
              <SectionHeader
                title="BioNovel Discovery Engine — Open-Set Decision"
                subtitle={`Policy: ${result.discovery.calibration_status.policy_version} (${result.discovery.calibration_status.status}) · Reference: ${result.discovery.reference_version ?? "not built"}`}
                right={
                  <span
                    className={`inline-flex items-center rounded-md border px-2.5 py-1 text-xs font-semibold uppercase tracking-wide ${
                      result.discovery.decision_category === "known_species"
                        ? "border-emerald-500/45 bg-emerald-950/50 text-emerald-300"
                        : result.discovery.decision_category === "potentially_unfamiliar_biology"
                          ? "border-amber-500/50 bg-amber-950/50 text-amber-200"
                          : result.discovery.decision_category === "environmental_noise"
                            ? "border-sky-500/40 bg-sky-950/40 text-sky-200"
                            : "border-slate-500/50 bg-slate-800/60 text-slate-200"
                    }`}
                  >
                    {result.discovery.decision_category.replace(/_/g, " ")}
                  </span>
                }
              />

              <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
                <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">Supported Rank</span>
                    <TaxonomicRankBadge rank={result.discovery.supported_taxonomic_rank} />
                  </div>
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">Reference Status</span>
                    <span className="font-mono text-slate-200">
                      {result.discovery.reference_similarity.status.replace(/_/g, " ")}
                    </span>
                  </div>
                  {result.discovery.reference_similarity.visual_embedding_status === "unavailable_no_extractor" && (
                    <div className="text-[11px] text-amber-200/90">
                      Visual embeddings: unavailable (self-supervised phase pending)
                    </div>
                  )}
                  {result.discovery.reference_similarity.max_cosine_similarity != null && (
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-400">Acoustic Max Cosine</span>
                      <span className="font-mono text-emerald-300">
                        {result.discovery.reference_similarity.max_cosine_similarity.toFixed(4)}
                      </span>
                    </div>
                  )}
                  {result.discovery.novelty_indicators.reference_novelty_score != null && (
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-400">Reference Novelty Score</span>
                      <span className="font-mono text-amber-200">
                        {result.discovery.novelty_indicators.reference_novelty_score.toFixed(4)}
                      </span>
                    </div>
                  )}
                  <div className="text-[11px] text-slate-400">
                    Novelty basis: {result.discovery.novelty_indicators.novelty_basis.replace(/_/g, " ")}
                  </div>
                </div>

                <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3 space-y-2 lg:col-span-2">
                  <div className="text-xs font-medium text-slate-300">Candidate Species</div>
                  {result.discovery.candidate_species.length === 0 ? (
                    <p className="text-xs text-slate-400">No species-level or taxonomic candidates emitted.</p>
                  ) : (
                    <div className="space-y-1.5">
                      {result.discovery.candidate_species.slice(0, 4).map((c, idx) => (
                        <div
                          key={`${c.model_name}-${c.scientific_name ?? c.common_name ?? idx}`}
                          className="flex flex-wrap items-center justify-between gap-2 text-xs"
                        >
                          <div className="flex items-center gap-2">
                            <span className="font-medium italic text-emerald-300">
                              {c.scientific_name || c.common_name || "Unknown"}
                            </span>
                            <TaxonomicRankBadge rank={c.taxon_rank} />
                            <span className="text-[11px] text-slate-400">({c.model_name})</span>
                            {c.in_reference_index === true && (
                              <span className="rounded bg-emerald-950/60 px-1.5 py-0.5 text-[10px] text-emerald-300">
                                in reference
                              </span>
                            )}
                            {c.in_reference_index === false && (
                              <span className="rounded bg-amber-950/60 px-1.5 py-0.5 text-[10px] text-amber-200">
                                absent from reference
                              </span>
                            )}
                          </div>
                          <div className="w-28">
                            <ConfidenceBar value={c.confidence} />
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3 text-xs">
                <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3">
                  <div className="font-semibold text-emerald-300">Supporting Evidence</div>
                  <ul className="mt-1.5 space-y-1 text-slate-300">
                    {(result.discovery.supporting_evidence.length > 0
                      ? result.discovery.supporting_evidence
                      : result.discovery.decision_reasons
                    ).map((item, i) => (
                      <li key={i}>• {item}</li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3">
                  <div className="font-semibold text-red-300">Contradicting Evidence</div>
                  {result.discovery.contradicting_evidence.length === 0 ? (
                    <p className="mt-1.5 text-slate-400">None detected.</p>
                  ) : (
                    <ul className="mt-1.5 space-y-1 text-red-200/90">
                      {result.discovery.contradicting_evidence.map((item, i) => (
                        <li key={i}>• {item}</li>
                      ))}
                    </ul>
                  )}
                </div>

                <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3">
                  <div className="font-semibold text-amber-200">Scientific Uncertainty</div>
                  {result.discovery.uncertainty_reasons.length === 0 ? (
                    <p className="mt-1.5 text-slate-400">No major uncertainty flags raised.</p>
                  ) : (
                    <ul className="mt-1.5 space-y-1 text-amber-200/90">
                      {result.discovery.uncertainty_reasons.map((item, i) => (
                        <li key={i}>• {item}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>

              <div className="mt-3 rounded-lg border border-emerald-500/25 bg-emerald-950/20 px-3 py-2 text-xs text-slate-200">
                <span className="font-semibold text-emerald-300">Recommended Investigation: </span>
                {result.discovery.recommended_investigation}
              </div>
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                <p className="text-[11px] text-slate-400">
                  {result.discovery.calibration_status.note}
                </p>
              </div>
              <ResearchPanel payload={{ discovery_result: result.discovery }} />
            </Card>
          )}

          {!result.discovery && result.fusion && (
            <ResearchPanel payload={{ analysis: { fusion_response: result.fusion } }} />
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
        </div>;
      })}
    </div>
  );
}
