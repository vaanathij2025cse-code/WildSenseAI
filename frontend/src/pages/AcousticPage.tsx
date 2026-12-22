import { ResearchPanel } from "../components/ResearchPanel";
import { DiscoveryLab } from "../components/DiscoveryLab";
import React, { useState } from "react";
import { AudioLines, Play, Search } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { appConfig } from "../config/appConfig";
import { apiClient } from "../services/apiClient";
import type { AudioAnalysisResponse, BirdNetAnalysisResponse, SimilarityResult } from "../types/api";
import { useToast } from "../components/ToastProvider";
import { UploadDropzone } from "../components/UploadDropzone";
import { AudioWaveformPlayer } from "../components/AudioWaveformPlayer";
import {
  Card,
  ErrorBanner,
  IndeterminateProgress,
  SectionHeader,
} from "../components/ui";

export function AcousticPage() {
  const { pushToast } = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [audioMode, setAudioMode] = useState<"combined" | "yamnet" | "birdnet" | "signal_baseline">("combined");
  const [threshold, setThreshold] = useState(0.2);
  const [latitude, setLatitude] = useState("");
  const [longitude, setLongitude] = useState("");
  const [recordingDate, setRecordingDate] = useState("");
  const [sensorZone, setSensorZone] = useState(appConfig.defaultSensorZone);
  const [saveResult, setSaveResult] = useState(false);

  const [loading, setLoading] = useState(false);
  const [simLoading, setSimLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [audioRes, setAudioRes] = useState<AudioAnalysisResponse | null>(null);
  const [birdRes, setBirdRes] = useState<BirdNetAnalysisResponse | null>(null);
  const [simRes, setSimRes] = useState<SimilarityResult | null>(null);

  const runAnalysis = async () => {
    if (!file || loading) return;
    if ((latitude.trim() !== "") !== (longitude.trim() !== "")) {
      setError("Both latitude and longitude must be entered together.");
      return;
    }
    setLoading(true);
    setError(null);
    setAudioRes(null);
    setBirdRes(null);
    setSimRes(null);

    try {
      const res = await apiClient.analyzeAudio(file, {
        analysis_mode: audioMode,
        confidence_threshold: threshold,
        top_k: 5,
        include_embeddings: true,
        latitude: latitude.trim() ? Number(latitude) : undefined,
        longitude: longitude.trim() ? Number(longitude) : undefined,
        recording_date: recordingDate || undefined,
        save_result: saveResult,
        sensor_zone: sensorZone.trim() || undefined,
      });
      setAudioRes(res);

      if (audioMode === "birdnet" || audioMode === "combined") {
        const bn = await apiClient.analyzeBirdNet(file, {
          confidence_threshold: Math.max(0.15, threshold),
          top_k: 5,
          latitude: latitude.trim() ? Number(latitude) : undefined,
          longitude: longitude.trim() ? Number(longitude) : undefined,
          recording_date: recordingDate || undefined,
          apply_geo_filter: latitude.trim() !== "" && longitude.trim() !== "",
        });
        setBirdRes(bn);
      }

      pushToast({
        type: "success",
        title: "Acoustic Analysis Complete",
        message: `${res.predictions.length} window predictions extracted.`,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Acoustic analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleFindSimilar = async () => {
    const vec = audioRes?.recording_summary?.mean_embedding;
    if (!vec || vec.length !== 1024) return;
    setSimLoading(true);
    try {
      const sim = await apiClient.searchSimilarity({
        query_embedding: {
          source: file?.name || "acoustic_lab_query",
          model_name: "yamnet-tflite",
          model_version: "1.0",
          embedding_dim: 1024,
          vector: vec,
          labels: audioRes?.recording_summary.top_sounds.map((s) => s.label) || [],
        },
        query_source: file?.name || "acoustic_lab_query",
        top_k: 5,
        exclude_same_source: true,
      });
      setSimRes(sim);
    } catch (err) {
      pushToast({
        type: "error",
        title: "Similarity Search Failed",
        message: err instanceof Error ? err.message : "Failed to query embeddings.",
      });
    } finally {
      setSimLoading(false);
    }
  };

  const markers = (audioRes?.predictions || []).map((p) => ({
    startSec: Number(p.metadata.start_sec ?? 0),
    endSec: Number(p.metadata.end_sec ?? 0),
    label: p.species || p.label,
    confidence: p.confidence,
  }));

  const melProfileData = (audioRes?.summary_features.mel_band_means_db || []).map((db, idx) => ({
    band: `Mel ${idx + 1}`,
    db: Number(db.toFixed(2)),
  }));

  const yamnetPreds = (audioRes?.predictions || []).filter((p) => p.model_name === "yamnet-tflite");
  const birdnetPreds = birdRes?.predictions || [];

  return (
    <div className="space-y-6">
      <DiscoveryLab kind="audio" />
      <Card>
        <SectionHeader
          title="Acoustic Intelligence Laboratory"
          subtitle="Client-side decoded waveform playback, YAMNet environmental context + 1024-D embeddings, and BirdNET V2.4 bird species recognition"
        />
        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <UploadDropzone
            modality="audio"
            file={file}
            onFileChange={(f) => {
              setFile(f);
              setAudioRes(null);
              setBirdRes(null);
              setSimRes(null);
            }}
            accept=".wav,.mp3,.flac"
            title="Upload WAV, MP3, or FLAC audio"
            hint="YAMNet uses 16 kHz (0.96s/0.48s); BirdNET uses 48 kHz (3.0s windows)"
            disabled={loading}
          />
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="text-xs">
              <span className="text-slate-400">Analysis Engine Mode</span>
              <select
                value={audioMode}
                onChange={(e) => setAudioMode(e.target.value as typeof audioMode)}
                className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
              >
                <option value="combined">Combined (YAMNet + BirdNET V2.4)</option>
                <option value="yamnet">YAMNet Environmental Only</option>
                <option value="birdnet">BirdNET V2.4 Bird Species Only</option>
                <option value="signal_baseline">Signal Baseline (Features Only)</option>
              </select>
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
              <span className="text-slate-400">Confidence Threshold ({threshold.toFixed(2)})</span>
              <input
                type="range"
                min={0.05}
                max={0.9}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="mt-2.5 w-full accent-emerald-500"
              />
            </label>
            <label className="text-xs">
              <span className="text-slate-400">Recording Date (seasonal BirdNET filter)</span>
              <input
                type="date"
                value={recordingDate}
                onChange={(e) => setRecordingDate(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
              />
            </label>
            <label className="text-xs">
              <span className="text-slate-400">Latitude (optional)</span>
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
              <span className="text-slate-400">Longitude (optional)</span>
              <input
                type="number"
                step="any"
                placeholder="e.g. 76.7"
                value={longitude}
                onChange={(e) => setLongitude(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#24362e] bg-[#0b1310] px-3 py-1.5 text-slate-100"
              />
            </label>
            <label className="flex items-center gap-2 text-xs text-slate-300 sm:col-span-2">
              <input
                type="checkbox"
                checked={saveResult}
                onChange={(e) => setSaveResult(e.target.checked)}
                className="accent-emerald-500"
              />
              Save detections & store 1024-D YAMNet embedding in SQLite
            </label>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap gap-3">
          <button
            type="button"
            disabled={!file || loading}
            onClick={runAnalysis}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            <Play className="h-4 w-4" /> Analyze Audio
          </button>
          {audioRes?.recording_summary?.mean_embedding && (
            <button
              type="button"
              disabled={simLoading}
              onClick={handleFindSimilar}
              className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-3.5 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-900/50"
            >
              <Search className="h-3.5 w-3.5" />
              {simLoading ? "Searching..." : "Find Similar Stored Recordings"}
            </button>
          )}
        </div>

        {loading && (
          <div className="mt-4">
            <IndeterminateProgress label="Running offline acoustic preprocessing & TFLite models..." />
          </div>
        )}
        {error && (
          <div className="mt-4">
            <ErrorBanner message={error} onRetry={runAnalysis} />
          </div>
        )}
      </Card>

      {file && <AudioWaveformPlayer file={file} eventMarkers={markers} />}

      {audioRes && (
        <div className="space-y-6">
          {!loading && <ResearchPanel payload={{ analysis: {
            source: audioRes.source, audio_predictions: audioRes.predictions,
            audio_summary_features: audioRes.summary_features, birdnet_predictions: birdnetPreds,
          } }} />}
          <Card>
            <SectionHeader
              title="Acoustic Signal Features & Mel Energy Profile"
              subtitle={`Duration: ${audioRes.audio_metadata.duration_sec}s • Original SR: ${audioRes.audio_metadata.original_sample_rate_hz} Hz • Mode: ${audioRes.classifier_mode ?? audioRes.analysis_mode}`}
            />
            <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3 text-xs">
                <span className="text-slate-400">RMS Energy (Mean)</span>
                <p className="mt-1 text-base font-semibold tabular-nums">
                  {audioRes.summary_features.rms_mean.toFixed(5)}
                </p>
              </div>
              <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3 text-xs">
                <span className="text-slate-400">Zero Crossing Rate</span>
                <p className="mt-1 text-base font-semibold tabular-nums">
                  {audioRes.summary_features.zcr_mean.toFixed(4)}
                </p>
              </div>
              <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3 text-xs">
                <span className="text-slate-400">Spectral Centroid</span>
                <p className="mt-1 text-base font-semibold tabular-nums">
                  {Math.round(audioRes.summary_features.spectral_centroid_mean_hz)} Hz
                </p>
              </div>
              <div className="rounded-lg border border-[#24362e] bg-[#0e1713] p-3 text-xs">
                <span className="text-slate-400">YAMNet Embedding</span>
                <p className="mt-1 text-base font-semibold tabular-nums">
                  {audioRes.recording_summary.embedding_dim
                    ? `${audioRes.recording_summary.embedding_dim}-D Ready`
                    : "Not generated"}
                </p>
              </div>
            </div>

            {melProfileData.length > 0 && (
              <div className="mt-4 h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={melProfileData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f3129" />
                    <XAxis dataKey="band" hide />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} unit=" dB" />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#111c17", borderColor: "#24362e", fontSize: 12 }}
                    />
                    <Area
                      type="monotone"
                      dataKey="db"
                      stroke="#34d399"
                      fill="#10b981"
                      fillOpacity={0.22}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            )}
          </Card>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card>
              <SectionHeader
                title="BirdNET V2.4 Avian Species Detections"
                subtitle="Detected call windows reflect vocal presence, not individual bird count"
              />
              {birdnetPreds.length === 0 ? (
                <p className="mt-3 text-xs text-slate-400">
                  {audioMode === "yamnet" || audioMode === "signal_baseline"
                    ? "Switch to Combined or BirdNET mode to identify bird species."
                    : "No bird species exceeded the selected confidence / geographic threshold."}
                </p>
              ) : (
                <div className="mt-3 max-h-64 overflow-y-auto divide-y divide-[#1a2922]">
                  {birdnetPreds.map((p, idx) => (
                    <div key={idx} className="flex items-center justify-between py-2 text-xs">
                      <div>
                        <p className="font-semibold text-slate-100">{p.common_name}</p>
                        <p className="text-[11px] italic text-emerald-300">
                          {p.scientific_name || "Non-species"} • {p.start_sec}s – {p.end_sec}s
                        </p>
                      </div>
                      <span className="font-mono text-emerald-300">
                        {Math.round(p.confidence * 100)}%
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </Card>

            <Card>
              <SectionHeader
                title="YAMNet Environmental Sound Timeline"
                subtitle="AudioSet 521 categories (coarse sound events, species=null)"
              />
              {yamnetPreds.length === 0 ? (
                <p className="mt-3 text-xs text-slate-400">No YAMNet sound events emitted in this mode.</p>
              ) : (
                <div className="mt-3 max-h-64 overflow-y-auto divide-y divide-[#1a2922]">
                  {yamnetPreds.map((p) => (
                    <div key={p.event_id} className="flex items-center justify-between py-2 text-xs">
                      <div>
                        <p className="font-semibold text-slate-100">{p.label}</p>
                        <p className="text-[11px] text-slate-400">
                          {String(p.metadata.start_sec ?? 0)}s – {String(p.metadata.end_sec ?? "?")}s
                        </p>
                      </div>
                      <span className="font-mono text-teal-300">
                        {Math.round(p.confidence * 100)}%
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </Card>
          </div>

          {simRes && (
            <Card>
              <SectionHeader
                title="Cosine Similarity Search Results"
                subtitle={simRes.disclaimer}
              />
              {simRes.matches.length === 0 ? (
                <p className="mt-3 text-xs text-slate-400">
                  No stored reference recordings matched (`{simRes.status}`). Analyze & save more audio clips first.
                </p>
              ) : (
                <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {simRes.matches.map((m) => (
                    <div
                      key={m.embedding_id}
                      className="flex items-center justify-between rounded-lg border border-[#24362e] bg-[#0e1713] px-3 py-2 text-xs"
                    >
                      <div>
                        <p className="font-semibold text-slate-100">{m.source}</p>
                        <p className="text-[11px] text-slate-400">
                          Zone: {m.sensor_zone || "unknown"} • Labels: {m.labels.slice(0, 3).join(", ") || "—"}
                        </p>
                      </div>
                      <span className="font-mono text-emerald-300">
                        {(m.similarity_score * 100).toFixed(1)}% cos
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </Card>
          )}
        </div>
      )}
    </div>
  );
}
