import React, { useEffect, useRef, useState } from "react";
import { Pause, Play, Volume2 } from "lucide-react";

interface AudioWaveformPlayerProps {
  file: File;
  eventMarkers?: Array<{
    startSec: number;
    endSec: number;
    label: string;
    confidence: number;
  }>;
}

export function AudioWaveformPlayer({ file, eventMarkers = [] }: AudioWaveformPlayerProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [audioUrl, setAudioUrl] = useState<string>("");
  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [decodeErr, setDecodeErr] = useState<string | null>(null);

  useEffect(() => {
    const url = URL.createObjectURL(file);
    setAudioUrl(url);
    setPlaying(false);
    setCurrentTime(0);
    setDecodeErr(null);

    let cancelled = false;
    (async () => {
      try {
        const buf = await file.arrayBuffer();
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const ctx = new AudioCtx();
        const decoded = await ctx.decodeAudioData(buf);
        if (cancelled) {
          await ctx.close();
          return;
        }
        setDuration(decoded.duration);
        const chan = decoded.getChannelData(0);
        const bins = 180;
        const step = Math.max(1, Math.floor(chan.length / bins));
        const computed: number[] = [];
        for (let i = 0; i < bins; i++) {
          const start = i * step;
          const end = Math.min(chan.length, start + step);
          let maxVal = 0;
          for (let j = start; j < end; j++) {
            const abs = Math.abs(chan[j]);
            if (abs > maxVal) maxVal = abs;
          }
          computed.push(maxVal);
        }
        setPeaks(computed);
        await ctx.close();
      } catch {
        if (!cancelled) {
          setDecodeErr("Browser WebAudio could not decode waveform directly (backend analysis still works via soundfile/librosa).");
        }
      }
    })();

    return () => {
      cancelled = true;
      URL.revokeObjectURL(url);
    };
  }, [file]);

  useEffect(() => {
    const canvas = waveCanvasRef.current;
    if (!canvas || peaks.length === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const progressRatio = duration > 0 ? currentTime / duration : 0;

    // Subtle event marker highlights under waveform
    if (duration > 0 && eventMarkers.length > 0) {
      for (const m of eventMarkers.slice(0, 40)) {
        const x0 = Math.max(0, (m.startSec / duration) * w);
        const x1 = Math.min(w, (m.endSec / duration) * w);
        ctx.fillStyle = "rgba(110, 231, 183, 0.14)";
        ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
      }
    }

    const barWidth = w / peaks.length;
    peaks.forEach((amp, idx) => {
      const ratio = idx / peaks.length;
      const barH = Math.max(3, amp * (h - 14));
      const x = idx * barWidth;
      const y = (h - barH) / 2;
      ctx.fillStyle = ratio <= progressRatio ? "#34d399" : "#2f4f42";
      ctx.fillRect(x, y, Math.max(1.5, barWidth - 1), barH);
    });

    // Playhead
    const px = progressRatio * w;
    ctx.fillStyle = "#f59e0b";
    ctx.fillRect(px, 0, 2, h);
  }, [peaks, currentTime, duration, eventMarkers]);

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().catch(() => {});
      setPlaying(true);
    } else {
      el.pause();
      setPlaying(false);
    }
  };

  const handleSeekClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const el = audioRef.current;
    const canvas = waveCanvasRef.current;
    if (!el || !canvas || duration <= 0) return;
    const rect = canvas.getBoundingClientRect();
    const clickRatio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    el.currentTime = clickRatio * duration;
    setCurrentTime(el.currentTime);
  };

  return (
    <div className="space-y-3 rounded-xl border border-[#24362e] bg-[#0e1713] p-4">
      <audio
        ref={audioRef}
        src={audioUrl}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setDuration(d);
        }}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onEnded={() => setPlaying(false)}
      />

      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={togglePlay}
            className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-emerald-600 text-white hover:bg-emerald-500"
            aria-label={playing ? "Pause audio" : "Play audio"}
          >
            {playing ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
          </button>
          <div>
            <p className="text-xs font-semibold text-slate-100">{file.name}</p>
            <p className="text-[11px] tabular-nums text-slate-400">
              {currentTime.toFixed(2)}s / {duration.toFixed(2)}s
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
          <Volume2 className="h-3.5 w-3.5 text-emerald-400" />
          Decoded local PCM waveform (click to seek)
        </span>
      </div>

      {decodeErr ? (
        <div className="space-y-2">
          <p className="text-xs text-amber-300">{decodeErr}</p>
          <input
            type="range"
            min={0}
            max={duration || 1}
            step={0.1}
            value={currentTime}
            onChange={(e) => {
              const t = Number(e.target.value);
              if (audioRef.current) audioRef.current.currentTime = t;
              setCurrentTime(t);
            }}
            className="w-full accent-emerald-500"
          />
        </div>
      ) : (
        <canvas
          ref={waveCanvasRef}
          width={720}
          height={86}
          onClick={handleSeekClick}
          className="h-20 w-full cursor-pointer rounded-lg border border-[#1d2e26] bg-[#09110e]"
        />
      )}
    </div>
  );
}
