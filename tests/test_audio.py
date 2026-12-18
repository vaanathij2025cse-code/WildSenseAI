"""Tests for WildSense AI Phase 3 Acoustic Intelligence Engine."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi import HTTPException, UploadFile

from backend.api.routes.audio import analyze_audio, audio_status
from backend.core.config import PROJECT_ROOT, Settings
from backend.core.exceptions import InvalidMediaError, ModelNotFoundError
from backend.engines.acoustic_engine import (
    AcousticClassifierAdapter,
    AcousticEngine,
    AcousticPrediction,
    get_acoustic_engine,
)
from backend.engines.yamnet_adapter import YamnetAudioClassifier, load_yamnet_class_map
from backend.main import create_app
from backend.preprocessing.audio import (
    decode_audio_bytes,
    extract_acoustic_features,
    segment_audio,
)
from backend.schemas.detection import Modality
from backend.services.audio_service import AudioService

YAMNET_MODEL = PROJECT_ROOT / "models" / "yamnet" / "yamnet.tflite"
YAMNET_CLASS_MAP = PROJECT_ROOT / "models" / "yamnet" / "yamnet_class_map.csv"
SAMPLE_AUDIO_DIR = PROJECT_ROOT / "sample_inputs" / "audio"


def _synth_audio_bytes(
    *,
    fmt: str = "WAV",
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    channels: int = 1,
    freq_hz: float = 440.0,
    amplitude: float = 0.4,
) -> bytes:
    """Generate synthetic WAV/FLAC/MP3 bytes in memory for deterministic testing."""
    num_samples = max(1, int(round(duration_sec * sample_rate)))
    t = np.linspace(0.0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    wave = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    if channels > 1:
        data = np.stack([wave for _ in range(channels)], axis=1)
    else:
        data = wave
    buf = io.BytesIO()
    sf.write(buf, data, sample_rate, format=fmt)
    return buf.getvalue()


class _StubBioacousticClassifier(AcousticClassifierAdapter):
    """Stub pretrained classifier adapter verifying pluggable species integration."""

    def __init__(self, weights_path: Path | None = None) -> None:
        self._weights_path = weights_path

    @property
    def adapter_name(self) -> str:
        return "stub-birdnet-adapter"

    @property
    def model_path(self) -> Path | None:
        return self._weights_path

    def classify_segment(
        self,
        segment_audio: np.ndarray,
        sample_rate: int,
        features,
        context=None,
    ) -> list[AcousticPrediction]:
        if features.is_silent:
            return []
        return [
            AcousticPrediction(
                label="bird_vocalization",
                species="Pavo cristatus",
                confidence=0.87,
                model_name=self.adapter_name,
                metadata={"classifier": "stub"},
            )
        ]


@pytest.mark.parametrize("fmt,ext", [("WAV", "wav"), ("FLAC", "flac"), ("MP3", "mp3")])
def test_decode_audio_formats_mono_resample_and_normalize(fmt: str, ext: str) -> None:
    """WAV, FLAC, and MP3 stereo 44.1kHz clips decode to normalized mono 16kHz."""
    raw = _synth_audio_bytes(fmt=fmt, duration_sec=0.6, sample_rate=44100, channels=2, amplitude=0.25)
    processed = decode_audio_bytes(raw, filename=f"clip.{ext}", target_sample_rate=16000, normalize=True)

    assert processed.metadata.format == ext
    assert processed.metadata.original_sample_rate_hz == 44100
    assert processed.metadata.target_sample_rate_hz == 16000
    assert processed.metadata.original_channels == 2
    assert processed.metadata.mono_converted is True
    assert processed.metadata.normalized is True
    assert processed.samples.ndim == 1
    assert np.max(np.abs(processed.samples)) == pytest.approx(1.0, rel=1e-3)
    assert processed.metadata.duration_sec == pytest.approx(0.6, abs=0.05)


def test_corrupt_unsupported_and_empty_audio_rejected() -> None:
    """Empty files, unsupported extensions, and corrupted payloads raise InvalidMediaError."""
    with pytest.raises(InvalidMediaError):
        decode_audio_bytes(b"", filename="empty.wav")

    with pytest.raises(InvalidMediaError):
        decode_audio_bytes(b"RIFFdata", filename="notes.txt")

    with pytest.raises(InvalidMediaError):
        decode_audio_bytes(b"not-a-valid-wav-payload", filename="corrupt.wav")


def test_silence_and_short_clip_handling() -> None:
    """Silent clips and very short (<n_fft) clips process without NaNs or exceptions."""
    silent_wav = _synth_audio_bytes(fmt="WAV", duration_sec=1.0, sample_rate=16000, amplitude=0.0)
    silent = decode_audio_bytes(silent_wav, filename="silence.wav")
    assert silent.metadata.normalized is False
    silent_features = extract_acoustic_features(silent.samples, 16000)
    assert silent_features.is_silent is True
    assert silent_features.rms_mean == 0.0
    assert np.all(np.isfinite(silent_features.mel_band_means_db))

    short_wav = _synth_audio_bytes(fmt="WAV", duration_sec=0.04, sample_rate=16000, amplitude=0.5)
    short = decode_audio_bytes(short_wav, filename="short.wav")
    short_features = extract_acoustic_features(short.samples, 16000, n_mfcc=13, n_mels=40)
    assert short_features.duration_sec == pytest.approx(0.04, abs=0.01)
    assert len(short_features.mfcc_mean) == 13
    assert len(short_features.mel_band_means_db) == 40
    assert short_features.spectral_centroid_mean_hz > 0.0


def test_segmentation_and_baseline_never_fabricate_species(tmp_path: Path) -> None:
    """12s audio splits into 5s segments and baseline omits fabricated species predictions."""
    wav_12s = _synth_audio_bytes(fmt="WAV", duration_sec=12.0, sample_rate=16000, amplitude=0.3)
    processed = decode_audio_bytes(wav_12s, filename="forest_12s.wav")
    segments = segment_audio(processed.samples, 16000, segment_duration_sec=5.0)

    assert len(segments) == 3
    assert (segments[0].start_sec, segments[0].end_sec) == (0.0, 5.0)
    assert (segments[1].start_sec, segments[1].end_sec) == (5.0, 10.0)
    assert (segments[2].start_sec, segments[2].end_sec) == (10.0, 12.0)

    service = AudioService(
        settings=Settings(
            audio_analysis_mode="signal_baseline",
            sqlite_db_path=tmp_path / "test.db",
        )
    )
    result = service.analyze_audio_bytes(wav_12s, filename="forest_12s.wav")

    assert result.analysis_mode == "signal_baseline"
    assert result.segments_count == 3
    assert result.predictions == []
    assert result.model_status.species_identification_supported is False
    assert result.segments[0].signal_activity == "active"
    assert len(result.summary_features.mfcc_mean) == 13
    assert len(result.summary_features.mel_band_means_db) == 40


def test_missing_local_model_raises_model_not_found_and_reports_status(tmp_path: Path) -> None:
    """Missing configured local weights report 'missing_model' and raise ModelNotFoundError."""
    missing_path = tmp_path / "models" / "birdnet_missing.tflite"
    settings = Settings(acoustic_model_path=missing_path, sqlite_db_path=tmp_path / "test.db")
    service = AudioService(settings=settings)

    status_payload = audio_status(service=service)
    assert status_payload.model_configured is True
    assert status_payload.model_exists is False
    assert status_payload.status == "missing_model"

    wav = _synth_audio_bytes(fmt="WAV", duration_sec=0.5)
    with pytest.raises(ModelNotFoundError):
        service.analyze_audio_bytes(wav, filename="sample.wav")

    upload = UploadFile(filename="sample.wav", file=io.BytesIO(wav))
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(analyze_audio(file=upload, service=service))
    assert exc_info.value.status_code == 503


def test_pluggable_classifier_adapter_emits_detection_events(tmp_path: Path) -> None:
    """Attaching a real AcousticClassifierAdapter emits canonical DetectionEvent items."""
    weights = tmp_path / "stub_model.tflite"
    weights.write_bytes(b"stub-weights")

    engine = AcousticEngine(
        model_path=weights,
        classifier=_StubBioacousticClassifier(weights_path=weights),
        project_root=tmp_path,
    )
    service = AudioService(settings=Settings(sqlite_db_path=tmp_path / "test.db"), engine=engine)

    wav = _synth_audio_bytes(fmt="WAV", duration_sec=6.0, amplitude=0.4)
    result = service.analyze_audio_bytes(wav, filename="peacock.wav")

    assert result.analysis_mode == "pretrained_classifier"
    assert result.model_status.status == "ready_classifier"
    assert result.segments_count == 2
    assert len(result.predictions) == 2
    assert all(p.modality == Modality.AUDIO for p in result.predictions)
    assert all(p.species == "Pavo cristatus" for p in result.predictions)
    assert result.predictions[0].metadata["start_sec"] == 0.0
    assert result.predictions[1].metadata["start_sec"] == 5.0


def test_audio_api_routes_registered_under_configured_prefix(tmp_path: Path) -> None:
    """Audio routes mount under settings.api_prefix and handle valid and invalid uploads."""
    settings = Settings(
        api_prefix="/api",
        audio_analysis_mode="signal_baseline",
        sqlite_db_path=tmp_path / "test.db",
    )
    app = create_app(settings=settings)
    paths = app.openapi()["paths"]
    assert "/api/v1/audio/status" in paths
    assert "/api/v1/audio/analyze" in paths

    service = AudioService(settings=settings)
    status_res = audio_status(service=service)
    assert status_res.status == "ready_baseline"

    wav = _synth_audio_bytes(fmt="WAV", duration_sec=1.5)
    valid_upload = UploadFile(filename="clip.wav", file=io.BytesIO(wav))
    analyze_res = asyncio.run(analyze_audio(file=valid_upload, service=service))
    assert analyze_res.segments_count == 1
    assert analyze_res.audio_metadata.duration_sec == pytest.approx(1.5, abs=0.05)

    bad_upload = UploadFile(filename="bad.wav", file=io.BytesIO(b"corrupt"))
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(analyze_audio(file=bad_upload, service=service))
    assert exc_info.value.status_code == 400


def test_energy_and_silence_computed_before_peak_normalization() -> None:
    """RMS energy and silence detection must reflect original unnormalized amplitudes."""
    quiet_wav = _synth_audio_bytes(fmt="WAV", duration_sec=0.5, amplitude=0.005)
    processed = decode_audio_bytes(quiet_wav, filename="quiet.wav", normalize=True)

    assert processed.metadata.normalized is True
    assert np.max(np.abs(processed.samples)) == pytest.approx(1.0, rel=1e-3)
    assert np.max(np.abs(processed.raw_samples)) < 0.01

    features = extract_acoustic_features(
        processed.samples,
        16000,
        raw_samples=processed.raw_samples,
    )
    # Unnormalized RMS of amplitude 0.005 sine is ~0.0035, not ~0.707.
    assert features.rms_mean < 0.01
    assert features.is_silent is False


def test_yamnet_class_map_and_missing_assets_offline(tmp_path: Path) -> None:
    """Class map loads 521 AudioSet labels and missing assets fail offline without downloads."""
    if not YAMNET_CLASS_MAP.is_file():
        pytest.skip("Local YAMNet class map CSV not present")

    class_map = load_yamnet_class_map(YAMNET_CLASS_MAP)
    assert len(class_map) == 521
    assert class_map[0] == "Speech"

    missing_settings = Settings(
        audio_analysis_mode="yamnet",
        yamnet_model_path=tmp_path / "missing_yamnet.tflite",
        yamnet_class_map_path=YAMNET_CLASS_MAP,
        sqlite_db_path=tmp_path / "test.db",
    )
    service = AudioService(settings=missing_settings)
    status_res = service.get_status()
    assert status_res.status == "missing_model"
    assert status_res.classifier_available is False

    wav = _synth_audio_bytes(fmt="WAV", duration_sec=1.0)
    with pytest.raises(ModelNotFoundError):
        service.analyze_audio_bytes(wav, filename="clip.wav")


def test_yamnet_real_inference_timestamps_silence_and_summary(tmp_path: Path) -> None:
    """Real YAMNet inference produces accurate labels, timestamps, embeddings, and no fake species."""
    if not (YAMNET_MODEL.is_file() and YAMNET_CLASS_MAP.is_file()):
        pytest.skip("Local YAMNet assets not present")

    frog_wav = SAMPLE_AUDIO_DIR / "frog_call.wav"
    bird_wav = SAMPLE_AUDIO_DIR / "bird_chirping.wav"
    rain_wav = SAMPLE_AUDIO_DIR / "rain_environment.wav"
    if not (frog_wav.is_file() and bird_wav.is_file() and rain_wav.is_file()):
        pytest.skip("Sample real audio recordings not present")

    settings = Settings(
        audio_analysis_mode="yamnet",
        yamnet_model_path=YAMNET_MODEL,
        yamnet_class_map_path=YAMNET_CLASS_MAP,
        audio_confidence_threshold=0.20,
        audio_top_k=3,
        sqlite_db_path=tmp_path / "test.db",
    )
    engine_a = get_acoustic_engine(settings)
    engine_b = get_acoustic_engine(settings)
    assert engine_a is engine_b

    service = AudioService(settings=settings, engine=engine_a)
    status_res = service.get_status()
    assert status_res.status == "ready_classifier"
    assert status_res.engine_name == "yamnet-tflite"
    assert status_res.runtime == "ai-edge-litert"
    assert status_res.species_identification_supported is False

    frog_res = service.analyze_audio_file(frog_wav)
    assert frog_res.analysis_mode == "pretrained_classifier"
    assert frog_res.model_status.class_count == 521
    assert frog_res.recording_summary.total_predictions > 0
    assert frog_res.recording_summary.inference_latency_ms is not None
    assert frog_res.recording_summary.inference_latency_ms > 0.0
    assert frog_res.recording_summary.embedding_dim == 1024
    assert len(frog_res.recording_summary.mean_embedding or []) == 1024
    assert all(p.species is None for p in frog_res.predictions)
    assert any(item.label == "Frog" for item in frog_res.recording_summary.top_sounds)
    assert all(
        0.0 <= p.metadata["start_sec"] <= p.metadata["end_sec"] <= frog_res.audio_metadata.duration_sec
        for p in frog_res.predictions
    )

    bird_res = service.analyze_audio_file(bird_wav)
    bird_labels = {item.label for item in bird_res.recording_summary.top_sounds}
    assert bird_labels & {"Bird", "Animal", "Wild animals", "Chirp, tweet"}

    rain_res = service.analyze_audio_file(rain_wav)
    rain_labels = {item.label for item in rain_res.recording_summary.top_sounds}
    assert rain_labels & {"Rain", "Water", "Rain on surface", "Raindrop"}

    # Silence should yield zero classifier detections even with YAMNet active.
    silent_wav = _synth_audio_bytes(fmt="WAV", duration_sec=2.0, amplitude=0.0)
    silent_res = service.analyze_audio_bytes(silent_wav, filename="silence.wav")
    assert silent_res.summary_features.is_silent is True
    assert silent_res.predictions == []
    assert silent_res.recording_summary.total_predictions == 0


def test_yamnet_window_timestamp_offsets_and_route_upload(tmp_path: Path) -> None:
    """Multi-segment audio preserves global timestamp offsets and works via FastAPI handler."""
    if not (YAMNET_MODEL.is_file() and YAMNET_CLASS_MAP.is_file()):
        pytest.skip("Local YAMNet assets not present")

    dog_wav = SAMPLE_AUDIO_DIR / "dog_bark.wav"
    if not dog_wav.is_file():
        pytest.skip("Sample dog_bark.wav not present")

    settings = Settings(
        audio_analysis_mode="auto",
        yamnet_model_path=YAMNET_MODEL,
        yamnet_class_map_path=YAMNET_CLASS_MAP,
        audio_segment_duration_sec=2.0,
        sqlite_db_path=tmp_path / "test.db",
    )
    service = AudioService(settings=settings)
    status_res = audio_status(service=service)
    assert status_res.status == "ready_classifier"
    assert status_res.classifier_available is True

    upload = UploadFile(filename="dog_bark.wav", file=io.BytesIO(dog_wav.read_bytes()))
    res = asyncio.run(
        analyze_audio(
            file=upload,
            confidence_threshold=0.25,
            top_k=3,
            include_embeddings=False,
            service=service,
        )
    )
    assert res.segments_count == 3
    assert res.recording_summary.mean_embedding is None
    assert res.recording_summary.embedding_dim == 1024
    dog_events = [p for p in res.predictions if p.label in {"Dog", "Bow-wow", "Domestic animals, pets"}]
    assert dog_events
    assert all(p.metadata["start_sec"] >= 0.96 for p in dog_events)
    assert isinstance(service.engine.classifier, YamnetAudioClassifier)
