"""Audio validation, decoding, preprocessing, segmentation, and feature extraction."""

from __future__ import annotations

import io
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from backend.core.exceptions import InvalidMediaError
from backend.schemas.audio import AcousticFeatures, AudioMetadata

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".flac"})
_EXT_TO_SF_FORMAT: dict[str, str] = {
    ".wav": "WAV",
    ".mp3": "MP3",
    ".flac": "FLAC",
}


@dataclass(slots=True)
class PreprocessedAudio:
    """Mono waveform paired with unnormalized raw samples and decoding metadata."""

    samples: np.ndarray
    metadata: AudioMetadata
    raw_samples: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.raw_samples is None:
            self.raw_samples = self.samples


@dataclass(slots=True)
class AudioSegment:
    """Fixed-duration slice of a preprocessed mono waveform."""

    segment_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    samples: np.ndarray
    raw_samples: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.raw_samples is None:
            self.raw_samples = self.samples


def get_supported_audio_extensions() -> list[str]:
    """Return supported audio extensions enabled by the installed libsndfile backend."""
    available = {fmt.upper() for fmt in sf.available_formats().keys()}
    supported = [
        ext for ext, sf_fmt in sorted(_EXT_TO_SF_FORMAT.items()) if sf_fmt in available
    ]
    return supported or [".wav"]


def validate_audio_extension(filename: str | Path) -> str:
    """Validate that the audio filename uses a supported WAV, MP3, or FLAC extension."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise InvalidMediaError(f"Unsupported audio format '{ext or 'none'}'. Allowed: {allowed}")

    available = {fmt.upper() for fmt in sf.available_formats().keys()}
    required_fmt = _EXT_TO_SF_FORMAT[ext]
    if required_fmt not in available:
        raise InvalidMediaError(
            f"Decoder for '{ext}' ({required_fmt}) is not available in the current runtime."
        )
    return ext


def _decode_raw_audio(data: bytes, ext: str, filename: str) -> tuple[np.ndarray, int]:
    """Decode audio bytes via soundfile with a temporary-file librosa fallback."""
    try:
        audio, sample_rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return audio, int(sample_rate)
    except Exception as sf_exc:
        # Some MP3 bitstreams may require path-based decoding via librosa/audioread.
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
            tmp_file.write(data)
            tmp_path = Path(tmp_file.name)
        try:
            loaded, sample_rate = librosa.load(str(tmp_path), sr=None, mono=False)
            if loaded.ndim == 1:
                audio = loaded[:, np.newaxis].astype(np.float32, copy=False)
            else:
                audio = loaded.T.astype(np.float32, copy=False)
            return audio, int(sample_rate)
        except Exception as fallback_exc:
            raise InvalidMediaError(
                f"Failed to decode audio file '{filename}': {sf_exc}"
            ) from fallback_exc
        finally:
            tmp_path.unlink(missing_ok=True)


def decode_audio_bytes(
    data: bytes,
    filename: str = "audio.wav",
    *,
    target_sample_rate: int = 16000,
    normalize: bool = True,
) -> PreprocessedAudio:
    """Validate, decode, convert to mono, resample, and normalize audio bytes."""
    if target_sample_rate < 1000:
        raise ValueError("target_sample_rate must be >= 1000 Hz")

    ext = validate_audio_extension(filename)
    if not data:
        raise InvalidMediaError("Uploaded audio file is empty.")
    # A WAV needs at least the RIFF identifier, chunk size and WAVE identifier.
    # A truncated header can leave audioread's temporary file locked on Windows.
    if ext == ".wav" and len(data) < 12:
        raise InvalidMediaError("Uploaded WAV header is incomplete.")

    raw_audio, original_sr = _decode_raw_audio(data, ext, filename)
    if original_sr <= 0 or raw_audio.size == 0 or raw_audio.shape[0] == 0:
        raise InvalidMediaError(f"Audio file '{filename}' contains no readable audio samples.")

    if not np.all(np.isfinite(raw_audio)):
        raise InvalidMediaError(f"Audio file '{filename}' contains non-finite sample values.")

    original_channels = int(raw_audio.shape[1]) if raw_audio.ndim == 2 else 1
    if raw_audio.ndim == 2 and original_channels > 1:
        mono = np.mean(raw_audio, axis=1, dtype=np.float32)
        mono_converted = True
    else:
        mono = raw_audio.reshape(-1).astype(np.float32, copy=False)
        mono_converted = False

    if original_sr != target_sample_rate:
        mono = librosa.resample(
            mono, orig_sr=original_sr, target_sr=target_sample_rate
        ).astype(np.float32, copy=False)

    if mono.size == 0:
        raise InvalidMediaError(f"Audio file '{filename}' produced zero samples after resampling.")

    raw_samples = mono.astype(np.float32, copy=True)
    processed_samples = raw_samples
    did_normalize = False
    if normalize:
        peak = float(np.max(np.abs(raw_samples)))
        if peak > 1e-8:
            processed_samples = (raw_samples / peak).astype(np.float32, copy=False)
            did_normalize = True

    total_samples = int(raw_samples.shape[0])
    duration_sec = round(total_samples / float(target_sample_rate), 4)

    metadata = AudioMetadata(
        filename=Path(filename).name,
        format=ext.lstrip("."),
        original_sample_rate_hz=original_sr,
        target_sample_rate_hz=target_sample_rate,
        original_channels=original_channels,
        mono_converted=mono_converted,
        normalized=did_normalize,
        duration_sec=duration_sec,
        total_samples=total_samples,
    )
    return PreprocessedAudio(
        samples=processed_samples,
        metadata=metadata,
        raw_samples=raw_samples,
    )


def load_audio_file(
    audio_path: Path,
    *,
    target_sample_rate: int = 16000,
    normalize: bool = True,
) -> PreprocessedAudio:
    """Load and preprocess a local WAV, MP3, or FLAC audio file."""
    if not audio_path.is_file():
        raise InvalidMediaError(f"Audio file does not exist: {audio_path}")
    validate_audio_extension(audio_path)
    return decode_audio_bytes(
        audio_path.read_bytes(),
        filename=audio_path.name,
        target_sample_rate=target_sample_rate,
        normalize=normalize,
    )


def decode_native_mono_audio(
    data: bytes,
    filename: str = "audio.wav",
) -> tuple[np.ndarray, int, AudioMetadata]:
    """Decode WAV/MP3/FLAC bytes to unnormalized mono float32 at the original sample rate."""
    ext = validate_audio_extension(filename)
    if not data:
        raise InvalidMediaError("Uploaded audio file is empty.")

    raw_audio, original_sr = _decode_raw_audio(data, ext, filename)
    if original_sr <= 0 or raw_audio.size == 0 or raw_audio.shape[0] == 0:
        raise InvalidMediaError(f"Audio file '{filename}' contains no readable audio samples.")

    if not np.all(np.isfinite(raw_audio)):
        raise InvalidMediaError(f"Audio file '{filename}' contains non-finite sample values.")

    original_channels = int(raw_audio.shape[1]) if raw_audio.ndim == 2 else 1
    if raw_audio.ndim == 2 and original_channels > 1:
        mono = np.mean(raw_audio, axis=1, dtype=np.float32)
        mono_converted = True
    else:
        mono = raw_audio.reshape(-1).astype(np.float32, copy=False)
        mono_converted = False

    total_samples = int(mono.shape[0])
    metadata = AudioMetadata(
        filename=Path(filename).name,
        format=ext.lstrip("."),
        original_sample_rate_hz=original_sr,
        target_sample_rate_hz=original_sr,
        original_channels=original_channels,
        mono_converted=mono_converted,
        normalized=False,
        duration_sec=round(total_samples / float(original_sr), 4),
        total_samples=total_samples,
    )
    return np.ascontiguousarray(mono, dtype=np.float32), original_sr, metadata


def segment_audio(
    samples: np.ndarray,
    sample_rate: int,
    segment_duration_sec: float = 5.0,
    *,
    raw_samples: np.ndarray | None = None,
) -> list[AudioSegment]:
    """Split a mono waveform into consecutive segments with start/end timestamps."""
    if segment_duration_sec <= 0.0:
        raise ValueError("segment_duration_sec must be > 0")
    if samples.size == 0:
        return []

    raw_ref = raw_samples if raw_samples is not None else samples
    segment_samples = max(1, int(round(segment_duration_sec * sample_rate)))
    total_samples = int(samples.shape[0])
    segments: list[AudioSegment] = []

    for idx, start in enumerate(range(0, total_samples, segment_samples)):
        end = min(total_samples, start + segment_samples)
        chunk = samples[start:end]
        raw_chunk = raw_ref[start:end]
        start_sec = round(start / float(sample_rate), 4)
        end_sec = round(end / float(sample_rate), 4)
        duration_sec = round((end - start) / float(sample_rate), 4)
        segments.append(
            AudioSegment(
                segment_index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                duration_sec=duration_sec,
                samples=chunk,
                raw_samples=raw_chunk,
            )
        )

    return segments


def _safe_float(value: float, digits: int = 6) -> float:
    """Convert numpy/python float to a finite JSON-safe rounded float."""
    scalar = float(value)
    if not math.isfinite(scalar):
        return 0.0
    return round(scalar, digits)


def _safe_float_list(values: np.ndarray, digits: int = 4) -> list[float]:
    """Convert a 1D numpy array to a finite JSON-safe float list."""
    cleaned = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return [round(float(v), digits) for v in cleaned.tolist()]


def extract_acoustic_features(
    samples: np.ndarray,
    sample_rate: int,
    *,
    raw_samples: np.ndarray | None = None,
    n_mfcc: int = 13,
    n_mels: int = 40,
    silence_rms_threshold: float = 1e-4,
) -> AcousticFeatures:
    """Extract MFCC, Mel spectrogram, RMS energy, ZCR, and spectral centroid features."""
    if samples.size == 0:
        raise InvalidMediaError("Cannot extract features from an empty audio segment.")

    signal = samples.astype(np.float32, copy=False)
    energy_signal = (
        raw_samples.astype(np.float32, copy=False) if raw_samples is not None else signal
    )
    duration_sec = round(signal.shape[0] / float(sample_rate), 4)

    # Measure silence and absolute energy on the original unnormalized waveform.
    frame_len = min(2048, max(64, int(energy_signal.shape[0])))
    hop_len = max(16, frame_len // 4)

    rms_frames = librosa.feature.rms(y=energy_signal, frame_length=frame_len, hop_length=hop_len)[0]
    rms_mean = _safe_float(np.mean(rms_frames), 6)
    rms_max = _safe_float(np.max(rms_frames), 6)

    zcr_frames = librosa.feature.zero_crossing_rate(
        y=energy_signal, frame_length=frame_len, hop_length=hop_len
    )[0]
    zcr_mean = max(0.0, min(1.0, _safe_float(np.mean(zcr_frames), 6)))
    zcr_max = max(0.0, min(1.0, _safe_float(np.max(zcr_frames), 6)))

    is_silent = rms_mean <= silence_rms_threshold and rms_max <= (silence_rms_threshold * 2.0)

    # Zero-pad short clips safely so STFT-based spectral features never fail on < n_fft inputs.
    n_fft = min(2048, max(512, 2 ** int(np.ceil(np.log2(max(16, int(signal.shape[0])))))))
    stft_hop = max(64, n_fft // 4)
    stft_signal = (
        np.pad(signal, (0, n_fft - signal.shape[0]), mode="constant")
        if signal.shape[0] < n_fft
        else signal
    )

    mel_power = librosa.feature.melspectrogram(
        y=stft_signal,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=stft_hop,
        n_mels=n_mels,
        power=2.0,
    )
    mel_ref = max(float(np.max(mel_power)), 1e-10)
    mel_db = librosa.power_to_db(mel_power, ref=mel_ref, top_db=80.0)
    mel_db = np.nan_to_num(mel_db, nan=-80.0, posinf=0.0, neginf=-80.0)

    mfcc = librosa.feature.mfcc(
        S=mel_db,
        sr=sample_rate,
        n_mfcc=n_mfcc,
    )
    mfcc_mean = _safe_float_list(np.mean(mfcc, axis=1), 4)
    mfcc_std = _safe_float_list(np.std(mfcc, axis=1), 4)

    mel_band_means = _safe_float_list(np.mean(mel_db, axis=1), 4)

    centroid = librosa.feature.spectral_centroid(
        y=stft_signal,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=stft_hop,
    )[0]
    centroid_mean = 0.0 if is_silent else max(0.0, _safe_float(np.mean(centroid), 2))
    centroid_max = 0.0 if is_silent else max(0.0, _safe_float(np.max(centroid), 2))

    return AcousticFeatures(
        duration_sec=duration_sec,
        rms_mean=rms_mean,
        rms_max=rms_max,
        zcr_mean=zcr_mean,
        zcr_max=zcr_max,
        spectral_centroid_mean_hz=centroid_mean,
        spectral_centroid_max_hz=centroid_max,
        mfcc_mean=mfcc_mean,
        mfcc_std=mfcc_std,
        mel_band_means_db=mel_band_means,
        mel_db_min=_safe_float(np.min(mel_db), 4),
        mel_db_max=_safe_float(np.max(mel_db), 4),
        mel_db_mean=_safe_float(np.mean(mel_db), 4),
        n_mfcc=n_mfcc,
        n_mels=n_mels,
        is_silent=is_silent,
    )
