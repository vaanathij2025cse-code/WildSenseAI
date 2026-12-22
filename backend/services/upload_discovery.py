"""Read-only inference against the prepared pilot, with no observation persistence."""
import hashlib
import io
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

LOCK = threading.Lock()
LIMITS = {"image": 24, "audio": 64}
FORMATS = {".jpg":"JPEG", ".jpeg":"JPEG", ".png":"PNG", ".wav":"WAV", ".mp3":"MP3", ".flac":"FLAC"}


def decode(data, name, kind):
    fmt = FORMATS.get(Path(name).suffix.lower())
    if not data or not fmt:
        raise HTTPException(422, "Choose a non-empty JPEG, PNG, WAV, MP3 or FLAC file.")
    try:
        stream = io.BytesIO(data)
        if kind == "image":
            with Image.open(stream) as img:
                if img.format != fmt or getattr(img, "n_frames", 1) != 1 or min(img.size) < 16 or img.width*img.height > 24000000:
                    raise ValueError
                img.verify()
            stream.seek(0)
            with Image.open(stream) as img:
                img.load()
            stream.seek(0)
            return stream, False
        import soundfile as sf
        import librosa
        with sf.SoundFile(stream) as audio:
            if (audio.format != fmt or not 1 <= audio.channels <= 8 or not 4000 <= audio.samplerate <= 192000
                    or audio.frames < audio.samplerate*.1):
                raise ValueError
            x = audio.read(min(audio.frames, audio.samplerate*30), dtype="float32", always_2d=True).mean(axis=1)
            x = librosa.resample(x, orig_sr=audio.samplerate, target_sr=16000)
            if not np.isfinite(x).all():
                raise ValueError
            return x, audio.frames > audio.samplerate*30
    except (ValueError, OSError, RuntimeError, EOFError, SyntaxError, Image.DecompressionBombError, UnidentifiedImageError):
        raise HTTPException(422, "Invalid or damaged media. Check the file type, dimensions and recording length.") from None


@lru_cache(maxsize=2)
def detector(path):
    from ultralytics import YOLO
    if not path.is_file():
        raise FileNotFoundError
    return YOLO(str(path))


@lru_cache(maxsize=2)
def yamnet(path, labels):
    from backend.engines.yamnet_adapter import YamnetAudioClassifier
    model = YamnetAudioClassifier(path, labels)
    model.load()
    return model


def nearest(z, labels, vectors, catalog, digest, prefix=""):
    return sorted([dict(id=k, label=v, score=float(np.clip(z @ vectors[prefix+k], -1, 1)))
                   for k,v in labels.items() if catalog[k]["digest"] != digest],
                  key=lambda h:-h["score"])[:3]


def infer(settings, kind, data, name, catalog, labels, features, checkpoint):
    from backend.engines.representations import visual, unit, reload_model, mel
    source, truncated = decode(data, name, kind)
    digest = hashlib.sha256(data).hexdigest()
    output = dict(kind=kind, warnings=[], truncated=truncated, nearest=[], events=[])
    def search(z, prefix=""):
        return nearest(z, labels, features, catalog, digest, prefix)

    with LOCK:
        if kind == "image":
            z, detected = visual(detector(settings.yolo_model_path), source)
            output.update(nearest=search(z), detection=detected, model="YOLO11n layer 9", dimensions=len(z))
            if not detected["box"]:
                output["warnings"].append("No usable animal crop. Whole-frame matches may reflect scenery.")
        else:
            import librosa
            spec = mel(source)
            output.update(mel=(255*spec).astype(int).tolist(), hop=.01,
                          hz=librosa.mel_frequencies(n_mels=66, fmax=8000)[1:-1].tolist(),
                          model="YAMNet", dimensions=1024)
            if np.max(np.abs(source)) < 1e-6:
                output["warnings"].append("Silence. No meaningful comparison is available.")
                return output
            try:
                result = yamnet(settings.yamnet_model_path, settings.yamnet_class_map_path).infer_waveform(
                    source, 16000, confidence_threshold=0., top_k=1)
                output.update(nearest=search(unit(result.embeddings.mean(axis=0))),
                              events=[dict(label=p.label, confidence=p.confidence,
                                           start=p.metadata["start_sec"]) for p in result.predictions])
                if output["nearest"] and output["nearest"][0]["label"] == "noise":
                    output["warnings"].append("Closest reference is environmental noise. Check for masking.")
            except Exception:
                output["warnings"].append("YAMNet comparison unavailable. Check local model assets and signal quality.")
            try:
                output["masked"] = search(reload_model(checkpoint).vector(source), "ssl_")
            except Exception:
                output["warnings"].append("Masked Mel comparison unavailable. Check the local checkpoint.")
    return output
