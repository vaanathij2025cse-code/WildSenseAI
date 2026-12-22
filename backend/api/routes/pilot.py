"""Local, read-only discovery laboratory using the prepared pilot."""
import json
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.core.config import Settings, get_settings
from backend.engines.dataset_engine import safe_path

router = APIRouter()


@lru_cache(maxsize=12)
def cached(path, stamp):
    return json.loads(path.read_bytes())


def load(path):
    try:
        return cached(path, path.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "Prepare the discovery pilot first") from exc


def report(settings, name):
    return load(settings.project_root / "evaluation/results" / f"discovery_{name}.json")


def pilot(settings):
    return settings.project_root / "outputs/discovery_v2"


@router.get("/representation-status")
def status(settings: Settings = Depends(get_settings)):
    root = pilot(settings)
    return dict(ready=all((root / name).is_file() for name in
                         ("features.npz", "catalog.json", "masked-mel-v1.pt")),
                version="pilot-v2", dimensions={"masked_mel":128, "yamnet":1024, "yolo11n":256})


@router.get("/clusters")
def clusters(kind: Literal["audio", "image"], settings: Settings = Depends(get_settings)):
    return report(settings, "clusters")[kind]


@router.get("/robustness")
def robustness(settings: Settings = Depends(get_settings)):
    return report(settings, "robustness")


@router.get("/evaluation")
def evaluation(settings: Settings = Depends(get_settings)):
    return {key: report(settings, key) for key in ("training", "recognition", "visual")}


class Query(BaseModel):
    sample_id: str = Field(pattern="^[0-9a-f]{64}$")
    k: int = Field(default=3, ge=1, le=12)


def source(settings, key):
    from hashlib import file_digest
    row = load(pilot(settings) / "catalog.json").get(key)
    if not row:
        raise HTTPException(404, "Unknown pilot sample")
    path = safe_path(settings.datasets_dir, row["path"])
    if not path.is_relative_to((settings.datasets_dir / "pilot/media").resolve()) or not path.is_file():
        raise HTTPException(404, "Pilot media unavailable")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != row["digest"]:
            raise HTTPException(409, "Pilot file changed")
    return row, path


@router.get("/pilot-media/{key}")
def media(key: str, settings: Settings = Depends(get_settings)):
    return FileResponse(source(settings, key)[1])


@lru_cache(maxsize=1)
def vectors(path, stamp):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def matches(settings, q, kind):
    row, path = source(settings, q.sample_id)
    if row["kind"] != kind:
        raise HTTPException(422, "Embedding spaces differ")
    idx = pilot(settings) / "features.npz"
    if not idx.is_file():
        raise HTTPException(503, "Prepare embeddings first")
    features = vectors(idx, idx.stat().st_mtime_ns)
    labels = report(settings, "clusters")[kind]["references"]
    def top(prefix):
        return sorted([dict(id=k, label=v, score=float(features[prefix+k] @ features[prefix+q.sample_id]))
                       for k,v in labels.items() if k != q.sample_id], key=lambda h:-h["score"])[:q.k]
    output = dict(nearest=top(""))
    advice = settings.project_root / "evaluation/results/adaption_project_examples.json"
    if advice.is_file():
        from backend.engines.research_index import current
        live = current(settings).provenance
        run = load(advice)
        if live.verified and live.sha256 == run["checksum"] and live.index_version == run["version"]:
            output["advice"] = run["examples"].get(q.sample_id)
    if kind == "audio":
        from backend.engines.representations import mel, waveform
        import librosa
        spec = mel(waveform(path))
        output.update(masked=top("ssl_"), events=row["events"], mel=(255*spec).astype(int).tolist(),
                      hz=librosa.mel_frequencies(n_mels=66, fmax=8000)[1:-1].tolist(), hop=.01)
    return output


@router.post("/acoustic-similarity")
def acoustic(query: Query, settings: Settings = Depends(get_settings)):
    return matches(settings, query, "audio")


@router.post("/visual-similarity")
def visual(query: Query, settings: Settings = Depends(get_settings)):
    return matches(settings, query, "image")
