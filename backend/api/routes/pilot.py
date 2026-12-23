"""Local, read-only discovery laboratory using the prepared pilot."""
import json
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.core.config import Settings, get_settings
from backend.engines.dataset_engine import DatasetError, safe_path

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
    from backend.services.observation_service import _model_availability_snapshot
    weights = {k:v["available"] for k,v in _model_availability_snapshot(settings).items()}
    package = settings.speciesnet_model_path
    worker = settings.speciesnet_python_path.is_file() and settings.speciesnet_enabled
    weights["megadetector"] = worker and any(package.glob("*MegaDetector*.pt"))
    weights["speciesnet"] = worker and weights["speciesnet"] and any(package.glob("always_crop*.pt"))
    counts = {}
    media_ready = False
    if (root / "catalog.json").is_file():
        try:
            items = load(root / "catalog.json")
            counts = {kind: sum(r["kind"] == kind for r in items.values()) for kind in ("image", "audio")}
            media_ready = all(counts.values()) and all(
                safe_path(settings.datasets_dir, row["path"]).is_file() for row in items.values())
        except (HTTPException, DatasetError, KeyError, AttributeError, TypeError):
            # A broken pilot must not hide independent model availability.
            counts = {}
    candidates = None
    if (settings.project_root / "evaluation/results/discovery_clusters.json").exists():
        candidates = sum(p["decision"]=="potentially_unfamiliar_biology"
                         for group in report(settings,"clusters").values() for p in group["points"])
    return dict(ready=media_ready and all((root / name).is_file() for name in
                         ("features.npz", "catalog.json", "masked-mel-v1.pt")),
                models=weights, counts=counts, candidates=candidates,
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


@router.post("/query/{kind}")
def query_upload(kind: Literal["audio", "image"], file: UploadFile, settings: Settings = Depends(get_settings)):
    from backend.services.upload_discovery import infer, LIMITS
    limit = LIMITS[kind]*1024*1024
    try:
        data = file.file.read(limit+1)
    finally:
        file.file.close()
    if len(data) > limit:
        raise HTTPException(413, f"Maximum {kind} size is {LIMITS[kind]} MiB.")
    root = pilot(settings)
    index = root / "features.npz"
    try:
        return infer(settings, kind, data, file.filename or "", load(root / "catalog.json"),
                     report(settings,"clusters")[kind]["references"], vectors(index,index.stat().st_mtime_ns),
                     root / "masked-mel-v1.pt")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, "Reference comparison unavailable. Restore local weights and pilot index.") from exc


@router.get("/demo")
def demo(settings: Settings = Depends(get_settings)):
    items = load(pilot(settings) / "catalog.json")
    examples = []
    for prefix, title in [("e03ef47b1a88","Giraffe camera trap"), ("fb01aebace1c","Indian Peafowl call"),
                          ("17947b540724","Rain and background noise"), ("1329cf69681c","Reference holdout · zebra")]:
        key = next((k for k in items if k.startswith(prefix)), None)
        if key:
            try:
                row, path = source(settings, key)
                examples.append(dict(id=key, title=title, kind=row["kind"], extension=path.suffix))
            except HTTPException:
                continue
    return examples
