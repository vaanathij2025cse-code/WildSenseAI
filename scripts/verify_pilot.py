"""Offline reference-only smoke test for the acquired pilot. Never fits a threshold."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", YOLO_OFFLINE="true",
                      HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9")

from backend.core.config import Settings
from backend.engines.clustering_engine import AcousticClusteringEngine
from backend.engines.dataset_engine import safe_path
from backend.engines.embedding_engine import EmbeddingEngine
from backend.engines.fusion_engine import get_fusion_engine
from backend.engines.similarity_engine import AcousticSimilarityEngine
from backend.schemas.analytics import ClusterRequest, EmbeddingRecord, SimilarityRequest
from backend.schemas.fusion import FusionRequest
from backend.services.audio_service import AudioService
from backend.services.birdnet_service import BirdNetService
from backend.services.dataset_service import DatasetService
from backend.services.vision_service import VisionService
from backend.services.wildlife_service import WildlifeService


def main():
    settings = Settings.from_env()
    catalog = DatasetService(settings).validate()
    if catalog.path != "pilot/manifest.jsonl" or not catalog.plan:
        raise SystemExit("Import and split the reviewed pilot first")
    refs = [s for s in catalog.rows if s.split == "reference" and not s.errors]
    results = {"partition": "reference", "audio": [], "vision": []}

    def run(call, record):
        start = perf_counter()
        result = call()
        record["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
        record["warnings"] = getattr(result, "warnings", [])
        return result

    def read(sample):
        return safe_path(settings.datasets_dir, sample.relative_path).read_bytes()

    audio = AudioService(settings)
    records = []
    clip = next(s for s in refs if s.source_record_id == "Pavo+cristatus.wav")
    bird = results["birdnet"] = {"source": clip.source_record_id}
    response = run(lambda: BirdNetService(settings).analyze_audio_bytes(
        read(clip), filename=clip.source_record_id), bird)
    bird.update(model=response.model_name, predictions=[p.model_dump() for p in response.predictions[:5]])
    print(bird, flush=True)
    for sample in refs:
        if sample.modality != "audio" or not sample.relative_path.endswith(".wav"):
            continue
        row = {"source": sample.source_record_id, "model": "YAMNet"}
        result = run(lambda: audio.analyze_audio_bytes(
            read(sample), filename=sample.source_record_id, analysis_mode="yamnet",
            include_embeddings=True), row)
        summary = result.recording_summary
        row.update(top=[(s.label, s.max_confidence) for s in summary.top_sounds[:3]],
                   dimensions=summary.embedding_dim)
        results["audio"].append(row)
        if summary.mean_embedding:
            records.append(EmbeddingRecord(source=sample.source_record_id, vector=summary.mean_embedding))

    engine = EmbeddingEngine(settings.sqlite_db_path)
    similarity = results["similarity"] = {"query": clip.source_record_id}
    query = next(r for r in records if r.source == clip.source_record_id)
    matches = run(lambda: AcousticSimilarityEngine(engine).search(
        SimilarityRequest(query_embedding=query, query_source=query.source,
                          reference_embeddings=records, top_k=3)), similarity)
    similarity["nearest"] = [(m.source, m.similarity_score) for m in matches.matches]
    clusters = results["clustering"] = {}
    result = run(lambda: AcousticClusteringEngine(engine).cluster(ClusterRequest(embeddings=records)), clusters)
    clusters.update(points=result.total_points, clusters=result.cluster_count,
                    outliers=result.noise_count, eps=result.eps, min_samples=result.min_samples)
    print(similarity, clusters, flush=True)
    vision, wildlife = VisionService(settings), WildlifeService(settings)
    events = []
    for name in ("giraffe", "impala", "cape buffalo"):
        sample = next(s for s in refs if s.common_name == name)
        data = read(sample)
        for service, model in [(vision, "YOLO11n"), (wildlife, "MegaDetector v5a + SpeciesNet 4.0.3a")]:
            row = {"source": sample.source_record_id, "model": model}
            result = run(lambda: service.analyze_image_bytes(
                data, filename=Path(sample.relative_path).name, save_annotated=False), row)
            row["predictions"] = [(d.label, d.species, d.confidence) for d in result.detections]
            if service is wildlife and not events and result.detections:
                events = result.detections
                results["fusion_image"] = sample.source_record_id
            results["vision"].append(row)
            print(row, flush=True)
    if not events or not response.detection_events:
        raise SystemExit("Missing visual or bird events")
    fusion = results["fusion"] = {"pairing": "independent sources, no shared session"}
    fused = run(lambda: get_fusion_engine(settings).fuse(
        FusionRequest(events=events + response.detection_events)), fusion)
    fusion.update(relationships=fused.relationship_counts, inputs=fused.total_input_events)
    print(fusion, flush=True)
    path = ROOT / "evaluation/results/pilot_inference.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
