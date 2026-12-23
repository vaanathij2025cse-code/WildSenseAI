"""Local import and atomic publication of one or more verified research corpora."""

import json
import os
import tempfile
from pathlib import Path

from backend.core.config import Settings
from backend.engines.adaption_dataset import locate_all, validate_many
from backend.engines.research_index import (
    CHALLENGE, INDEX, RECEIPT, Corpus, ResearchIndex, checksum, current, save_json,
)
from backend.schemas.research import ChallengeReport, DatasetQuality, Provenance, SourceProvenance
from backend.services.research_evaluation import challenges, evaluate

REPORT = "adaption_retrieval_evaluation.json"


def _previous_sources(directory: Path) -> list[Path]:
    receipt_path = directory / RECEIPT
    if not receipt_path.is_file():
        return []
    try:
        receipt = json.loads(receipt_path.read_bytes())
    except (OSError, ValueError):
        return []
    items = receipt.get("sources")
    if isinstance(items, list) and items:
        paths = [Path(entry["path"]) for entry in items if isinstance(entry, dict) and entry.get("path")]
        if paths and all(p.is_file() for p in paths):
            return paths
    single = receipt.get("source")
    if single and Path(single).is_file():
        return [Path(single)]
    return []


def prepare(
    settings: Settings,
    source: Path | None = None,
    confirm_adaption: bool = False,
    *,
    sources: list[Path] | None = None,
) -> Corpus:
    directory = settings.adaption_dataset_dir
    output = settings.adaption_evaluation_path.parent
    explicit = list(sources) if sources else ([source] if source else None)
    paths = locate_all(directory, explicit)
    if not paths and not explicit:
        prev_paths = _previous_sources(directory)
        if prev_paths:
            paths = locate_all(directory, prev_paths)
    quality, rows = DatasetQuality(), []
    provenance = Provenance(threshold=settings.research_min_similarity, challenge_sha256=checksum(CHALLENGE))
    index = None
    index_sha256 = None
    if paths:
        quality, rows = validate_many(paths, [c["query"] for c in challenges()])
        provenance.source_filename = quality.source_filename
        provenance.sha256 = quality.sha256
        previous = current(settings).provenance
        confirmed_shas = {s.sha256 for s in previous.sources if s.verified}
        if previous.verified and previous.sha256:
            confirmed_shas.add(previous.sha256)
        per_source_confirmed = [
            confirm_adaption or (src.sha256 in confirmed_shas) for src in quality.sources
        ]
        confirmed = confirm_adaption or (
            previous.verified and previous.sha256 == quality.sha256
        ) or (bool(per_source_confirmed) and all(per_source_confirmed))
        provenance.origin = "operator_confirmed_adaption" if confirmed else "unverified"
        provenance.sources = [
            SourceProvenance(
                source_filename=src.source_filename,
                sha256=src.sha256,
                total_rows=src.total_rows,
                accepted_rows=src.accepted_rows,
                rejected_rows=src.rejected_rows,
                duplicate_rows=src.duplicate_rows,
                indexed_rows=src.accepted_rows if rows else 0,
                origin="operator_confirmed_adaption" if is_conf else "unverified",
                verified=bool(rows and is_conf),
            )
            for src, is_conf in zip(quality.sources, per_source_confirmed)
        ]
        provenance.status = "No usable records in export"
        if rows:
            provenance.status = "Origin unverified. Confirm the Adaption AI export before use."
            provenance.indexed_rows = len(rows)
            index = ResearchIndex.build(rows)
            directory.mkdir(parents=True, exist_ok=True)
            # Stage and validate the new index before touching the active index file.
            stage_fd, stage_name = tempfile.mkstemp(dir=directory, prefix=".adaption_tfidf_", suffix=".json")
            os.close(stage_fd)
            stage_path = Path(stage_name)
            try:
                index.save(stage_path, provenance)
                index = ResearchIndex.read(stage_path, provenance)
                expected = {src.source_filename: src.sha256 for src in quality.sources}
                for p in paths:
                    if checksum(p) != expected.get(p.name):
                        raise ValueError(f"Source changed during import: {p.name}")
                index_sha256 = checksum(stage_path)
                os.replace(stage_path, directory / INDEX)
            except Exception:
                if stage_path.exists():
                    stage_path.unlink()
                raise
            if confirmed:
                provenance.verified = True
                count = len(paths)
                provenance.status = (
                    "Adaption AI export verified locally"
                    if count == 1
                    else f"{count} Adaption AI exports verified locally"
                )
    corpus = Corpus(provenance, quality, index if provenance.verified else None)
    if not rows and any(path.is_file() for path in (
        output / REPORT, output / "adaption_dataset_quality.json",
        output / "adaption_integration_status.json", directory / RECEIPT,
    )):
        # Keep saved evidence and its receipt intact on a source-only installation.
        return corpus
    report = evaluate(corpus)
    save_json(output / "adaption_dataset_quality.json", quality.model_dump())
    save_json(output / "adaption_integration_status.json", provenance.model_dump())
    save_json(output / REPORT, report.model_dump())
    save_json(directory / RECEIPT, {
        "source": str(paths[0]) if len(paths) == 1 else None,
        "sources": [
            {"path": str(p), "source_filename": src.source_filename, "sha256": src.sha256}
            for p, src in zip(paths, quality.sources)
        ],
        "index_sha256": index_sha256,
        "quality": quality.model_dump(),
        "provenance": provenance.model_dump(),
    })
    return corpus


def read_evaluation(settings: Settings) -> ChallengeReport | None:
    path = settings.adaption_evaluation_path.parent / REPORT
    if not path.is_file():
        return None
    try:
        report = ChallengeReport.model_validate_json(path.read_bytes())
        live = current(settings).provenance
        if (report.threshold != live.threshold or report.challenge_sha256 != checksum(CHALLENGE) or
                report.dataset_sha256 != live.sha256 or
                (report.assisted.status == "evaluated") != live.verified):
            return None
        return report
    except (OSError, ValueError):
        return None
