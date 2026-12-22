"""Local import and atomic publication of a verified research corpus."""

import json
from pathlib import Path

from backend.core.config import Settings
from backend.engines.adaption_dataset import locate, validate
from backend.engines.research_index import (
    CHALLENGE, INDEX, RECEIPT, Corpus, ResearchIndex, checksum, current, save_json,
)
from backend.schemas.research import ChallengeReport, DatasetQuality, Provenance
from backend.services.research_evaluation import challenges, evaluate

REPORT = "adaption_retrieval_evaluation.json"


def prepare(settings: Settings, source: Path | None = None, confirm_adaption: bool = False) -> Corpus:
    directory = settings.adaption_dataset_dir
    output = settings.adaption_evaluation_path.parent
    path = locate(directory, source)
    if not path and (directory / RECEIPT).exists():
        previous = json.loads((directory / RECEIPT).read_bytes()).get("source")
        if previous and Path(previous).is_file():
            path = locate(directory, Path(previous))
    quality, rows = DatasetQuality(), []
    provenance = Provenance(threshold=settings.research_min_similarity, challenge_sha256=checksum(CHALLENGE))
    index = None
    if path:
        quality, rows = validate(path, [c["query"] for c in challenges()])
        provenance.source_filename = path.name
        provenance.sha256 = quality.sha256
        previous = current(settings).provenance
        confirmed = confirm_adaption or (previous.verified and previous.sha256 == quality.sha256)
        provenance.origin = "operator_confirmed_adaption" if confirmed else "unverified"
        provenance.status = "No usable records in export"
        if rows:
            provenance.status = "Origin unverified. Confirm the Adaption AI export before use."
            provenance.indexed_rows = len(rows)
            index = ResearchIndex.build(rows)
            index.save(directory / INDEX, provenance)
            index = ResearchIndex.read(directory / INDEX, provenance)
            if checksum(path) != quality.sha256:
                raise ValueError("Source changed during import")
            if confirmed:
                provenance.verified = True
                provenance.status = "Adaption AI export verified locally"
    corpus = Corpus(provenance, quality, index if provenance.verified else None)
    report = evaluate(corpus)
    save_json(output / "adaption_dataset_quality.json", quality.model_dump())
    save_json(output / "adaption_integration_status.json", provenance.model_dump())
    save_json(output / REPORT, report.model_dump())
    save_json(directory / RECEIPT, {
        "source": str(path) if path else None, "index_sha256": checksum(directory / INDEX) if index else None,
        "quality": quality.model_dump(), "provenance": provenance.model_dump(),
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
