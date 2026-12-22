"""Offline TF-IDF index. Persist only JSON data, never executable Python objects."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.core.config import Settings
from backend.engines.adaption_dataset import MAX_BYTES
from backend.engines.research_methods import METHODS, normalize, tags_for
from backend.schemas.research import Category, DatasetQuality, Example, Match, Provenance

INDEX = "adaption_tfidf.json"
RECEIPT = "adaption_import.json"
CHALLENGE = Path(__file__).resolve().parents[2] / "evaluation" / "research_challenge.json"


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")
    os.replace(f.name, path)


@dataclass
class ResearchIndex:
    examples: list[Example]
    vectorizer: TfidfVectorizer
    matrix: csr_matrix

    @classmethod
    def build(cls, rows: list[tuple[Example, str]]):
        examples = [row for row, _ in rows]
        tfidf = TfidfVectorizer(stop_words="english", max_features=40000, sublinear_tf=True)
        # No answer text or evaluation prompts in the vectorizer.
        matrix = tfidf.fit_transform(
            f"{doc} {' '.join(ex.tags)} {normalize(ex.category)}" for ex, doc in rows
        )
        return cls(examples, tfidf, matrix.tocsr())

    def save(self, path: Path, provenance: Provenance):
        save_json(path, {
            "version": provenance.index_version, "sha256": provenance.sha256,
            "examples": [ex.model_dump() for ex in self.examples],
            "vocabulary": {k: int(v) for k, v in self.vectorizer.vocabulary_.items()},
            "idf": self.vectorizer.idf_.tolist(),
            "data": self.matrix.data.tolist(), "indices": self.matrix.indices.tolist(),
            "indptr": self.matrix.indptr.tolist(),
        })

    @classmethod
    def read(cls, path: Path, provenance: Provenance):
        obj = json.loads(path.read_bytes())
        if obj["version"] != Provenance().index_version or obj["sha256"] != provenance.sha256:
            raise ValueError("Outdated index")
        examples = [Example.model_validate(x) for x in obj["examples"]]
        if len(examples) != provenance.indexed_rows or any(
            set(ex.actions) - METHODS.keys() for ex in examples
        ):
            raise ValueError("Invalid examples")
        vec = TfidfVectorizer(vocabulary=obj["vocabulary"], stop_words="english", sublinear_tf=True)
        vec.idf_ = np.asarray(obj["idf"])
        matrix = csr_matrix((obj["data"], obj["indices"], obj["indptr"]),
                            shape=(len(examples), len(obj["vocabulary"])))
        matrix.check_format(full_check=True)
        return cls(examples, vec, matrix)

    def search(self, query: str, category: Category | None, k: int, threshold: float,
               tags: set[str] | None = None, *, allow_field: bool = True) -> list[Match]:
        text = normalize(query)
        evidence = tags if tags is not None else tags_for(text)
        if not text:
            return []
        vector = self.vectorizer.transform([text])
        scores = cosine_similarity(vector, self.matrix)[0]
        hits = []
        seen = set()
        for i in np.argsort(-scores, kind="stable"):
            score = float(scores[i])
            if score < threshold or score <= 0:
                break
            row = self.examples[i]
            if category and row.category != category:
                continue
            row_media = set(row.tags) & {"audio", "image"}
            media = evidence & {"audio", "image"}
            if media and row_media and not media.intersection(row_media):
                continue
            if tags is not None and evidence and row.tags and not evidence.intersection(row.tags):
                continue
            methods = [m for m in row.actions if (m != "field" or allow_field)
                       and (m not in {"audio", "image"} or m in media or tags is None)]
            if not methods or not set(methods) - seen:
                continue
            seen.update(methods)
            hits.append(Match(record_id=row.record_id, category=row.category,
                              similarity=round(min(score, 1), 6), methods=[METHODS[m][1] for m in methods]))
            if len(hits) == k:
                break
        return hits


@dataclass
class Corpus:
    provenance: Provenance
    quality: DatasetQuality
    index: ResearchIndex | None = None


def _stamp(path: Path) -> tuple:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


@lru_cache(maxsize=4)
def _receipt(path: Path, stamp: tuple):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=3)
def _load(directory: Path, threshold: float, stamps: tuple) -> Corpus:
    receipt = _receipt(directory / RECEIPT, stamps[0])
    provenance = Provenance.model_validate(receipt["provenance"])
    provenance.threshold = threshold
    quality = DatasetQuality.model_validate(receipt["quality"])
    if provenance.challenge_sha256 != checksum(CHALLENGE):
        raise ValueError("Challenge changed")
    if not provenance.sha256:
        return Corpus(provenance, quality)
    source = Path(receipt["source"])
    if source.stat().st_size > MAX_BYTES or not (
        checksum(source) == provenance.sha256 == quality.sha256
    ):
        raise ValueError("Changed export")
    if provenance.indexed_rows:
        if checksum(directory / INDEX) != receipt["index_sha256"]:
            raise ValueError("Changed index")
        if provenance.verified and provenance.origin == "operator_confirmed_adaption":
            return Corpus(provenance, quality, ResearchIndex.read(directory / INDEX, provenance))
    provenance.verified = False
    return Corpus(provenance, quality)


def current(settings: Settings) -> Corpus:
    directory = settings.adaption_dataset_dir
    path = directory / RECEIPT
    threshold = settings.research_min_similarity
    if not path.exists():
        return Corpus(Provenance(threshold=threshold), DatasetQuality())
    try:
        stamp = _stamp(path)
        receipt = _receipt(path, stamp)
        paths = [CHALLENGE]
        if receipt["source"]:
            paths.append(Path(receipt["source"]))
        if receipt["index_sha256"]:
            paths.append(directory / INDEX)
        return _load(directory, threshold, (stamp, *map(_stamp, paths)))
    except (ValueError, OSError, TypeError, KeyError, IndexError, RecursionError):
        return Corpus(Provenance(status="Dataset or index changed. Run the importer again.",
                                 threshold=threshold), DatasetQuality())
