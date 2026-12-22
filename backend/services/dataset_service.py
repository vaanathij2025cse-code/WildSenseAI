"""Atomic dataset snapshots, separate from user observations and training data."""

import json
from collections import Counter
from dataclasses import dataclass

from backend.core.config import Settings
from backend.core.database import get_db_connection
from backend.engines.dataset_engine import (
    Annotation, DatasetError, prepare_splits, read_manifest, validate_rows,
)
from backend.schemas.dataset import (
    DatasetPage, DatasetQuality, DatasetSample, DatasetStatus, DatasetSummary,
    ImportRequest, Modality, Split, SplitRequest,
)


class CatalogConflict(DatasetError):
    """A newer snapshot would be overwritten or media changed on disk."""


@dataclass
class Catalog:
    revision: int
    path: str | None
    plan: SplitRequest | None
    rows: list[DatasetSample]
    annotations: list[Annotation]

    def status(self) -> DatasetStatus:
        eligible = sum(not row.errors for row in self.rows)
        return DatasetStatus(
            revision=self.revision, manifest_path=self.path, total=len(self.rows),
            eligible=eligible, ready=eligible > 0, split_plan=self.plan,
        )

    def summary(self) -> DatasetSummary:
        eligible = [row for row in self.rows if not row.errors]
        return DatasetSummary(
            **self.status().model_dump(),
            modalities=Counter(row.modality or "invalid" for row in self.rows),
            sources=Counter(row.source_dataset for row in self.rows if row.source_dataset),
            classes=Counter(row.scientific_name or row.biological_label or "unlabelled" for row in eligible),
            splits=Counter(row.split or "unassigned" for row in eligible),
            unique_hashes=len({row.sha256 for row in eligible}),
        )

    def quality(self) -> DatasetQuality:
        hashes = Counter(row.sha256 for row in self.rows if row.sha256)
        return DatasetQuality(
            revision=self.revision, invalid=sum(bool(row.errors) for row in self.rows),
            errors=Counter(e for row in self.rows for e in row.errors),
            warnings=Counter(w for row in self.rows for w in row.warnings),
            duplicate_groups=sum(n > 1 for n in hashes.values()),
            duplicate_rows=sum(n - 1 for n in hashes.values()),
        )

    def page(self, offset: int, limit: int, modality: Modality | None,
             split: Split | None, issues_only: bool) -> DatasetPage:
        matches = [s for s in self.rows if (not modality or s.modality == modality)
                   and (not split or s.split == split)
                   and (not issues_only or s.errors or s.warnings)]
        return DatasetPage(revision=self.revision, total=len(matches), items=matches[offset:offset + limit])


class DatasetService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def load(self, *, raw: bool = False) -> Catalog:
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            conn.execute("BEGIN")
            header = conn.execute("SELECT * FROM dataset_catalog WHERE id=1").fetchone()
            if not header:
                return Catalog(0, None, None, [], [])
            plan = SplitRequest.model_validate_json(header["plan_json"]) if header["plan_json"] else None
            rows = [DatasetSample.model_validate_json(r[0]) for r in conn.execute(
                "SELECT canonical_json FROM dataset_samples ORDER BY row_number"
            )]
            annotations = [json.loads(r[0]) for r in conn.execute(
                "SELECT annotation_json FROM dataset_samples ORDER BY row_number"
            )] if raw else []
            return Catalog(header["revision"], header["manifest_path"], plan, rows, annotations)

    def _save(self, catalog: Catalog) -> Catalog:
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute("SELECT revision FROM dataset_catalog WHERE id=1").fetchone()
            if (current[0] if current else 0) != catalog.revision:
                raise CatalogConflict("Catalogue changed. Refresh before retrying")
            conn.execute("DELETE FROM dataset_samples")
            conn.executemany(
                "INSERT INTO dataset_samples(row_number,canonical_json,annotation_json) VALUES(?,?,?)",
                ((row.row_number, row.model_dump_json(), json.dumps(raw, allow_nan=False))
                 for row, raw in zip(catalog.rows, catalog.annotations, strict=True)),
            )
            conn.execute(
                "INSERT OR REPLACE INTO dataset_catalog(id,revision,manifest_path,plan_json) VALUES(1,?,?,?)",
                (catalog.revision + 1, catalog.path, catalog.plan.model_dump_json() if catalog.plan else None),
            )
            conn.commit()
        catalog.revision += 1
        return catalog

    def import_manifest(self, request: ImportRequest) -> Catalog:
        old = self.load(raw=True)
        annotations = read_manifest(self.settings, request.manifest_path)
        rows = validate_rows(self.settings, request.manifest_path, annotations)
        if old.path == request.manifest_path and old.annotations == annotations and self._unchanged(old, rows):
            return old
        if old.revision and request.replace_revision != old.revision:
            raise CatalogConflict("Replacement requires replace_revision matching the current catalogue")
        return self._save(Catalog(old.revision, request.manifest_path, None, rows, annotations))

    @staticmethod
    def _unchanged(old: Catalog, rows: list[DatasetSample]) -> bool:
        return rows == [row.model_copy(update={"split": None, "evaluation_group": None})
                        for row in old.rows]

    def validate(self) -> Catalog:
        catalog = self.load(raw=True)
        if not catalog.path:
            return catalog
        rows = validate_rows(self.settings, catalog.path, catalog.annotations)
        for row, previous in zip(rows, catalog.rows, strict=True):
            if ("media_changed" in previous.errors
                    or previous.sha256 and previous.sha256 != row.sha256):
                row.errors.append("media_changed")
        if self._unchanged(catalog, rows):
            return catalog
        catalog.rows, catalog.plan = rows, None
        return self._save(catalog)

    def split(self, request: SplitRequest) -> Catalog:
        catalog = self.validate()
        if any("media_changed" in row.errors for row in catalog.rows):
            raise CatalogConflict("Media changed. Review files and explicitly reimport before splitting")
        plan = prepare_splits(catalog.rows, request)
        if plan == catalog.plan:
            return catalog
        catalog.plan = plan
        return self._save(catalog)
