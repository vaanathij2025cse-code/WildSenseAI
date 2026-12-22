"""Dataset interchange and local catalogue contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Split = Literal["reference", "calibration", "test"]
Modality = Literal["audio", "image", "tabular"]


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    manifest_path: str = Field(min_length=1, max_length=512)
    replace_revision: int | None = Field(default=None, ge=0)


class SplitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_max_length=160)
    seed: int = Field(default=42, ge=0, le=2147483647)
    held_out_species: list[str] | None = Field(default=None, max_length=100)


class DatasetSample(BaseModel):
    sample_id: str
    row_number: int
    modality: Modality | None
    relative_path: str | None
    source_dataset: str | None
    source_record_id: str | None
    source_url: str | None
    license: str | None
    common_name: str | None
    scientific_name: str | None
    taxon_rank: str | None
    capture_timestamp: str | None
    latitude: float | None
    longitude: float | None
    habitat: str | None
    biological_label: str | None
    recording_group: str | None
    evaluation_group: str | None = None
    split: Split | None = None
    sha256: str | None = None
    sample_rate: int | None = None
    width: int | None = None
    height: int | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DatasetStatus(BaseModel):
    revision: int
    manifest_path: str | None
    total: int
    eligible: int
    ready: bool
    split_plan: SplitRequest | None


class DatasetSummary(DatasetStatus):
    modalities: dict[str, int]
    sources: dict[str, int]
    classes: dict[str, int]
    splits: dict[str, int]
    unique_hashes: int


class DatasetQuality(BaseModel):
    revision: int
    invalid: int
    warnings: dict[str, int]
    errors: dict[str, int]
    duplicate_groups: int
    duplicate_rows: int


class DatasetPage(BaseModel):
    revision: int
    total: int
    items: list[DatasetSample]
