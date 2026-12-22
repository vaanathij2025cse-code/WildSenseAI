"""BioNovel Discovery Engine: reproducible reference index & explainable open-set recognition."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np

from backend.core.config import Settings, get_settings
from backend.core.database import get_db_connection, init_database
from backend.core.exceptions import InvalidMediaError
from backend.engines.dataset_engine import safe_path, species_key, taxon
from backend.engines.embedding_engine import (
    YAMNET_EMBEDDING_DIM,
    YAMNET_MODEL_NAME,
    EmbeddingEngine,
    extract_yamnet_embedding_records,
    validate_and_normalize_vector,
)
from backend.preprocessing.audio import SUPPORTED_AUDIO_EXTENSIONS
from backend.schemas.analytics import AnomalyResult, EmbeddingRecord
from backend.schemas.audio import AcousticFeatures, BirdNetPredictionItem
from backend.schemas.dataset import DatasetSample
from backend.schemas.detection import DetectionEvent
from backend.schemas.discovery import (
    BiologicalEvidenceSummary,
    CalibrationStatusReport,
    CandidateSpeciesSummary,
    DecisionCategory,
    DiscoveryAnalysisResponse,
    DiscoveryPolicyConfig,
    EnvironmentalEvidenceSummary,
    ModalityAvailabilityReport,
    NoveltyIndicatorsReport,
    ReferenceEntry,
    ReferenceIndexMetadata,
    ReferenceNearestMatch,
    ReferenceSimilarityReport,
    SignalQualityReport,
    TaxonomicRank,
)
from backend.schemas.fusion import FusionResponse, ObservationContext
from backend.schemas.wildlife import WildlifeDetection

logger = logging.getLogger("wildsense.engines.open_set")

_VISUAL_MODALITIES = frozenset({"image", "video", "thermal"})

_BIOLOGICAL_ACOUSTIC_LABELS: frozenset[str] = frozenset(
    {
        "animal",
        "wild animals",
        "domestic animals, pets",
        "livestock, farm animals, working animals",
        "bird",
        "bird vocalization, bird call, bird song",
        "chirp, tweet",
        "squawk",
        "pigeon, dove",
        "coo",
        "crow",
        "caw",
        "owl",
        "hoot",
        "bird flight, flapping wings",
        "fowl",
        "chicken, rooster",
        "cluck",
        "crowing, cock-a-doodle-doo",
        "turkey",
        "gobble",
        "duck",
        "quack",
        "goose",
        "honk",
        "dog",
        "bark",
        "yip",
        "howl",
        "bow-wow",
        "growling",
        "whimper (dog)",
        "canidae, dogs, wolves",
        "cat",
        "purr",
        "meow",
        "hiss",
        "caterwaul",
        "horse",
        "clip-clop",
        "neigh, whinny",
        "cattle, bovinae",
        "moo",
        "cowbell",
        "sheep",
        "bleat",
        "frog",
        "croak",
        "insect",
        "cricket",
        "mosquito",
        "fly, housefly",
        "buzz",
        "bee, wasp, etc.",
        "snake",
        "rattle",
        "roaring cats (lions, tigers)",
        "roar",
        "whale vocalization",
        "pig",
        "oink",
        "goat",
        "mouse",
        "rodents, rats, mice",
    }
)

_VISUAL_ANIMAL_LABELS: frozenset[str] = frozenset(
    {
        "animal",
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
        "mammal",
        "tiger",
        "leopard",
        "deer",
        "impala",
        "african buffalo",
        "plains zebra",
        "buffalo",
    }
)

_NATURAL_ENVIRONMENTAL_LABELS: frozenset[str] = frozenset(
    {
        "water",
        "rain",
        "raindrop",
        "rain on surface",
        "stream",
        "waterfall",
        "ocean",
        "waves, surf",
        "thunderstorm",
        "thunder",
        "wind",
        "rustling leaves",
        "wind noise (microphone)",
        "fire",
        "crackling",
        "environmental",
    }
)

_ANTHROPOGENIC_ARTEFACT_LABELS: frozenset[str] = frozenset(
    {
        "speech",
        "child speech, kid speaking",
        "conversation",
        "narration, monologue",
        "shout",
        "yell",
        "laughter",
        "walk, footsteps",
        "run",
        "cough",
        "whispering",
        "singing",
        "crowd",
        "chatter",
        "human vocal",
        "human non-vocal",
        "human whistle",
        "person",
        "human",
        "vehicle",
        "motor vehicle (road)",
        "car",
        "car passing by",
        "vehicle horn, car horn, honking",
        "truck",
        "air brake",
        "bus",
        "motorcycle",
        "rail transport",
        "train",
        "engine",
        "idling",
        "accelerating, revving, vroom",
        "aircraft",
        "aircraft engine",
        "jet engine",
        "propeller, airscrew",
        "helicopter",
        "fixed-wing aircraft, airplane",
        "airplane",
        "boat, water vehicle",
        "boat",
        "chainsaw",
        "sawing",
        "power tools",
        "tools",
        "gunshot, gunfire",
        "gun",
        "machine gun",
        "fusillade",
        "explosion",
        "fireworks",
        "siren",
        "telephone",
        "buzzer",
        "noise",
        "white noise",
        "pink noise",
        "static",
        "hum",
    }
)


def policy_from_settings(settings: Settings) -> DiscoveryPolicyConfig:
    """Build explicit DiscoveryPolicyConfig from typed Settings."""
    cal_status = settings.discovery_calibration_status.strip().lower()
    if cal_status not in {"uncalibrated", "provisional", "calibrated"}:
        cal_status = "uncalibrated"
    return DiscoveryPolicyConfig(
        policy_version=settings.discovery_policy_version,
        calibration_status=cal_status,  # type: ignore[arg-type]
        known_species_confidence=settings.discovery_known_species_confidence,
        known_species_margin=settings.discovery_known_species_margin,
        biological_evidence_confidence=settings.discovery_biological_evidence_confidence,
        environmental_noise_confidence=settings.discovery_environmental_noise_confidence,
        novelty_similarity_threshold=settings.discovery_novelty_similarity_threshold,
        anomaly_score_threshold=settings.discovery_anomaly_score_threshold,
        min_audio_rms=settings.audio_silence_rms_threshold,
        min_image_dim=settings.discovery_min_image_dim,
        require_reference_for_novelty=settings.discovery_require_reference_for_novelty,
        require_reference_for_known=settings.discovery_require_reference_for_known,
    )


def _norm_species(name: str | None) -> str | None:
    if not name or not name.strip():
        return None
    parts = name.strip().replace("_", " ").split()
    if len(parts) >= 2:
        return f"{parts[0].capitalize()} {parts[1].lower()}"
    return parts[0].capitalize()


def _infer_rank(scientific_name: str | None, raw_rank: str | None) -> str:
    if raw_rank and raw_rank.strip():
        return raw_rank.strip().lower()
    if scientific_name and scientific_name.strip():
        tokens = scientific_name.strip().split()
        if len(tokens) >= 2 and not scientific_name.strip().lower().endswith("idae"):
            return "species"
        return "family"
    return "coarse_category"


@dataclass(slots=True)
class ReferenceIndexSnapshot:
    """In-memory view of the persisted BioNovel reference index."""

    metadata: ReferenceIndexMetadata
    entries: list[ReferenceEntry]
    acoustic_vectors: list[EmbeddingRecord]
    known_species_lower: frozenset[str]
    visual_species_lower: frozenset[str]
    acoustic_species_lower: frozenset[str]


class ReferenceIndexManager:
    """Manages reproducible BioNovel reference index construction & SQLite persistence."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        init_database(self.db_path)
        self.embedding_engine = EmbeddingEngine(self.db_path)

    def load_snapshot(self, *, include_vectors: bool = False) -> ReferenceIndexSnapshot | None:
        """Load persisted reference index metadata, entries, and acoustic embeddings from SQLite."""
        init_database(self.db_path)
        with get_db_connection(self.db_path) as conn:
            meta_row = conn.execute(
                "SELECT * FROM bionovel_reference_meta ORDER BY built_at DESC LIMIT 1"
            ).fetchone()
            if meta_row is None:
                return None
            entry_rows = conn.execute(
                "SELECT * FROM bionovel_reference_index ORDER BY modality ASC, sample_id ASC"
            ).fetchall()

        entries: list[ReferenceEntry] = []
        acoustic_vectors: list[EmbeddingRecord] = []
        known_species: set[str] = set()
        visual_species: set[str] = set()
        acoustic_species: set[str] = set()

        for row in entry_rows:
            vec_list: list[float] | None = None
            vec_ref = row["vector_ref"]
            if row["modality"] == "audio" and row["embedding_status"] == "ready" and vec_ref:
                emb_id = str(vec_ref).removeprefix("acoustic_embeddings:")
                emb_rec = self.embedding_engine.get_embedding(emb_id)
                if emb_rec is not None:
                    acoustic_vectors.append(emb_rec)
                    if include_vectors:
                        vec_list = list(emb_rec.vector)

            sp_norm = _norm_species(row["species_label"])
            rank = (row["taxon_rank"] or "").strip().lower()
            if sp_norm and rank in {"species", "subspecies"}:
                known_species.add(sp_norm)
                if row["modality"] == "image":
                    visual_species.add(sp_norm)
                elif row["modality"] == "audio":
                    acoustic_species.add(sp_norm)

            entries.append(
                ReferenceEntry(
                    sample_id=row["sample_id"],
                    source_dataset=row["source_dataset"],
                    source_record_id=row["source_record_id"],
                    source_hash=row["source_hash"],
                    modality=row["modality"],
                    embedding_model=row["embedding_model"],
                    model_version=row["model_version"],
                    embedding_dim=row["embedding_dim"],
                    vector_ref=vec_ref,
                    normalized_vector=vec_list,
                    embedding_status=row["embedding_status"],
                    species_label=row["species_label"],
                    taxon_rank=row["taxon_rank"],
                    biological_label=row["biological_label"],
                    reference_split=row["reference_split"],
                    model_provenance=json.loads(row["model_provenance_json"]),
                    created_at=datetime.fromisoformat(row["created_at"]),
                )
            )

        meta = ReferenceIndexMetadata(
            index_id=meta_row["index_id"],
            dataset_revision=meta_row["dataset_revision"],
            manifest_path=meta_row["manifest_path"],
            reference_split=meta_row["reference_split"],
            held_out_species=json.loads(meta_row["held_out_species_json"]),
            total_entries=int(meta_row["total_entries"]),
            acoustic_embedding_entries=int(meta_row["acoustic_embedding_entries"]),
            visual_reference_entries=int(meta_row["visual_reference_entries"]),
            tabular_reference_entries=int(meta_row["tabular_reference_entries"]),
            rejected_duplicates=int(meta_row["rejected_duplicates"]),
            rejected_invalid=int(meta_row["rejected_invalid"]),
            excluded_non_reference=int(meta_row["excluded_non_reference"]),
            excluded_held_out=int(meta_row["excluded_held_out"]),
            known_species=sorted(known_species),
            visual_species_coverage=sorted(visual_species),
            acoustic_species_coverage=sorted(acoustic_species),
            model_compatibility=json.loads(meta_row["model_compatibility_json"]),
            build_fingerprint=meta_row["build_fingerprint"],
            built_at=datetime.fromisoformat(meta_row["built_at"]),
        )

        return ReferenceIndexSnapshot(
            metadata=meta,
            entries=entries,
            acoustic_vectors=acoustic_vectors,
            known_species_lower=frozenset(s.lower() for s in known_species),
            visual_species_lower=frozenset(s.lower() for s in visual_species),
            acoustic_species_lower=frozenset(s.lower() for s in acoustic_species),
        )

    def clear_index(self) -> None:
        """Remove persisted reference index entries (used in rebuilds or empty-reference tests)."""
        init_database(self.db_path)
        with get_db_connection(self.db_path) as conn:
            conn.execute("DELETE FROM bionovel_reference_index")
            conn.execute("DELETE FROM bionovel_reference_meta")
            conn.execute("DELETE FROM acoustic_embeddings WHERE embedding_id LIKE 'bionovel-ref:%'")
            conn.commit()

    def save_snapshot(
        self,
        metadata: ReferenceIndexMetadata,
        entries: list[ReferenceEntry],
        embeddings: list[EmbeddingRecord],
    ) -> None:
        """Atomically persist reference metadata, index entries, and normalized embeddings."""
        init_database(self.db_path)
        for emb in embeddings:
            self.embedding_engine.save_embedding(emb)

        with get_db_connection(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM bionovel_reference_index")
            conn.execute("DELETE FROM bionovel_reference_meta")
            conn.execute(
                """
                INSERT INTO bionovel_reference_meta (
                    index_id, dataset_revision, manifest_path, reference_split,
                    held_out_species_json, total_entries, acoustic_embedding_entries,
                    visual_reference_entries, tabular_reference_entries,
                    rejected_duplicates, rejected_invalid, excluded_non_reference,
                    excluded_held_out, model_compatibility_json, build_fingerprint, built_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metadata.index_id,
                    metadata.dataset_revision,
                    metadata.manifest_path,
                    metadata.reference_split,
                    json.dumps(metadata.held_out_species),
                    metadata.total_entries,
                    metadata.acoustic_embedding_entries,
                    metadata.visual_reference_entries,
                    metadata.tabular_reference_entries,
                    metadata.rejected_duplicates,
                    metadata.rejected_invalid,
                    metadata.excluded_non_reference,
                    metadata.excluded_held_out,
                    json.dumps(metadata.model_compatibility),
                    metadata.build_fingerprint,
                    metadata.built_at.isoformat(),
                ),
            )
            conn.executemany(
                """
                INSERT INTO bionovel_reference_index (
                    sample_id, source_dataset, source_record_id, source_hash,
                    modality, embedding_model, model_version, embedding_dim,
                    vector_ref, embedding_status, species_label, taxon_rank,
                    biological_label, reference_split, model_provenance_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        e.sample_id,
                        e.source_dataset,
                        e.source_record_id,
                        e.source_hash,
                        e.modality,
                        e.embedding_model,
                        e.model_version,
                        e.embedding_dim,
                        e.vector_ref,
                        e.embedding_status,
                        e.species_label,
                        e.taxon_rank,
                        e.biological_label,
                        e.reference_split,
                        json.dumps(e.model_provenance),
                        e.created_at.isoformat(),
                    )
                    for e in entries
                ],
            )
            conn.commit()

    def build_from_samples(
        self,
        samples: list[DatasetSample],
        *,
        settings: Settings,
        dataset_revision: int | None = None,
        manifest_path: str | None = None,
        held_out_species: list[str] | None = None,
        include_vectors_in_response: bool = False,
        precomputed_audio_vectors: dict[str, list[float]] | None = None,
    ) -> tuple[ReferenceIndexSnapshot | None, list[str]]:
        """Build a reproducible reference index strictly from split=='reference' rows."""
        held_set = {taxon(s) for s in (held_out_species or []) if s and s.strip()}
        warnings: list[str] = []

        excluded_non_reference = 0
        excluded_held_out = 0
        rejected_duplicates = 0
        rejected_invalid = 0

        seen_hashes: set[str] = set()
        seen_ids: set[str] = set()
        candidates: list[DatasetSample] = []

        # Sort deterministically by modality and sample_id for reproducible index construction.
        ordered = sorted(samples, key=lambda s: (s.modality or "", s.sample_id, s.row_number))
        for row in ordered:
            if row.errors:
                rejected_invalid += 1
                continue
            if row.split != "reference":
                excluded_non_reference += 1
                continue
            row_sp_key = species_key(row)
            if row.evaluation_group == "held_out" or (row_sp_key and row_sp_key in held_set):
                excluded_held_out += 1
                warnings.append(
                    f"Excluded held-out taxon '{row.scientific_name}' ({row.source_record_id}) from reference."
                )
                continue
            if not row.sha256:
                rejected_invalid += 1
                continue
            if row.sample_id in seen_ids or row.sha256 in seen_hashes:
                rejected_duplicates += 1
                continue
            seen_ids.add(row.sample_id)
            seen_hashes.add(row.sha256)
            candidates.append(row)

        entries: list[ReferenceEntry] = []
        embeddings_to_save: list[EmbeddingRecord] = []
        acoustic_cnt = 0
        visual_cnt = 0
        tabular_cnt = 0

        for row in candidates:
            sp_norm = _norm_species(row.scientific_name)
            if row.modality == "audio":
                ext = Path(row.relative_path or "").suffix.lower()
                if precomputed_audio_vectors and row.sample_id in precomputed_audio_vectors:
                    raw_vec = precomputed_audio_vectors[row.sample_id]
                    try:
                        unit, _ = validate_and_normalize_vector(
                            raw_vec,
                            expected_dim=YAMNET_EMBEDDING_DIM,
                            model_name=YAMNET_MODEL_NAME,
                        )
                        emb_id = f"bionovel-ref:{row.sample_id}"
                        emb_rec = EmbeddingRecord(
                            embedding_id=emb_id,
                            source=row.source_record_id or row.sample_id,
                            level="recording",
                            model_name=YAMNET_MODEL_NAME,
                            model_version="1.0",
                            embedding_dim=YAMNET_EMBEDDING_DIM,
                            normalized=True,
                            vector=[round(float(x), 7) for x in unit.tolist()],
                            labels=[sp_norm] if sp_norm else ([row.biological_label] if row.biological_label else []),
                            metadata={
                                "sample_id": row.sample_id,
                                "source_dataset": row.source_dataset,
                                "source_hash": row.sha256,
                                "reference_split": "reference",
                                "species_label": sp_norm,
                                "biological_label": row.biological_label,
                            },
                        )
                        embeddings_to_save.append(emb_rec)
                        acoustic_cnt += 1
                        entries.append(
                            ReferenceEntry(
                                sample_id=row.sample_id,
                                source_dataset=row.source_dataset or "unknown",
                                source_record_id=row.source_record_id,
                                source_hash=row.sha256 or "",
                                modality="audio",
                                embedding_model=YAMNET_MODEL_NAME,
                                model_version="1.0",
                                embedding_dim=YAMNET_EMBEDDING_DIM,
                                vector_ref=f"acoustic_embeddings:{emb_id}",
                                normalized_vector=emb_rec.vector if include_vectors_in_response else None,
                                embedding_status="ready",
                                species_label=sp_norm,
                                taxon_rank=row.taxon_rank,
                                biological_label=row.biological_label,
                                reference_split="reference",
                                model_provenance={"extractor": "precomputed_yamnet_test_vector"},
                            )
                        )
                    except InvalidMediaError as exc:
                        rejected_invalid += 1
                        warnings.append(f"Rejected invalid vector for {row.sample_id}: {exc}")
                elif ext not in SUPPORTED_AUDIO_EXTENSIONS:
                    entries.append(
                        ReferenceEntry(
                            sample_id=row.sample_id,
                            source_dataset=row.source_dataset or "unknown",
                            source_record_id=row.source_record_id,
                            source_hash=row.sha256 or "",
                            modality="audio",
                            embedding_model="unavailable",
                            model_version="none",
                            embedding_dim=None,
                            vector_ref=None,
                            embedding_status="skipped_unsupported_extension",
                            species_label=sp_norm,
                            taxon_rank=row.taxon_rank,
                            biological_label=row.biological_label,
                            reference_split="reference",
                            model_provenance={
                                "note": f"Audio extension '{ext}' is validated in catalog but excluded from WAV/MP3/FLAC inference."
                            },
                        )
                    )
                    warnings.append(
                        f"Skipped acoustic embedding for '{row.source_record_id}' ({ext}): unsupported inference extension."
                    )
                else:
                    try:
                        media_path = safe_path(settings.datasets_dir, row.relative_path or "")
                        recs = extract_yamnet_embedding_records(
                            media_path,
                            settings=settings,
                            include_segments=False,
                            source_name=row.source_record_id or row.sample_id,
                        )
                        rec = recs[0]
                        emb_id = f"bionovel-ref:{row.sample_id}"
                        emb_rec = rec.model_copy(
                            update={
                                "embedding_id": emb_id,
                                "metadata": {
                                    **rec.metadata,
                                    "sample_id": row.sample_id,
                                    "source_dataset": row.source_dataset,
                                    "source_hash": row.sha256,
                                    "reference_split": "reference",
                                    "species_label": sp_norm,
                                    "biological_label": row.biological_label,
                                },
                            }
                        )
                        embeddings_to_save.append(emb_rec)
                        acoustic_cnt += 1
                        entries.append(
                            ReferenceEntry(
                                sample_id=row.sample_id,
                                source_dataset=row.source_dataset or "unknown",
                                source_record_id=row.source_record_id,
                                source_hash=row.sha256 or "",
                                modality="audio",
                                embedding_model=YAMNET_MODEL_NAME,
                                model_version="1.0",
                                embedding_dim=YAMNET_EMBEDDING_DIM,
                                vector_ref=f"acoustic_embeddings:{emb_id}",
                                normalized_vector=emb_rec.vector if include_vectors_in_response else None,
                                embedding_status="ready",
                                species_label=sp_norm,
                                taxon_rank=row.taxon_rank,
                                biological_label=row.biological_label,
                                reference_split="reference",
                                model_provenance={
                                    "extractor": "yamnet-tflite",
                                    "sample_rate_hz": 16000,
                                    "windows_pooled": emb_rec.metadata.get("windows_pooled"),
                                },
                            )
                        )
                    except Exception as exc:
                        rejected_invalid += 1
                        warnings.append(
                            f"Failed YAMNet embedding extraction for '{row.source_record_id}': {exc}"
                        )
            elif row.modality == "image":
                visual_cnt += 1
                entries.append(
                    ReferenceEntry(
                        sample_id=row.sample_id,
                        source_dataset=row.source_dataset or "unknown",
                        source_record_id=row.source_record_id,
                        source_hash=row.sha256 or "",
                        modality="image",
                        embedding_model="unavailable",
                        model_version="none",
                        embedding_dim=None,
                        vector_ref=None,
                        embedding_status="unavailable_no_visual_embedding_extractor",
                        species_label=sp_norm,
                        taxon_rank=row.taxon_rank,
                        biological_label=row.biological_label,
                        reference_split="reference",
                        model_provenance={
                            "visual_embedding_status": "unavailable",
                            "note": "No validated visual embedding extractor yet; scheduled for self-supervised visual learning phase.",
                        },
                    )
                )
            elif row.modality == "tabular":
                tabular_cnt += 1
                entries.append(
                    ReferenceEntry(
                        sample_id=row.sample_id,
                        source_dataset=row.source_dataset or "unknown",
                        source_record_id=row.source_record_id,
                        source_hash=row.sha256 or "",
                        modality="tabular",
                        embedding_model="none",
                        model_version="none",
                        embedding_dim=None,
                        vector_ref=None,
                        embedding_status="unavailable_tabular_only",
                        species_label=sp_norm,
                        taxon_rank=row.taxon_rank,
                        biological_label=row.biological_label,
                        reference_split="reference",
                        model_provenance={"note": "Ecological occurrence reference record (no embedding)."},
                    )
                )

        if not entries:
            self.clear_index()
            return None, warnings

        fp_payload = {
            "dataset_revision": dataset_revision,
            "held_out_species": sorted(held_set),
            "entries": [
                {
                    "sample_id": e.sample_id,
                    "source_hash": e.source_hash,
                    "modality": e.modality,
                    "embedding_model": e.embedding_model,
                    "species_label": e.species_label,
                }
                for e in entries
            ],
        }
        build_fp = hashlib.sha256(
            json.dumps(fp_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

        known_sp = sorted(
            {
                e.species_label
                for e in entries
                if e.species_label and (e.taxon_rank or "").lower() in {"species", "subspecies"}
            }
        )
        visual_sp = sorted(
            {
                e.species_label
                for e in entries
                if e.modality == "image"
                and e.species_label
                and (e.taxon_rank or "").lower() in {"species", "subspecies"}
            }
        )
        acoustic_sp = sorted(
            {
                e.species_label
                for e in entries
                if e.modality == "audio"
                and e.species_label
                and (e.taxon_rank or "").lower() in {"species", "subspecies"}
            }
        )

        metadata = ReferenceIndexMetadata(
            index_id=f"bionovel-ref-{build_fp}",
            dataset_revision=dataset_revision,
            manifest_path=manifest_path,
            reference_split="reference",
            held_out_species=sorted(held_set),
            total_entries=len(entries),
            acoustic_embedding_entries=acoustic_cnt,
            visual_reference_entries=visual_cnt,
            tabular_reference_entries=tabular_cnt,
            rejected_duplicates=rejected_duplicates,
            rejected_invalid=rejected_invalid,
            excluded_non_reference=excluded_non_reference,
            excluded_held_out=excluded_held_out,
            known_species=known_sp,
            visual_species_coverage=visual_sp,
            acoustic_species_coverage=acoustic_sp,
            model_compatibility={
                "audio": {
                    "embedding_model": YAMNET_MODEL_NAME,
                    "model_version": "1.0",
                    "embedding_dim": YAMNET_EMBEDDING_DIM,
                    "normalized": True,
                },
                "image": {
                    "embedding_model": "unavailable",
                    "status": "unavailable_no_visual_embedding_extractor",
                    "note": "Taxonomic coverage recorded; visual embeddings scheduled for self-supervised phase.",
                },
            },
            build_fingerprint=build_fp,
        )

        self.save_snapshot(metadata, entries, embeddings_to_save)
        return self.load_snapshot(include_vectors=include_vectors_in_response), warnings


def investigation_guidance(decision: str, novelty_basis: str = "none", scientific_name: str | None = None) -> str:
    """BioNovel rule baseline, also used for independent investigation challenges."""
    # Recommended investigation guidance
    if decision == "known_species":
        recommended = (
            f"Verify '{scientific_name}' against local site logs or confirm in Observation History."
            if scientific_name is not None
            else "Confirm candidate species record in Observation History."
        )
    elif decision == "potentially_unfamiliar_biology":
        if novelty_basis == "reference_taxonomic_holdout":
            recommended = (
                "Inspect media and review whether this reference-novel taxon should be added to the curated reference database; "
                "do not report as a globally new species."
            )
        else:
            recommended = (
                "Prioritize expert bioacoustic/taxonomic review, inspect spectrogram and nearest reference matches, "
                "and collect synchronized visual/ecological context."
            )
    elif decision == "environmental_noise":
        recommended = "Log as non-biological environmental/background event; spot-check only if background trends shift."
    else:
        recommended = (
            "Route to human-in-the-loop review: inspect original media, signal quality, and missing modality/reference context."
        )
    return recommended


class BioNovelOpenSetEngine:
    """Explainable four-way open-set recognition engine for WildSense AI."""

    def __init__(self, policy: DiscoveryPolicyConfig | None = None) -> None:
        self.policy = policy or DiscoveryPolicyConfig()

    def evaluate_observation(
        self,
        *,
        observation_id: str | None = None,
        source: str = "observation",
        modalities_present: list[str] | None = None,
        vision_detections: list[DetectionEvent] | None = None,
        wildlife_detections: list[WildlifeDetection] | None = None,
        audio_predictions: list[DetectionEvent] | None = None,
        birdnet_predictions: list[BirdNetPredictionItem] | None = None,
        audio_summary_features: AcousticFeatures | None = None,
        audio_embedding: EmbeddingRecord | None = None,
        fusion_response: FusionResponse | None = None,
        image_quality: dict[str, Any] | None = None,
        ecological_context: dict[str, Any] | None = None,
        reference_snapshot: ReferenceIndexSnapshot | None = None,
        anomaly_result: AnomalyResult | None = None,
        policy_override: DiscoveryPolicyConfig | None = None,
        calibration_sample_count: int = 0,
        model_versions: dict[str, Any] | None = None,
        extra_warnings: list[str] | None = None,
        exclude_reference_source: str | None = None,
    ) -> DiscoveryAnalysisResponse:
        """Evaluate all 7 evidence pillars and return an explainable four-way decision."""
        policy = policy_override or self.policy
        obs_id = observation_id or str(uuid4())
        v_events = list(vision_detections or [])
        w_dets = list(wildlife_detections or [])
        a_events = list(audio_predictions or [])
        bn_preds = list(birdnet_predictions or [])
        warnings: list[str] = list(dict.fromkeys(extra_warnings or []))

        # Validate ecological coordinates if supplied directly.
        eco = dict(ecological_context or {})
        lat = eco.get("latitude")
        lon = eco.get("longitude")
        if (lat is None) != (lon is None):
            raise InvalidMediaError("Both latitude and longitude must be provided together.")
        if lat is not None and not (-90.0 <= float(lat) <= 90.0):
            raise InvalidMediaError(f"Latitude out of range [-90, 90]: {lat}")
        if lon is not None and not (-180.0 <= float(lon) <= 180.0):
            raise InvalidMediaError(f"Longitude out of range [-180, 180]: {lon}")

        inferred_mods = set(modalities_present or [])
        for ev in [*v_events, *a_events]:
            mod_val = str(ev.modality.value if hasattr(ev.modality, "value") else ev.modality).lower()
            inferred_mods.add(mod_val)
        if w_dets or image_quality is not None:
            inferred_mods.add("image")
        if bn_preds or audio_summary_features is not None or audio_embedding is not None:
            inferred_mods.add("audio")

        image_present = "image" in inferred_mods
        video_present = "video" in inferred_mods
        audio_present = "audio" in inferred_mods
        eco_present = any(
            eco.get(k) is not None for k in ("latitude", "longitude", "habitat", "sensor_zone", "season")
        )
        missing_mods = [m for m in ("image", "audio") if m not in inferred_mods]

        # ------------------------------------------------------------------
        # Pillar E: Signal Quality
        # ------------------------------------------------------------------
        quality_warnings: list[str] = []
        missing_measurements: list[str] = []
        audio_ok: bool | None = None
        image_ok: bool | None = None

        if audio_present:
            if audio_summary_features is not None:
                audio_ok = True
                if audio_summary_features.is_silent or audio_summary_features.rms_mean < policy.min_audio_rms:
                    audio_ok = False
                    quality_warnings.append(
                        f"Audio signal is silent or below min RMS ({audio_summary_features.rms_mean:.6f} < {policy.min_audio_rms})."
                    )
                if audio_summary_features.duration_sec < 0.25:
                    audio_ok = False
                    quality_warnings.append(
                        f"Audio duration ({audio_summary_features.duration_sec:.2f}s) is too short for reliable inference."
                    )
                if audio_summary_features.rms_max >= 0.99:
                    quality_warnings.append("Audio peak approaches full scale (possible clipping).")
            else:
                missing_measurements.append("audio_signal_quality_features")

        if image_present or video_present:
            if image_quality is not None:
                w = image_quality.get("width")
                h = image_quality.get("height")
                valid_flag = bool(image_quality.get("valid", True))
                image_ok = valid_flag
                if not valid_flag:
                    quality_warnings.append(
                        str(image_quality.get("reason") or "Image failed validity check.")
                    )
                elif w is not None and h is not None and min(int(w), int(h)) < policy.min_image_dim:
                    image_ok = False
                    quality_warnings.append(
                        f"Image dimensions ({w}x{h}) below minimum ({policy.min_image_dim}px)."
                    )
                for qw in image_quality.get("warnings", []) or []:
                    quality_warnings.append(str(qw))
            else:
                missing_measurements.append("image_pixel_quality_metrics")

        present_quality_flags = [f for f in (audio_ok, image_ok) if f is not None]
        overall_acceptable = True if not present_quality_flags else any(present_quality_flags)

        signal_quality = SignalQualityReport(
            overall_acceptable=overall_acceptable,
            audio_quality_ok=audio_ok,
            audio_rms_mean=audio_summary_features.rms_mean if audio_summary_features else None,
            audio_rms_max=audio_summary_features.rms_max if audio_summary_features else None,
            audio_is_silent=audio_summary_features.is_silent if audio_summary_features else None,
            audio_duration_sec=audio_summary_features.duration_sec if audio_summary_features else None,
            image_quality_ok=image_ok,
            image_width=image_quality.get("width") if image_quality else None,
            image_height=image_quality.get("height") if image_quality else None,
            quality_warnings=quality_warnings,
            missing_measurements=missing_measurements,
        )

        # ------------------------------------------------------------------
        # Pillar A & B & D: Extract Species Candidates, Biological & Environmental Evidence
        # ------------------------------------------------------------------
        ref_known_species = reference_snapshot.known_species_lower if reference_snapshot else frozenset()
        ref_ready = bool(reference_snapshot and reference_snapshot.metadata.total_entries > 0)

        candidate_map: dict[tuple[str, str], CandidateSpeciesSummary] = {}
        higher_rank_detections: list[tuple[str, str, float, str]] = []  # (label, rank, conf, model)

        camera_animals: list[str] = []
        acoustic_bio_classes: list[str] = []
        bio_confidences: list[float] = []
        bio_notes: list[str] = []

        natural_env: list[str] = []
        artefact_env: list[str] = []
        visual_non_bio: list[str] = []
        env_confidences: list[float] = []
        env_notes: list[str] = []

        def _add_candidate(
            sci: str | None,
            common: str | None,
            rank: str,
            conf: float,
            model_name: str,
            modality: str,
            geo_score: float | None = None,
        ) -> None:
            norm_sci = _norm_species(sci) if rank in {"species", "subspecies"} else sci
            key = ((norm_sci or common or "unknown").lower(), model_name)
            is_sp = rank in {"species", "subspecies"} and norm_sci is not None
            in_ref = (norm_sci.lower() in ref_known_species) if (is_sp and ref_ready and norm_sci) else None
            existing = candidate_map.get(key)
            if existing is None or conf > existing.confidence:
                candidate_map[key] = CandidateSpeciesSummary(
                    scientific_name=norm_sci,
                    common_name=common,
                    taxon_rank=rank,
                    confidence=round(float(conf), 4),
                    model_name=model_name,
                    modality=modality,
                    is_species_level=is_sp,
                    in_reference_index=in_ref,
                    geo_occurrence_score=geo_score,
                )

        # 1. Wildlife detections (MegaDetector + SpeciesNet)
        for wd in w_dets:
            det_lbl = wd.detector_label.strip().lower()
            if det_lbl == "animal" and wd.detector_confidence >= policy.biological_evidence_confidence:
                camera_animals.append(f"MegaDetector:animal ({wd.detector_confidence:.2f})")
                bio_confidences.append(float(wd.detector_confidence))

            rank = (wd.taxon_rank or "unknown").strip().lower()
            cls_conf = float(
                wd.classification_confidence
                if wd.classification_confidence is not None
                else wd.detector_confidence
            )
            if rank == "blank":
                visual_non_bio.append(f"SpeciesNet:blank ({cls_conf:.2f})")
                env_confidences.append(cls_conf)
                continue
            if det_lbl in {"vehicle", "human"} and rank not in {"species", "subspecies"}:
                artefact_env.append(f"MegaDetector:{det_lbl} ({wd.detector_confidence:.2f})")
                env_confidences.append(float(wd.detector_confidence))
                continue
            if rank in {"species", "subspecies"} and wd.scientific_name:
                _add_candidate(
                    wd.scientific_name,
                    wd.common_name,
                    rank,
                    cls_conf,
                    "speciesnet",
                    "image",
                )
                bio_confidences.append(cls_conf)
                camera_animals.append(f"SpeciesNet:{wd.scientific_name} ({cls_conf:.2f})")
                for alt in wd.top_k_candidates[1:]:
                    if alt.is_confirmed_species and alt.scientific_name:
                        _add_candidate(
                            alt.scientific_name,
                            alt.common_name,
                            alt.taxon_rank,
                            alt.confidence,
                            "speciesnet",
                            "image",
                        )
            elif rank in {"genus", "family", "order", "class", "coarse_category"}:
                lbl = wd.scientific_name or wd.common_name or det_lbl
                higher_rank_detections.append((lbl, rank, cls_conf, "speciesnet"))
                _add_candidate(wd.scientific_name, wd.common_name, rank, cls_conf, "speciesnet", "image")
                if det_lbl == "animal" or rank in {"genus", "family", "order", "class"}:
                    bio_confidences.append(cls_conf)
                    camera_animals.append(f"SpeciesNet:{lbl}[{rank}] ({cls_conf:.2f})")

        # 2. Generic vision DetectionEvents (e.g., YOLO11n or precomputed events when wildlife_detections absent)
        for ev in v_events:
            if ev.model_name.startswith("speciesnet") and w_dets:
                continue
            lbl_low = ev.label.strip().lower()
            det_lbl_meta = str(ev.metadata.get("detector_label") or "").strip().lower()
            rank = _infer_rank(ev.species, ev.metadata.get("taxon_rank"))
            if ev.species and rank in {"species", "subspecies"}:
                _add_candidate(ev.species, ev.label, rank, ev.confidence, ev.model_name, "image")
                bio_confidences.append(float(ev.confidence))
                camera_animals.append(f"{ev.model_name}:{ev.species} ({ev.confidence:.2f})")
            elif lbl_low in _VISUAL_ANIMAL_LABELS or det_lbl_meta == "animal" or rank in {"genus", "family", "order", "class"}:
                camera_animals.append(f"{ev.model_name}:{ev.label} ({ev.confidence:.2f})")
                bio_confidences.append(float(ev.confidence))
                higher_rank_detections.append(
                    (str(ev.metadata.get("scientific_name") or ev.label), rank, float(ev.confidence), ev.model_name)
                )
                _add_candidate(
                    ev.metadata.get("scientific_name"),
                    ev.label,
                    rank,
                    ev.confidence,
                    ev.model_name,
                    "image",
                )
            elif lbl_low in _ANTHROPOGENIC_ARTEFACT_LABELS:
                artefact_env.append(f"{ev.model_name}:{ev.label} ({ev.confidence:.2f})")
                env_confidences.append(float(ev.confidence))
            elif lbl_low == "blank":
                visual_non_bio.append(f"{ev.model_name}:blank ({ev.confidence:.2f})")
                env_confidences.append(float(ev.confidence))

        # 3. BirdNET window predictions
        bn_species_windows: dict[str, int] = {}
        for bn in bn_preds:
            if bn.is_species and bn.scientific_name:
                bn_species_windows[bn.scientific_name] = bn_species_windows.get(bn.scientific_name, 0) + 1
                _add_candidate(
                    bn.scientific_name,
                    bn.common_name,
                    "species",
                    bn.confidence,
                    "birdnet-v2.4",
                    "audio",
                    geo_score=bn.geo_occurrence_score,
                )
                acoustic_bio_classes.append(f"BirdNET:{bn.scientific_name} ({bn.confidence:.2f})")
                bio_confidences.append(float(bn.confidence))
            else:
                artefact_env.append(f"BirdNET:{bn.common_name} ({bn.confidence:.2f})")
                env_confidences.append(float(bn.confidence))

        # 4. Audio DetectionEvents (YAMNet and/or BirdNET if birdnet_predictions not supplied)
        for ev in a_events:
            lbl_low = ev.label.strip().lower()
            if ev.species and not bn_preds:
                _add_candidate(
                    ev.species,
                    ev.label,
                    _infer_rank(ev.species, ev.metadata.get("taxon_rank")),
                    ev.confidence,
                    ev.model_name,
                    "audio",
                    geo_score=ev.metadata.get("geo_occurrence_score"),
                )
                acoustic_bio_classes.append(f"{ev.model_name}:{ev.species} ({ev.confidence:.2f})")
                bio_confidences.append(float(ev.confidence))
            elif lbl_low in _BIOLOGICAL_ACOUSTIC_LABELS:
                acoustic_bio_classes.append(f"{ev.model_name}:{ev.label} ({ev.confidence:.2f})")
                bio_confidences.append(float(ev.confidence))
            elif lbl_low in _NATURAL_ENVIRONMENTAL_LABELS:
                natural_env.append(f"{ev.model_name}:{ev.label} ({ev.confidence:.2f})")
                env_confidences.append(float(ev.confidence))
            elif lbl_low in _ANTHROPOGENIC_ARTEFACT_LABELS:
                artefact_env.append(f"{ev.model_name}:{ev.label} ({ev.confidence:.2f})")
                env_confidences.append(float(ev.confidence))

        candidates_sorted = sorted(
            candidate_map.values(),
            key=lambda c: (1 if c.is_species_level else 0, c.confidence),
            reverse=True,
        )

        max_bio_conf = max(bio_confidences) if bio_confidences else None
        has_bio = max_bio_conf is not None and max_bio_conf >= policy.biological_evidence_confidence
        bio_strength: Literal["strong", "moderate", "weak", "none"] = (
            "none"
            if max_bio_conf is None
            else ("strong" if max_bio_conf >= 0.75 else ("moderate" if max_bio_conf >= policy.biological_evidence_confidence else "weak"))
        )
        recurring_count = max(bn_species_windows.values()) if bn_species_windows else (
            len(acoustic_bio_classes) if len(acoustic_bio_classes) > 1 else 0
        )
        if not camera_animals and not acoustic_bio_classes:
            bio_notes.append("No credible wildlife biological detections or bioacoustic classes exceeded thresholds.")

        biological_evidence = BiologicalEvidenceSummary(
            has_biological_evidence=has_bio,
            strength=bio_strength,
            max_confidence=round(max_bio_conf, 4) if max_bio_conf is not None else None,
            camera_animal_detections=list(dict.fromkeys(camera_animals))[:10],
            acoustic_biological_classes=list(dict.fromkeys(acoustic_bio_classes))[:10],
            recurring_pattern_count=recurring_count,
            notes=bio_notes,
        )

        max_env_conf = max(env_confidences) if env_confidences else None
        has_env = max_env_conf is not None and max_env_conf >= policy.environmental_noise_confidence
        environmental_evidence = EnvironmentalEvidenceSummary(
            has_environmental_evidence=has_env,
            max_confidence=round(max_env_conf, 4) if max_env_conf is not None else None,
            natural_environmental=list(dict.fromkeys(natural_env))[:10],
            anthropogenic_or_artefact=list(dict.fromkeys(artefact_env))[:10],
            visual_non_biological=list(dict.fromkeys(visual_non_bio))[:10],
            notes=env_notes,
        )

        # ------------------------------------------------------------------
        # Pillar C: Reference Similarity & Compatibility
        # ------------------------------------------------------------------
        ref_sim_report, incompatible_model = self._evaluate_reference_similarity(
            reference_snapshot=reference_snapshot,
            audio_embedding=audio_embedding,
            candidates=candidates_sorted,
            image_present=image_present or video_present,
            exclude_source=exclude_reference_source or source,
        )

        # ------------------------------------------------------------------
        # Pillar F & G: Multimodal & Ecological Context
        # ------------------------------------------------------------------
        fusion_rel = None
        if fusion_response and fusion_response.observations:
            rels = [o.evidence_relationship for o in fusion_response.observations]
            fusion_rel = "conflicting" if "conflicting" in rels else rels[0]

        modality_notes: list[str] = []
        if len(inferred_mods) == 1:
            modality_notes.append(
                f"Single-modality observation ({next(iter(inferred_mods))}); absence of other modalities does not imply absence."
            )
        if not eco_present:
            modality_notes.append("Ecological/location metadata missing; geographic priors were not applied.")

        modality_availability = ModalityAvailabilityReport(
            image_present=image_present,
            video_present=video_present,
            audio_present=audio_present,
            ecological_context_present=eco_present,
            modalities_analyzed=sorted(inferred_mods),
            multimodal_relationship=fusion_rel,
            missing_modalities=missing_mods,
            notes=modality_notes,
        )

        # ------------------------------------------------------------------
        # Novelty Indicators (kept strictly separate from model confidence!)
        # ------------------------------------------------------------------
        anom_score: float | None = None
        anom_outlier: bool | None = None
        anom_status = "not_evaluated"
        if anomaly_result is not None:
            anom_status = anomaly_result.status
            if anomaly_result.items:
                anom_score = anomaly_result.items[0].anomaly_score
                anom_outlier = anomaly_result.items[0].is_anomaly

        ref_novelty_score: float | None = None
        acoustic_novelty = False
        if ref_sim_report.status == "computed" and ref_sim_report.max_cosine_similarity is not None:
            ref_novelty_score = round(
                max(0.0, min(1.0, 1.0 - float(ref_sim_report.max_cosine_similarity))),
                6,
            )
            acoustic_novelty = ref_sim_report.max_cosine_similarity < policy.novelty_similarity_threshold

        # ------------------------------------------------------------------
        # Scientific Decision Rules (Cases A, B, C, D)
        # ------------------------------------------------------------------
        supporting: list[str] = []
        contradicting: list[str] = []
        decision_reasons: list[str] = []
        uncertainty_reasons: list[str] = []

        # Detect species conflicts (either fusion conflict or competing high-confidence species)
        species_candidates = [c for c in candidates_sorted if c.is_species_level and c.scientific_name]
        best_by_species: dict[str, CandidateSpeciesSummary] = {}
        for c in species_candidates:
            assert c.scientific_name is not None
            k = c.scientific_name.lower()
            if k not in best_by_species or c.confidence > best_by_species[k].confidence:
                best_by_species[k] = c
        distinct_species = sorted(best_by_species.values(), key=lambda c: c.confidence, reverse=True)

        has_species_conflict = fusion_rel == "conflicting"
        if len(distinct_species) >= 2:
            top1, top2 = distinct_species[0], distinct_species[1]
            if (
                top1.confidence >= policy.known_species_confidence
                and top2.confidence >= policy.known_species_confidence
            ) or (
                top1.confidence >= policy.known_species_confidence
                and (top1.confidence - top2.confidence) < policy.known_species_margin
            ):
                has_species_conflict = True
                contradicting.append(
                    f"Competing species candidates: '{top1.scientific_name}' ({top1.confidence:.2f}, {top1.model_name}) "
                    f"vs '{top2.scientific_name}' ({top2.confidence:.2f}, {top2.model_name})."
                )

        if fusion_rel == "conflicting":
            contradicting.append("Multimodal fusion flagged conflicting visual and acoustic species evidence.")

        if incompatible_model:
            contradicting.append(
                "Query audio embedding model/version/dimension is incompatible with stored reference embeddings."
            )
            uncertainty_reasons.append("Incompatible embedding models cannot be compared safely.")

        if has_bio and has_env:
            contradicting.append(
                f"Both biological ({max_bio_conf:.2f}) and environmental/artefact ({max_env_conf:.2f}) signals are elevated."
            )

        if distinct_species and distinct_species[0].geo_occurrence_score is not None:
            geo_s = distinct_species[0].geo_occurrence_score
            if geo_s < 0.03:
                contradicting.append(
                    f"BirdNET geographic meta-model scored low occurrence ({geo_s:.3f}) for '{distinct_species[0].scientific_name}'."
                )

        # Compute decision category
        decision: DecisionCategory
        supported_rank: TaxonomicRank = "none"
        novelty_basis: Literal[
            "none",
            "acoustic_embedding_distance",
            "reference_taxonomic_holdout",
            "insufficient_reference",
            "visual_embedding_unavailable",
        ] = "none"
        taxonomic_novelty = False

        if not overall_acceptable:
            decision = "ambiguous"
            uncertainty_reasons.extend(quality_warnings or ["Signal quality is inadequate."])
            decision_reasons.append(
                "Abstaining as ambiguous because input signal quality failed minimum acceptability checks."
            )
        elif has_species_conflict:
            decision = "ambiguous"
            uncertainty_reasons.append("Conflicting species predictions prevent reliable species assignment.")
            decision_reasons.append(
                "Abstaining as ambiguous due to conflicting species-level predictions across models or modalities."
            )
        elif incompatible_model and not (
            distinct_species and distinct_species[0].confidence >= policy.known_species_confidence
        ):
            decision = "ambiguous"
            decision_reasons.append(
                "Abstaining as ambiguous because reference acoustic embeddings use an incompatible model."
            )
        elif distinct_species and distinct_species[0].confidence >= policy.known_species_confidence:
            top_sp = distinct_species[0]
            supported_rank = "species"
            if ref_ready:
                if top_sp.in_reference_index:
                    decision = "known_species"
                    supporting.append(
                        f"Species-level candidate '{top_sp.scientific_name}' ({top_sp.confidence:.2f}, {top_sp.model_name}) "
                        "is supported and present in the documented reference index."
                    )
                    decision_reasons.append(
                        f"Classified as known_species ('{top_sp.scientific_name}') based on confident species-level prediction "
                        "and documented reference coverage."
                    )
                    if ref_sim_report.max_cosine_similarity is not None:
                        supporting.append(
                            f"Nearest compatible YAMNet reference cosine similarity: {ref_sim_report.max_cosine_similarity:.4f}."
                        )
                else:
                    # Reference-level novelty: taxon is absent from the project's documented reference database!
                    taxonomic_novelty = True
                    novelty_basis = "reference_taxonomic_holdout"
                    decision = "potentially_unfamiliar_biology"
                    supporting.append(
                        f"Credible biological evidence detected ({', '.join(camera_animals[:2] or acoustic_bio_classes[:2])})."
                    )
                    supporting.append(
                        f"Taxon '{top_sp.scientific_name}' is absent from the documented BioNovel reference index "
                        f"(reference covers {len(ref_known_species)} species)."
                    )
                    decision_reasons.append(
                        f"Classified as potentially_unfamiliar_biology (reference-level novelty): '{top_sp.scientific_name}' "
                        f"was recognized by pretrained '{top_sp.model_name}' ({top_sp.confidence:.2f}) but is withheld/absent "
                        "from the project's reference database. This indicates local reference novelty, not global species discovery."
                    )
                    uncertainty_reasons.append(
                        "Pretrained classifier recognized this species externally; reference novelty does not prove it is unknown to science."
                    )
                    if image_present and not audio_present:
                        uncertainty_reasons.append(
                            "Visual embedding similarity is unavailable; novelty relies on taxonomic reference exclusion."
                        )
            else:
                if policy.require_reference_for_known:
                    decision = "ambiguous"
                    novelty_basis = "insufficient_reference"
                    uncertainty_reasons.append(
                        "Required reference index is missing or empty under strict reference-required policy."
                    )
                    decision_reasons.append(
                        "Abstaining as ambiguous because reference index is unavailable to verify candidate species."
                    )
                else:
                    decision = "known_species"
                    supporting.append(
                        f"Pretrained species-level prediction '{top_sp.scientific_name}' ({top_sp.confidence:.2f}, {top_sp.model_name})."
                    )
                    warnings.append(
                        "Reference index is missing or empty; known_species decision relies solely on pretrained classifier weights."
                    )
                    uncertainty_reasons.append(
                        "No local reference index built to verify reference coverage or acoustic distance."
                    )
                    decision_reasons.append(
                        f"Classified as known_species ('{top_sp.scientific_name}') from pretrained classifier evidence "
                        "with unverified local reference coverage."
                    )
        elif has_bio:
            # Biological evidence exists, but NO confident species-level match!
            if higher_rank_detections:
                top_hr = max(higher_rank_detections, key=lambda x: x[2])
                raw_rank = top_hr[1]
                if raw_rank in {"subspecies", "species", "genus", "family", "order", "class", "coarse_category"}:
                    supported_rank = raw_rank  # type: ignore[assignment]

            if not ref_ready:
                decision = "ambiguous"
                novelty_basis = "insufficient_reference"
                supporting.extend(camera_animals[:3] or acoustic_bio_classes[:3])
                uncertainty_reasons.append(
                    "Required reference index is missing or empty; biological novelty relative to a reference cannot be established."
                )
                decision_reasons.append(
                    "Abstaining as ambiguous: credible biological evidence present without species-level ID and no reference index."
                )
            elif audio_present and not image_present:
                if ref_sim_report.status == "computed" and acoustic_novelty:
                    # Wait: check if environmental noise strongly dominates and bio is borderline
                    if has_env and (max_env_conf or 0.0) > (max_bio_conf or 0.0) + 0.15:
                        decision = "ambiguous"
                        uncertainty_reasons.append(
                            "Competing biological and environmental acoustic classes prevent reliable novelty attribution."
                        )
                        decision_reasons.append(
                            "Abstaining as ambiguous because environmental noise score exceeds uncertain biological evidence."
                        )
                    else:
                        decision = "potentially_unfamiliar_biology"
                        novelty_basis = "acoustic_embedding_distance"
                        supporting.extend(acoustic_bio_classes[:3])
                        supporting.append(
                            f"Max cosine similarity to compatible YAMNet reference ({ref_sim_report.max_cosine_similarity:.4f}) "
                            f"is below novelty threshold ({policy.novelty_similarity_threshold:.2f})."
                        )
                        if anom_outlier is True and anom_score is not None:
                            supporting.append(
                                f"Corroborating Isolation Forest outlier score ({anom_score:.3f})."
                            )
                        decision_reasons.append(
                            "Classified as potentially_unfamiliar_biology: credible biological acoustic evidence combined with "
                            "high acoustic embedding distance from all documented reference recordings."
                        )
                        uncertainty_reasons.append(
                            "Acoustic novelty relative to local YAMNet reference does not prove a newly discovered species."
                        )
                elif ref_sim_report.status == "computed" and not acoustic_novelty:
                    decision = "ambiguous"
                    supporting.extend(acoustic_bio_classes[:3])
                    uncertainty_reasons.append(
                        f"Acoustic signal is close to existing reference recordings (cos={ref_sim_report.max_cosine_similarity:.4f} >= "
                        f"{policy.novelty_similarity_threshold:.2f}) but lacks a confident species-level ID."
                    )
                    decision_reasons.append(
                        "Abstaining as ambiguous: acoustic recording resembles reference space without a confirmed species prediction."
                    )
                else:
                    decision = "ambiguous"
                    novelty_basis = "insufficient_reference"
                    uncertainty_reasons.append(
                        f"Acoustic reference similarity unavailable ({ref_sim_report.status}); cannot confirm novelty."
                    )
                    decision_reasons.append(
                        "Abstaining as ambiguous because compatible acoustic reference embeddings are unavailable."
                    )
            else:
                # Image present (or multimodal) with only family/genus/coarse/low-confidence biological evidence
                decision = "ambiguous"
                novelty_basis = "visual_embedding_unavailable"
                supporting.extend(camera_animals[:3] or acoustic_bio_classes[:3])
                if supported_rank in {"genus", "family", "order", "class"}:
                    uncertainty_reasons.append(
                        f"Classification stopped at {supported_rank} level; higher taxonomic rank cannot become a species conclusion."
                    )
                uncertainty_reasons.append(
                    "Visual embedding similarity is unavailable in Phase 3 to establish visual novelty for non-species detections."
                )
                decision_reasons.append(
                    "Abstaining as ambiguous: biological detection lacks species-level support and visual embedding similarity is unavailable."
                )
        elif has_env and not bio_confidences:
            decision = "environmental_noise"
            supporting.extend((natural_env + artefact_env + visual_non_bio)[:4])
            decision_reasons.append(
                "Classified as environmental_noise based on supported non-biological environmental/artefact evidence and absence of biological detections."
            )
        elif has_env and bio_confidences and (max_bio_conf or 0.0) < policy.biological_evidence_confidence:
            # Rule C: do not discard uncertain biological calls as environmental noise blindly!
            if (max_bio_conf or 0.0) >= 0.20:
                decision = "ambiguous"
                contradicting.append(
                    f"Low-confidence biological signal ({max_bio_conf:.2f}) co-occurs with environmental evidence ({max_env_conf:.2f})."
                )
                uncertainty_reasons.append(
                    "Uncertain biological signal is not classified as environmental noise solely due to low classifier confidence."
                )
                decision_reasons.append(
                    "Abstaining as ambiguous to avoid suppressing a weak biological signal as environmental noise."
                )
            else:
                decision = "environmental_noise"
                supporting.extend((natural_env + artefact_env + visual_non_bio)[:4])
                decision_reasons.append(
                    "Classified as environmental_noise with dominant non-biological evidence."
                )
        else:
            decision = "ambiguous"
            uncertainty_reasons.append(
                "Insufficient biological, species-level, or environmental evidence to support a definitive category."
            )
            decision_reasons.append(
                "Abstaining as ambiguous because available model and signal evidence is below decision thresholds."
            )

        recommended = investigation_guidance(
            decision, novelty_basis, distinct_species[0].scientific_name if distinct_species else None
        )

        novelty_notes: list[str] = []
        if anom_outlier is True and not has_bio:
            novelty_notes.append(
                "Isolation Forest flagged a statistical outlier without biological evidence; an anomaly alone does not establish unfamiliar biology."
            )
        if image_present:
            novelty_notes.append(
                "Visual embedding similarity is unavailable (scheduled for self-supervised visual learning phase)."
            )

        novelty_report = NoveltyIndicatorsReport(
            reference_novelty_score=ref_novelty_score,
            acoustic_embedding_novelty=acoustic_novelty,
            reference_taxonomic_novelty=taxonomic_novelty,
            novelty_basis=novelty_basis,
            anomaly_score=anom_score,
            is_anomaly_outlier=anom_outlier,
            anomaly_baseline_status=anom_status,
            is_globally_unknown_claimed=False,
            notes=novelty_notes,
        )

        calibration_report = CalibrationStatusReport(
            status=policy.calibration_status,
            policy_version=policy.policy_version,
            calibration_sample_count=calibration_sample_count,
            scientific_performance_established=False,
            thresholds=policy,
        )

        original_predictions = {
            "vision_events": [e.model_dump(mode="json") for e in v_events],
            "wildlife_detections": [d.model_dump(mode="json") for d in w_dets],
            "audio_events": [e.model_dump(mode="json") for e in a_events],
            "birdnet_predictions": [b.model_dump(mode="json") for b in bn_preds],
            "fusion_relationships": (
                fusion_response.relationship_counts if fusion_response else None
            ),
        }

        return DiscoveryAnalysisResponse(
            observation_id=obs_id,
            decision_category=decision,
            candidate_species=candidates_sorted,
            supported_taxonomic_rank=supported_rank,
            original_model_predictions=original_predictions,
            biological_evidence=biological_evidence,
            environmental_evidence=environmental_evidence,
            reference_similarity=ref_sim_report,
            novelty_indicators=novelty_report,
            signal_quality=signal_quality,
            modality_availability=modality_availability,
            supporting_evidence=list(dict.fromkeys(supporting)),
            contradicting_evidence=list(dict.fromkeys(contradicting)),
            decision_reasons=decision_reasons,
            uncertainty_reasons=list(dict.fromkeys(uncertainty_reasons)),
            recommended_investigation=recommended,
            model_versions=model_versions or {},
            reference_version=reference_snapshot.metadata.index_id if reference_snapshot else None,
            calibration_status=calibration_report,
            warnings=list(dict.fromkeys(warnings)),
        )

    def _evaluate_reference_similarity(
        self,
        *,
        reference_snapshot: ReferenceIndexSnapshot | None,
        audio_embedding: EmbeddingRecord | None,
        candidates: list[CandidateSpeciesSummary],
        image_present: bool,
        exclude_source: str | None,
    ) -> tuple[ReferenceSimilarityReport, bool]:
        """Compute compatible acoustic cosine similarity and report visual embedding unavailability."""
        vis_status: Literal["unavailable_no_extractor", "not_applicable"] = (
            "unavailable_no_extractor" if image_present else "not_applicable"
        )
        vis_note = (
            "Visual embedding similarity is unavailable because YOLO11n, MegaDetector v5a, and SpeciesNet "
            "do not provide a validated visual embedding extractor; scheduled for self-supervised visual learning."
            if image_present
            else None
        )

        if reference_snapshot is None:
            return (
                ReferenceSimilarityReport(
                    status="missing_reference",
                    reference_available=False,
                    reference_count=0,
                    acoustic_reference_count=0,
                    visual_embedding_status=vis_status,
                    visual_embedding_note=vis_note,
                    notes=["No BioNovel reference index has been built yet."],
                ),
                False,
            )

        meta = reference_snapshot.metadata
        if meta.total_entries == 0:
            return (
                ReferenceSimilarityReport(
                    status="empty_reference",
                    reference_available=False,
                    reference_count=0,
                    acoustic_reference_count=0,
                    visual_embedding_status=vis_status,
                    visual_embedding_note=vis_note,
                    notes=["BioNovel reference index is empty."],
                ),
                False,
            )

        top_sp = next((c for c in candidates if c.is_species_level and c.scientific_name), None)
        in_ref_sp = (
            (top_sp.scientific_name.lower() in reference_snapshot.known_species_lower)
            if (top_sp and top_sp.scientific_name)
            else None
        )

        if audio_embedding is None:
            status_val: Literal["visual_embedding_unavailable", "no_query_embedding"] = (
                "visual_embedding_unavailable" if image_present else "no_query_embedding"
            )
            return (
                ReferenceSimilarityReport(
                    status=status_val,
                    reference_available=True,
                    reference_count=meta.total_entries,
                    acoustic_reference_count=len(reference_snapshot.acoustic_vectors),
                    visual_embedding_status=vis_status,
                    visual_embedding_note=vis_note,
                    reference_species_coverage=meta.known_species,
                    in_reference_species=in_ref_sp,
                    notes=[
                        vis_note
                        if vis_note
                        else "No query acoustic embedding provided for cosine similarity search."
                    ],
                ),
                False,
            )

        # Acoustic embedding comparison with strict model/version/dimension compatibility
        try:
            q_unit, _ = validate_and_normalize_vector(
                audio_embedding.vector,
                expected_dim=audio_embedding.embedding_dim,
                model_name=audio_embedding.model_name,
            )
        except InvalidMediaError as exc:
            return (
                ReferenceSimilarityReport(
                    status="incompatible_embedding_model",
                    reference_available=True,
                    reference_count=meta.total_entries,
                    acoustic_reference_count=len(reference_snapshot.acoustic_vectors),
                    embedding_model=audio_embedding.model_name,
                    model_version=audio_embedding.model_version,
                    embedding_dim=audio_embedding.embedding_dim,
                    visual_embedding_status=vis_status,
                    visual_embedding_note=vis_note,
                    reference_species_coverage=meta.known_species,
                    in_reference_species=in_ref_sp,
                    notes=[f"Invalid query acoustic embedding: {exc}"],
                ),
                True,
            )

        ref_vecs = [
            v
            for v in reference_snapshot.acoustic_vectors
            if not (exclude_source and v.source == exclude_source)
        ]
        if not ref_vecs:
            return (
                ReferenceSimilarityReport(
                    status="empty_reference",
                    reference_available=True,
                    reference_count=meta.total_entries,
                    acoustic_reference_count=0,
                    embedding_model=audio_embedding.model_name,
                    model_version=audio_embedding.model_version,
                    embedding_dim=audio_embedding.embedding_dim,
                    visual_embedding_status=vis_status,
                    visual_embedding_note=vis_note,
                    reference_species_coverage=meta.known_species,
                    in_reference_species=in_ref_sp,
                    notes=["No non-duplicate acoustic reference embeddings available for similarity."],
                ),
                False,
            )

        compatible: list[tuple[EmbeddingRecord, np.ndarray]] = []
        incompatible_found = False
        for rv in ref_vecs:
            if (
                rv.model_name.strip() != audio_embedding.model_name.strip()
                or rv.model_version.strip() != audio_embedding.model_version.strip()
                or rv.embedding_dim != audio_embedding.embedding_dim
            ):
                incompatible_found = True
                continue
            try:
                r_unit, _ = validate_and_normalize_vector(
                    rv.vector,
                    expected_dim=rv.embedding_dim,
                    model_name=rv.model_name,
                )
                compatible.append((rv, r_unit))
            except InvalidMediaError:
                continue

        if not compatible:
            return (
                ReferenceSimilarityReport(
                    status="incompatible_embedding_model" if incompatible_found else "empty_reference",
                    reference_available=True,
                    reference_count=meta.total_entries,
                    acoustic_reference_count=len(ref_vecs),
                    embedding_model=audio_embedding.model_name,
                    model_version=audio_embedding.model_version,
                    embedding_dim=audio_embedding.embedding_dim,
                    visual_embedding_status=vis_status,
                    visual_embedding_note=vis_note,
                    reference_species_coverage=meta.known_species,
                    in_reference_species=in_ref_sp,
                    notes=[
                        "Reference embeddings use an incompatible model architecture, version, or dimension."
                        if incompatible_found
                        else "No valid compatible acoustic reference vectors found."
                    ],
                ),
                incompatible_found,
            )

        ref_matrix = np.vstack([pair[1] for pair in compatible]).astype(np.float32, copy=False)
        scores = np.clip(ref_matrix @ q_unit, -1.0, 1.0)
        ranked = np.argsort(scores)[::-1][:5]

        entry_by_id = {
            e.sample_id: e for e in reference_snapshot.entries if e.modality == "audio"
        }
        matches: list[ReferenceNearestMatch] = []
        for raw_idx in ranked:
            idx = int(raw_idx)
            rv = compatible[idx][0]
            sid = str(rv.metadata.get("sample_id") or rv.embedding_id.removeprefix("bionovel-ref:"))
            entry = entry_by_id.get(sid)
            matches.append(
                ReferenceNearestMatch(
                    sample_id=sid,
                    source_dataset=entry.source_dataset if entry else str(rv.metadata.get("source_dataset") or "reference"),
                    source_record_id=entry.source_record_id if entry else rv.source,
                    species_label=entry.species_label if entry else rv.metadata.get("species_label"),
                    biological_label=entry.biological_label if entry else rv.metadata.get("biological_label"),
                    cosine_similarity=round(float(scores[idx]), 6),
                    embedding_model=rv.model_name,
                    model_version=rv.model_version,
                )
            )

        max_sim = round(float(scores[int(ranked[0])]), 6)
        top_k_sims = [float(scores[int(i)]) for i in ranked[:3]]
        mean_top_k = round(sum(top_k_sims) / len(top_k_sims), 6)
        dist = round(max(0.0, 1.0 - max_sim), 6)

        notes: list[str] = []
        if vis_note:
            notes.append(vis_note)
        notes.append(
            f"Computed cosine similarity against {len(compatible)} compatible {audio_embedding.model_name} v{audio_embedding.model_version} reference embeddings."
        )

        return (
            ReferenceSimilarityReport(
                status="computed",
                reference_available=True,
                reference_count=meta.total_entries,
                acoustic_reference_count=len(compatible),
                embedding_model=audio_embedding.model_name,
                model_version=audio_embedding.model_version,
                embedding_dim=audio_embedding.embedding_dim,
                max_cosine_similarity=max_sim,
                mean_top_k_similarity=mean_top_k,
                distance_to_nearest=dist,
                nearest_matches=matches,
                visual_embedding_status=vis_status,
                visual_embedding_note=vis_note,
                reference_species_coverage=meta.known_species,
                in_reference_species=in_ref_sp,
                notes=notes,
            ),
            False,
        )
