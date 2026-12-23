"""Official Adaption Labs REST API integration with strict credit safety & artifact validation.

Verified against https://docs.adaptionlabs.ai/:
- Base URL: https://api.prod.adaptionlabs.ai
- Auth: Authorization: Bearer $ADAPTION_API_KEY
- Upload flow: POST /api/v1/datasets/upload/initiate -> PUT presigned upload_url -> POST /api/v1/datasets/upload/complete
- Status & Metadata: GET /api/v1/datasets/{dataset_id}/status & GET /api/v1/datasets/{dataset_id}
- Credit Estimation (Dry-Run): POST /api/v1/datasets/{dataset_id}/adapt with {"estimate": true, ...}
- Optimization Execution (Approval Required): POST /api/v1/datasets/{dataset_id}/adapt
- Export: GET /api/v1/datasets/{dataset_id}/download?fileFormat=jsonl
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from backend.schemas.scientific_reasoning import (
    AdaptionArtifactValidationSummary,
    ReasoningCompletion,
)

logger = logging.getLogger("wildsense.integrations.adaption")

ADAPTION_COLUMN_MAPPING: dict[str, Any] = {
    "prompt": "prompt",
    "completion": "completion",
    "context": ["context"],
}

_BINOMIAL_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+[a-z-]{2,})\b")
_NON_TAXON_CAPITALIZED = frozenset(
    {
        "WildSense AI",
        "BioNovel Discovery",
        "SpeciesNet",
        "BirdNET",
        "MegaDetector",
        "YAMNet",
        "Isolation Forest",
        "AudioSet",
        "Snapshot Serengeti",
        "Indian Peafowl",
    }
)
_NON_GENUS_FIRST_WORDS = frozenset(
    {
        "Visual", "Audio", "Signal", "Reference", "Missing", "Supported", "Unsupported",
        "Family", "Genus", "Order", "Class", "Species", "Unknown", "No", "The", "This",
        "That", "These", "Confirm", "Verify", "Review", "Inspect", "Collect", "Prioritize",
        "Classified", "Abstaining", "Abstained", "Biological", "Environmental", "Acoustic",
        "Multimodal", "Taxonomic", "Synthetic", "Real", "Observed", "Detected", "Candidate",
        "Pretrained", "Provisional", "Uncalibrated", "Calibration", "Max", "Min", "Low",
        "High", "Strong", "Weak", "Moderate", "Multiple", "Conflicting", "Competing",
        "Both", "Only", "All", "Some", "Any", "None", "Insufficient", "Inadequate",
        "Repeated", "Unusual", "Ecological", "Geographic", "Seasonal", "Camera", "Empty",
        "Blank", "Silent", "Silence", "Clipped", "Blurred", "Obstructed", "Overlapping",
        "Bird", "Rain", "Wind", "Water", "Engine", "Vehicle", "Dog", "Frog", "Cat",
        "Top", "Nearest", "Rail", "Wild", "Domestic", "Livestock", "Human", "Power",
    }
)
_ENGLISH_SECOND_WORDS = frozenset(
    {
        "and", "or", "in", "on", "at", "to", "for", "of", "by", "with", "from", "was",
        "is", "are", "were", "be", "been", "not", "no", "the", "a", "an", "as", "if",
        "per", "that", "this", "via", "when", "without", "may", "can", "could", "must",
        "should", "would", "only", "above", "below", "between", "under", "over", "into",
        "frame", "frames", "image", "images", "audio", "signal", "signals", "call", "calls",
        "sound", "sounds", "detection", "detections", "observation", "observations",
        "evidence", "species", "rank", "level", "family", "genus", "order", "class",
        "record", "records", "sample", "samples", "reference", "index", "model", "models",
        "score", "scores", "confidence", "threshold", "policy", "status", "noise",
        "rain", "wind", "animal", "animals", "biology", "biological", "wildlife",
        "abstained", "abstaining", "classified", "confirmed", "detected", "present",
        "missing", "unavailable", "available", "unknown", "unfamiliar", "supported",
        "unsupported", "provisional", "uncalibrated", "scientific", "cosine", "similarity",
        "embedding", "embeddings", "distance", "novelty", "outlier", "anomalies", "anomaly",
        "quality", "metadata", "context", "prediction", "predictions", "candidate", "candidates",
        "peafowl", "buffalo", "zebra", "giraffe", "impala", "lion", "tiger", "elephant",
        "vocalization", "vocalizations", "activity", "pattern", "patterns", "category",
        "taxonomic", "compatible", "transport", "tools", "surface", "leaves", "waves",
    }
)
_NEW_SPECIES_CLAIM_RE = re.compile(
    r"\b(proves?\s+(?:a\s+)?new\s+species|newly\s+discovered\s+species|confirmed\s+new\s+species)\b",
    re.IGNORECASE,
)


class AdaptionError(RuntimeError):
    """Base error for Adaption API interactions."""


class AdaptionAuthError(AdaptionError):
    """Raised when ADAPTION_API_KEY is missing or rejected (401/403)."""


class AdaptionCreditError(AdaptionError):
    """Raised when Adaption credits are insufficient or exhausted (402/429)."""


class AdaptionApprovalRequiredError(AdaptionError):
    """Raised if a credit-consuming Adaption operation is attempted without explicit approval."""


class AdaptionNetworkError(AdaptionError):
    """Raised on network/timeout/unexpected HTTP failures."""


@dataclass(slots=True)
class AdaptionEstimate:
    """Dry-run credit and duration estimate returned by Adaption API."""

    dataset_id: str
    operation: str
    estimated_credits: float | None
    estimated_minutes: float | None
    available_credits: float | None
    raw_response: dict[str, Any]


def validate_reasoning_grounding(
    *,
    context: dict[str, Any],
    completion: ReasoningCompletion,
) -> list[str]:
    """Validate that a completion does not invent species, confidences, or new-species claims."""
    errors: list[str] = []

    expected_decision = context.get("decision_category")
    if expected_decision and completion.decision_category != expected_decision:
        errors.append(
            f"decision_category_mismatch:{completion.decision_category}!={expected_decision}"
        )

    combined_text = " ".join(
        [
            completion.evidence_summary,
            *completion.supporting_evidence,
            *completion.contradicting_evidence,
            completion.recommended_investigation,
        ]
    )

    if _NEW_SPECIES_CLAIM_RE.search(combined_text):
        errors.append("claims_new_species_discovery")

    # Gather ground-truth species & labels from context
    known_species_in_ctx: set[str] = set()
    known_labels_in_ctx: set[str] = set()
    for cand in context.get("candidate_species", []) or []:
        sci = str(cand.get("scientific_name") or "").strip()
        if sci:
            known_species_in_ctx.add(sci.lower())
            known_labels_in_ctx.add(sci.lower())
    orig = context.get("original_model_predictions") or {}
    for ev_list_key in ("vision_events", "audio_events"):
        for ev in orig.get(ev_list_key, []) or []:
            if ev.get("species"):
                known_species_in_ctx.add(str(ev["species"]).strip().lower())
            if ev.get("label"):
                known_labels_in_ctx.add(str(ev["label"]).strip().lower())
    for wd in orig.get("wildlife_detections", []) or []:
        if wd.get("scientific_name"):
            known_species_in_ctx.add(str(wd["scientific_name"]).strip().lower())
        if wd.get("common_name"):
            known_labels_in_ctx.add(str(wd["common_name"]).strip().lower())

    # Check any scientific binomial mentioned in supporting evidence or summary
    supporting_text = " ".join([completion.evidence_summary, *completion.supporting_evidence])
    for match in _BINOMIAL_RE.findall(supporting_text):
        if match in _NON_TAXON_CAPITALIZED:
            continue
        first, second = match.split(None, 1)
        if (
            first in _NON_GENUS_FIRST_WORDS
            or second in _ENGLISH_SECOND_WORDS
            or second.endswith("-level")
            or match.lower() in known_labels_in_ctx
            or first.lower() in known_labels_in_ctx
        ):
            continue
        if (
            match.lower() not in known_species_in_ctx
            and f"not {match}".lower() not in supporting_text.lower()
            and "absent" not in supporting_text.lower()
        ):
            errors.append(f"unsupported_species_claim:{match}")

    # Check unsupported species-level claim when supported_taxonomic_rank is not species
    rank = str(context.get("supported_taxonomic_rank") or "none").lower()
    if rank not in {"species", "subspecies"} and completion.decision_category == "known_species":
        errors.append(f"known_species_without_species_rank:{rank}")

    # Check biological evidence invention if context has has_biological_evidence=False
    bio = context.get("biological_evidence") or {}
    if bio.get("has_biological_evidence") is False and completion.decision_category in {
        "known_species",
        "potentially_unfamiliar_biology",
    }:
        errors.append("invents_biological_decision_without_biological_evidence")

    return errors


def validate_exported_adaption_jsonl(
    jsonl_path: Path,
    *,
    dataset_id: str | None = None,
    run_id: str | None = None,
    operation: str | None = None,
    input_record_count: int = 0,
    job_status: str | None = None,
    credits_consumed: float | None = None,
    output_accepted_path: Path | None = None,
) -> tuple[list[dict[str, Any]], AdaptionArtifactValidationSummary]:
    """Parse, validate, ground-check, and deduplicate an exported Adaption JSONL artifact."""
    raw_bytes = jsonl_path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    lines = [ln for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]

    accepted: list[dict[str, Any]] = []
    rejection_reasons: dict[str, int] = {}
    seen_prompts: set[str] = set()
    synthetic_count = 0

    def _reject(reason: str) -> None:
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    for idx, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            _reject("malformed_json")
            continue
        if not isinstance(row, dict):
            _reject("non_object_row")
            continue

        prompt = row.get("prompt")
        raw_ctx = row.get("context")
        raw_comp = row.get("completion")
        if not isinstance(prompt, str) or not prompt.strip():
            _reject("missing_prompt")
            continue

        if isinstance(raw_ctx, str):
            try:
                ctx = json.loads(raw_ctx)
            except json.JSONDecodeError:
                _reject("malformed_context_json")
                continue
        elif isinstance(raw_ctx, dict):
            ctx = raw_ctx
        else:
            _reject("missing_context")
            continue

        if isinstance(raw_comp, str):
            try:
                comp_dict = json.loads(raw_comp)
            except json.JSONDecodeError:
                _reject("malformed_completion_json")
                continue
        elif isinstance(raw_comp, dict):
            comp_dict = raw_comp
        else:
            _reject("missing_completion")
            continue

        try:
            completion = ReasoningCompletion.model_validate(comp_dict)
        except ValidationError:
            _reject("invalid_completion_schema")
            continue

        # Provenance & duplicate checks
        prov = row.get("provenance")
        if not isinstance(prov, dict) or not row.get("record_id"):
            _reject("missing_provenance")
            continue

        norm_key = f"{prompt.strip().lower()}::{completion.decision_category}"
        if norm_key in seen_prompts:
            _reject("duplicate_record")
            continue

        ground_errors = validate_reasoning_grounding(context=ctx, completion=completion)
        if ground_errors:
            for ge in ground_errors:
                _reject(ge.split(":", 1)[0])
            continue

        seen_prompts.add(norm_key)
        if row.get("synthetic_status") == "synthetic_scenario" or prov.get("adaption_generated"):
            synthetic_count += 1

        accepted.append(
            {
                "record_id": str(row["record_id"]),
                "prompt": prompt.strip(),
                "context": ctx,
                "completion": completion.model_dump(mode="json"),
                "provenance": {
                    **prov,
                    "adaption_dataset_id": dataset_id,
                    "adaption_run_id": run_id,
                    "validated_row_index": idx,
                },
                "source_sample_ids": row.get("source_sample_ids") or [],
                "synthetic_status": row.get("synthetic_status") or "synthetic_scenario",
                "scenario_group": row.get("scenario_group") or "adaption_optimized",
                "split": "dev",
                "schema_version": str(row.get("schema_version") or "1.0"),
            }
        )

    if output_accepted_path is not None and accepted:
        output_accepted_path.parent.mkdir(parents=True, exist_ok=True)
        output_accepted_path.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in accepted) + "\n",
            encoding="utf-8",
        )

    summary = AdaptionArtifactValidationSummary(
        dataset_id=dataset_id,
        run_id=run_id,
        operation=operation,
        input_record_count=input_record_count,
        output_record_count=len(lines),
        accepted_record_count=len(accepted),
        rejected_record_count=sum(rejection_reasons.values()),
        synthetic_record_count=synthetic_count,
        rejection_reasons=rejection_reasons,
        job_status=job_status,
        timestamp=datetime.now(timezone.utc),
        credits_consumed=credits_consumed,
        exported_file_sha256=file_sha,
        schema_version="1.0",
    )
    return accepted, summary


class AdaptionClient:
    """HTTP client for official Adaption Labs Adaptive Data REST endpoints."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.prod.adaptionlabs.ai",
        timeout_sec: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self._transport = transport

    @property
    def is_configured(self) -> bool:
        return self._api_key is not None

    def _require_key(self) -> str:
        if not self._api_key:
            raise AdaptionAuthError(
                "ADAPTION_API_KEY is not configured. Set ADAPTION_API_KEY in your environment "
                "or upload the prepared JSONL manually in the Adaption dashboard."
            )
        return self._api_key

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_sec,
            transport=self._transport,
        )

    def _headers(self) -> dict[str, str]:
        token = self._require_key()
        return {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

    def _handle_response(self, resp: httpx.Response) -> dict[str, Any]:
        if resp.status_code in {401, 403}:
            raise AdaptionAuthError(f"Adaption authentication failed ({resp.status_code}).")
        if resp.status_code == 402:
            raise AdaptionCreditError("Adaption credit balance exhausted (HTTP 402).")
        if resp.status_code == 429:
            raise AdaptionCreditError("Adaption rate/quota limit reached (HTTP 429).")
        if resp.status_code >= 400:
            raise AdaptionNetworkError(
                f"Adaption API returned HTTP {resp.status_code}: {resp.text[:400]}"
            )
        try:
            data = resp.json()
            return data if isinstance(data, dict) else {"data": data}
        except ValueError as exc:
            raise AdaptionNetworkError(f"Invalid JSON returned by Adaption API: {exc}") from exc

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._require_key()
        try:
            with self._client() as client:
                resp = client.request(
                    method,
                    path,
                    headers=self._headers(),
                    json=json_body,
                    params=params,
                )
            return self._handle_response(resp)
        except (AdaptionError,):
            raise
        except httpx.HTTPError as exc:
            raise AdaptionNetworkError(f"Adaption network error: {exc}") from exc

    def upload_jsonl_file(self, file_path: Path, *, name: str) -> dict[str, Any]:
        """Execute official 3-step presigned upload: initiate -> PUT S3 -> complete."""
        if not file_path.is_file():
            raise AdaptionError(f"Upload file not found: {file_path}")
        file_bytes = file_path.read_bytes()
        init_res = self._request_json(
            "POST",
            "/api/v1/datasets/upload/initiate",
            json_body={"name": name, "file_format": "jsonl"},
        )
        upload_url = init_res.get("upload_url")
        dataset_id = init_res.get("dataset_id")
        s3_key = init_res.get("s3_key")
        if not upload_url or not dataset_id:
            raise AdaptionNetworkError(
                "Adaption upload/initiate response missing 'upload_url' or 'dataset_id'."
            )
        try:
            with httpx.Client(timeout=self.timeout_sec, transport=self._transport) as s3_client:
                put_resp = s3_client.put(
                    str(upload_url),
                    content=file_bytes,
                    headers={"Content-Type": "application/jsonl"},
                )
            if put_resp.status_code >= 400:
                raise AdaptionNetworkError(
                    f"Presigned upload PUT failed with HTTP {put_resp.status_code}"
                )
        except httpx.HTTPError as exc:
            raise AdaptionNetworkError(f"Presigned upload PUT failed: {exc}") from exc

        complete_payload: dict[str, Any] = {"dataset_id": dataset_id}
        if s3_key:
            complete_payload["s3_key"] = s3_key
        complete_res = self._request_json(
            "POST",
            "/api/v1/datasets/upload/complete",
            json_body=complete_payload,
        )
        return {"dataset_id": dataset_id, "s3_key": s3_key, "complete": complete_res}

    def get_dataset_status(self, dataset_id: str) -> dict[str, Any]:
        """Poll GET /api/v1/datasets/{dataset_id}/status."""
        return self._request_json("GET", f"/api/v1/datasets/{dataset_id}/status")

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        """Fetch GET /api/v1/datasets/{dataset_id}."""
        return self._request_json("GET", f"/api/v1/datasets/{dataset_id}")

    def estimate_adaptation(
        self,
        dataset_id: str,
        *,
        column_mapping: dict[str, Any] | None = None,
        max_rows: int = 100,
        idempotency_key: str | None = None,
    ) -> AdaptionEstimate:
        """Run estimate-only dry-run quote via POST /api/v1/datasets/{dataset_id}/adapt (estimate=true)."""
        job_spec: dict[str, Any] = {"max_rows": max_rows}
        if idempotency_key:
            job_spec["idempotency_key"] = idempotency_key
        payload = {
            "column_mapping": column_mapping or ADAPTION_COLUMN_MAPPING,
            "job_specification": job_spec,
            "estimate": True,
        }
        data = self._request_json(
            "POST",
            f"/api/v1/datasets/{dataset_id}/adapt",
            json_body=payload,
        )
        return AdaptionEstimate(
            dataset_id=dataset_id,
            operation="adapt",
            estimated_credits=(
                float(data["estimated_credits_consumed"])
                if data.get("estimated_credits_consumed") is not None
                else (
                    float(data["estimated_credits"])
                    if data.get("estimated_credits") is not None
                    else None
                )
            ),
            estimated_minutes=(
                float(data["estimated_minutes"])
                if data.get("estimated_minutes") is not None
                else None
            ),
            available_credits=(
                float(data["available_credits"])
                if data.get("available_credits") is not None
                else None
            ),
            raw_response=data,
        )

    def run_adaptation(
        self,
        dataset_id: str,
        *,
        approved: bool = False,
        column_mapping: dict[str, Any] | None = None,
        max_rows: int = 100,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Execute credit-consuming dataset optimization ONLY when approved=True."""
        if not approved:
            raise AdaptionApprovalRequiredError(
                "Explicit user approval (approved=True) is required before submitting any "
                "credit-consuming Adaption optimization job."
            )
        job_spec: dict[str, Any] = {"max_rows": max_rows}
        if idempotency_key:
            job_spec["idempotency_key"] = idempotency_key
        payload = {
            "column_mapping": column_mapping or ADAPTION_COLUMN_MAPPING,
            "job_specification": job_spec,
            "estimate": False,
        }
        return self._request_json(
            "POST",
            f"/api/v1/datasets/{dataset_id}/adapt",
            json_body=payload,
        )

    def download_dataset(self, dataset_id: str, *, file_format: str = "jsonl") -> bytes:
        """Download processed dataset via GET /api/v1/datasets/{dataset_id}/download."""
        try:
            with self._client() as client:
                resp = client.get(
                    f"/api/v1/datasets/{dataset_id}/download",
                    headers=self._headers(),
                    params={"fileFormat": file_format},
                )
            if resp.status_code in {401, 403}:
                raise AdaptionAuthError(f"Adaption authentication failed ({resp.status_code}).")
            if resp.status_code == 402:
                raise AdaptionCreditError("Adaption credit balance exhausted (HTTP 402).")
            if resp.status_code >= 400:
                raise AdaptionNetworkError(
                    f"Adaption download failed ({resp.status_code}): {resp.text[:300]}"
                )
            return resp.content
        except AdaptionError:
            raise
        except httpx.HTTPError as exc:
            raise AdaptionNetworkError(f"Adaption download network error: {exc}") from exc
