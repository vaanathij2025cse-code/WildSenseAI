"""Deterministic software tests for Adaption client, credit safety, and artifact validation."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from backend.integrations.adaption_client import (
    AdaptionApprovalRequiredError,
    AdaptionAuthError,
    AdaptionClient,
    AdaptionCreditError,
    AdaptionNetworkError,
    validate_exported_adaption_jsonl,
    validate_reasoning_grounding,
)
from backend.schemas.scientific_reasoning import ReasoningCompletion


def test_explicit_negation_does_not_hide_other_claims():
    from backend.engines.adaption_dataset import has_unsupported_claim

    caution = "Non-detection cannot be equated with confirmed absence."
    assert not has_unsupported_claim(caution)
    assert not has_unsupported_claim("A new species cannot be confirmed from this clip.")
    assert not has_unsupported_claim("Low coverage does not imply local extinction.")
    for claim in ("Local extinction.", "Confirmed absence.", "A new species was discovered."):
        assert has_unsupported_claim(caution + " " + claim)
        assert has_unsupported_claim(claim + " " + caution)


def test_adaption_missing_and_invalid_credentials_and_network_errors() -> None:
    unconfigured = AdaptionClient(api_key=None)
    assert unconfigured.is_configured is False
    with pytest.raises(AdaptionAuthError):
        unconfigured.get_dataset_status("ds-1")

    def _auth_fail(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "Invalid API key"})

    bad_client = AdaptionClient(api_key="pt_invalid", transport=httpx.MockTransport(_auth_fail))
    with pytest.raises(AdaptionAuthError):
        bad_client.get_dataset_status("ds-1")

    def _credit_fail(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"detail": "Insufficient credits"})

    broke_client = AdaptionClient(api_key="pt_live_test", transport=httpx.MockTransport(_credit_fail))
    with pytest.raises(AdaptionCreditError):
        broke_client.estimate_adaptation("ds-1")

    def _net_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Offline network unreachable", request=request)

    net_client = AdaptionClient(api_key="pt_live_test", transport=httpx.MockTransport(_net_fail))
    with pytest.raises(AdaptionNetworkError):
        net_client.get_dataset("ds-1")


def test_adaption_approval_gate_and_dry_run_estimate() -> None:
    seen_payloads: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "dataset_id": "ds-123",
                "estimated_credits_consumed": 12.5,
                "estimated_minutes": 2.0,
                "available_credits": 1250.0,
            },
        )

    client = AdaptionClient(api_key="pt_live_test", transport=httpx.MockTransport(_handler))

    # Dry-run estimate works and explicitly sends estimate=True
    est = client.estimate_adaptation("ds-123", max_rows=60)
    assert est.estimated_credits == 12.5
    assert est.available_credits == 1250.0
    assert seen_payloads[-1]["estimate"] is True

    # Execution without approval MUST be blocked before any HTTP request
    with pytest.raises(AdaptionApprovalRequiredError):
        client.run_adaptation("ds-123", approved=False)
    assert len(seen_payloads) == 1

    # Explicit approval permits execution
    res = client.run_adaptation("ds-123", approved=True, max_rows=60)
    assert res["dataset_id"] == "ds-123"
    assert seen_payloads[-1]["estimate"] is False


def test_exported_artifact_validation_rejects_malformed_duplicates_and_unsupported_claims(
    tmp_path: Path,
) -> None:
    valid_ctx = {
        "decision_category": "ambiguous",
        "supported_taxonomic_rank": "family",
        "candidate_species": [{"scientific_name": "Bovidae", "taxon_rank": "family", "confidence": 0.88}],
        "biological_evidence": {"has_biological_evidence": True},
        "original_model_predictions": {},
    }
    valid_comp = {
        "decision_category": "ambiguous",
        "evidence_summary": "Family-level Bovidae detection abstained as ambiguous without species support.",
        "supporting_evidence": ["Bovidae family detection (0.88)."],
        "contradicting_evidence": [],
        "uncertainty_reasons": ["Higher taxonomic rank cannot be promoted to species."],
        "recommended_investigation": "Inspect frame manually.",
        "scientific_limitations": ["Visual embedding similarity unavailable."],
    }

    bad_claim_comp = {
        **valid_comp,
        "decision_category": "known_species",
        "evidence_summary": "Proves a new species Panthera tigris discovered.",
    }
    hallucinated_sp_comp = {
        **valid_comp,
        "evidence_summary": "Observed Panthera leo in the image.",
        "supporting_evidence": ["Panthera leo confirmed."],
    }

    artifact = tmp_path / "exported.jsonl"
    rows = [
        # 1. Valid record
        json.dumps(
            {
                "record_id": "adp-1",
                "prompt": "Analyze family-level Bovidae observation",
                "context": valid_ctx,
                "completion": valid_comp,
                "provenance": {"origin": "adaption", "adaption_generated": True},
                "synthetic_status": "synthetic_scenario",
                "scenario_group": "family_level",
            }
        ),
        # 2. Exact duplicate prompt+category -> rejected
        json.dumps(
            {
                "record_id": "adp-dup",
                "prompt": "Analyze family-level Bovidae observation",
                "context": valid_ctx,
                "completion": valid_comp,
                "provenance": {"origin": "adaption"},
            }
        ),
        # 3. Malformed JSON line -> rejected
        "{not valid json",
        # 4. Unsupported known_species & new species claim -> rejected
        json.dumps(
            {
                "record_id": "adp-bad-claim",
                "prompt": "Analyze bad claim",
                "context": valid_ctx,
                "completion": bad_claim_comp,
                "provenance": {"origin": "adaption"},
            }
        ),
        # 5. Invented species mention not in context -> rejected
        json.dumps(
            {
                "record_id": "adp-hallucinated",
                "prompt": "Analyze hallucination",
                "context": valid_ctx,
                "completion": hallucinated_sp_comp,
                "provenance": {"origin": "adaption"},
            }
        ),
    ]
    artifact.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_clean = tmp_path / "accepted.jsonl"
    accepted, summary = validate_exported_adaption_jsonl(
        artifact,
        dataset_id="ds-mock",
        run_id="run-mock",
        operation="adapt",
        input_record_count=5,
        output_accepted_path=out_clean,
    )
    assert len(accepted) == 1
    assert accepted[0]["record_id"] == "adp-1"
    assert summary.accepted_record_count == 1
    assert summary.rejected_record_count >= 4
    assert summary.synthetic_record_count == 1
    assert "malformed_json" in summary.rejection_reasons
    assert "duplicate_record" in summary.rejection_reasons
    assert summary.exported_file_sha256 is not None

    # Direct grounding check for inventing biological decision when has_biological_evidence=False
    noise_ctx = {
        "decision_category": "environmental_noise",
        "supported_taxonomic_rank": "none",
        "biological_evidence": {"has_biological_evidence": False},
    }
    bad_bio_comp = ReasoningCompletion(
        decision_category="known_species",
        evidence_summary="Observed known wildlife species.",
        recommended_investigation="Verify species.",
    )
    errs = validate_reasoning_grounding(context=noise_ctx, completion=bad_bio_comp)
    assert "invents_biological_decision_without_biological_evidence" in errs
