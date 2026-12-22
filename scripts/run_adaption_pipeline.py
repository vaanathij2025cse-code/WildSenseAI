"""Credit-safe Adaption AI dataset optimization pipeline CLI.

Defaults strictly to dry-run / estimate-only mode. Never executes a credit-consuming
Adaption optimization job without explicit `--approve` confirmation.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.config import Settings
from backend.integrations.adaption_client import (
    ADAPTION_COLUMN_MAPPING,
    AdaptionApprovalRequiredError,
    AdaptionClient,
    AdaptionError,
    validate_exported_adaption_jsonl,
)


def _state_path(dataset_dir: Path) -> Path:
    return dataset_dir / "adaption_state.json"


def _load_state(dataset_dir: Path) -> dict[str, Any]:
    path = _state_path(dataset_dir)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state(dataset_dir: Path, payload: dict[str, Any]) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    _state_path(dataset_dir).write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="WildSense AI Phase 4 Adaption AI Pipeline (estimate-first, approval-gated)."
    )
    parser.add_argument(
        "--mode",
        choices=["status", "dry-run", "estimate", "execute", "import-artifact"],
        default="dry-run",
        help="Default is 'dry-run' (no network or credit spend).",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Explicit authorization flag required when --mode execute is requested.",
    )
    parser.add_argument("--dataset-name", default="wildsense-bionovel-reasoning-dev-v1")
    parser.add_argument("--max-rows", type=int, default=100)
    parser.add_argument("--artifact-file", type=Path, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--credits-consumed", type=float, default=None)
    args = parser.parse_args()

    settings = Settings.from_env()
    dataset_dir = settings.adaption_dataset_dir
    upload_file = dataset_dir / "reasoning_adaption_upload.jsonl"
    manifest_file = dataset_dir / "dataset_manifest.json"
    state = _load_state(dataset_dir)

    if not upload_file.is_file() or not manifest_file.is_file():
        print(
            json.dumps(
                {
                    "integration_state": "not_configured" if not settings.adaption_api_key else "not_configured",
                    "error": "Prepared reasoning dataset not found. Run scripts/prepare_adaption_dataset.py first.",
                },
                indent=2,
            )
        )
        return 1

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    dev_count = int(manifest.get("dev_count", 0))
    client = AdaptionClient(
        api_key=settings.adaption_api_key,
        base_url=settings.adaption_api_base_url,
        timeout_sec=settings.adaption_timeout_sec,
    )

    if args.mode in {"status", "dry-run"}:
        plan = {
            "mode": args.mode,
            "credentials_configured": client.is_configured,
            "api_base_url": client.base_url,
            "upload_file": str(upload_file.relative_to(ROOT)),
            "upload_sha256": manifest.get("adaption_upload_sha256"),
            "dev_record_count": dev_count,
            "eval_record_count": manifest.get("eval_count", 0),
            "column_mapping": ADAPTION_COLUMN_MAPPING,
            "planned_operation": "Adaptive Data optimization (POST /api/v1/datasets/{dataset_id}/adapt)",
            "credit_safety": "Dry-run only; 0 credits spent. Explicit approval required before any paid job.",
            "current_state": state or {"integration_state": "dataset_prepared"},
        }
        if not state:
            _save_state(
                dataset_dir,
                {
                    "integration_state": "dataset_prepared",
                    "dataset_prepared": True,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        print(json.dumps(plan, indent=2))
        return 0

    if args.mode == "import-artifact":
        if args.artifact_file is None or not args.artifact_file.is_file():
            print("Provide an existing --artifact-file JSONL exported from Adaption.", file=sys.stderr)
            return 2
        out_accepted = dataset_dir / "adapted_validated.jsonl"
        accepted, summary = validate_exported_adaption_jsonl(
            args.artifact_file,
            dataset_id=args.dataset_id or state.get("adaption_dataset_id"),
            run_id=args.run_id or state.get("adaption_run_id"),
            operation="adapt_manual_or_sdk_import",
            input_record_count=dev_count,
            job_status="completed",
            credits_consumed=args.credits_consumed,
            output_accepted_path=out_accepted,
        )
        new_state = {
            **state,
            "integration_state": "integration_verified" if accepted else "failed",
            "adaption_dataset_id": summary.dataset_id,
            "adaption_run_id": summary.run_id,
            "actual_operation": summary.operation,
            "job_status": summary.job_status,
            "actual_credits_consumed": summary.credits_consumed,
            "adapted_record_count": summary.accepted_record_count,
            "artifact_sha256": summary.exported_file_sha256,
            "artifact_validation": summary.model_dump(mode="json"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_state(dataset_dir, new_state)
        print(json.dumps(summary.model_dump(mode="json"), indent=2))
        return 0 if accepted else 1

    # Online operations ("estimate" or "execute") require credentials
    if not client.is_configured:
        print(
            json.dumps(
                {
                    "integration_state": "dataset_prepared",
                    "credentials_configured": False,
                    "blocked_reason": "ADAPTION_API_KEY is not set in the environment.",
                    "manual_upload_file": str(upload_file.relative_to(ROOT)),
                    "column_mapping": ADAPTION_COLUMN_MAPPING,
                },
                indent=2,
            )
        )
        return 2

    try:
        dataset_id = args.dataset_id or state.get("adaption_dataset_id")
        if not dataset_id:
            up = client.upload_jsonl_file(upload_file, name=args.dataset_name)
            dataset_id = up["dataset_id"]

        est = client.estimate_adaptation(
            dataset_id,
            column_mapping=ADAPTION_COLUMN_MAPPING,
            max_rows=args.max_rows,
            idempotency_key=f"wildsense-est-{manifest.get('adaption_upload_sha256', 'v1')[:12]}",
        )
        quote_summary = {
            "operation": est.operation,
            "dataset_id": dataset_id,
            "dataset_size_rows": min(dev_count, args.max_rows),
            "estimated_credits": est.estimated_credits,
            "estimated_minutes": est.estimated_minutes,
            "available_credits": est.available_credits,
            "expected_deliverable": "Adaption-optimized & grounded scientific reasoning JSONL artifact",
            "necessary": True,
        }

        if args.mode == "estimate" or not args.approve:
            _save_state(
                dataset_dir,
                {
                    **state,
                    "integration_state": "awaiting_approval",
                    "adaption_dataset_id": dataset_id,
                    "actual_operation": "adapt_estimate",
                    "estimated_credits": est.estimated_credits,
                    "job_status": "awaiting_approval",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            print("APPROVAL REQUIRED BEFORE CREDIT-CONSUMING EXECUTION:")
            print(json.dumps(quote_summary, indent=2))
            if args.mode == "execute" and not args.approve:
                raise AdaptionApprovalRequiredError(
                    "Pass --approve explicitly after reviewing the credit estimate to run optimization."
                )
            return 0

        # Explicit user approval granted (`--mode execute --approve`)
        run_res = client.run_adaptation(
            dataset_id,
            approved=True,
            column_mapping=ADAPTION_COLUMN_MAPPING,
            max_rows=args.max_rows,
            idempotency_key=f"wildsense-run-{manifest.get('adaption_upload_sha256', 'v1')[:12]}",
        )
        run_id = run_res.get("run_id") or run_res.get("job_id")
        _save_state(
            dataset_dir,
            {
                **state,
                "integration_state": "job_running",
                "adaption_dataset_id": dataset_id,
                "adaption_run_id": run_id,
                "actual_operation": "adapt",
                "estimated_credits": est.estimated_credits,
                "job_status": run_res.get("status", "submitted"),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        print(json.dumps({"submitted": True, "dataset_id": dataset_id, "run_id": run_id, "response": run_res}, indent=2))
        return 0
    except AdaptionError as exc:
        _save_state(
            dataset_dir,
            {
                **state,
                "integration_state": "failed",
                "error": str(exc),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        print(f"Adaption pipeline error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
