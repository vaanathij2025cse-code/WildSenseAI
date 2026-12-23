"""Refresh saved aggregate metrics without opening private exports or writing source reports."""
import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "evaluation/results"


def load(name):
    return json.loads((RESULTS / (name + ".json")).read_bytes())


def summary():
    quality = load("adaption_dataset_quality")
    status = load("adaption_integration_status")
    comparison = load("adaption_dataset_comparison")
    challenge = load("adaption_retrieval_evaluation")
    configs = comparison["configurations"]
    combined = configs["combined"]
    rare = comparison["image_and_rare_category_analysis"]
    n, eligible = quality["total_rows"], challenge["retrieval_cases"]
    if not (n and eligible and status["verified"] and len(status["sources"]) == 2
            and quality["sha256"] == status["sha256"] == challenge["dataset_sha256"] == combined["dataset_sha256"]
            and comparison["challenge_sha256"] == challenge["challenge_sha256"] == status["challenge_sha256"]
            and quality["accepted_rows"] == combined["indexed_rows"] == status["indexed_rows"] > 0
            and challenge["assisted"]["status"] == "evaluated"
            and comparison["retrieval_cases"] == eligible):
        raise ValueError("Missing or inconsistent two-export evidence")
    rows = [r for r in load("final_summary") if "/adaption_" not in r["evidence_source"]]
    for row in rows:
        name = row["metric_name"]
        if name.startswith(("previous_", "predicted_")):
            row["evaluation_method"] = ("Original" if name.startswith("previous") else "Experimental") + " four-way recognition"
        if name == "accuracy":
            row["metric_name"] = "cal_occupancy_accuracy"
    scope = f"Combined Adaption exports, {n} synthetic rows"

    def add(name, value, count, source, method, dataset=scope):
        rows.append(dict(metric_name=name, value=value, dataset_scope=dataset, evaluation_method=method,
                         sample_count=count, evidence_source=f"evaluation/results/adaption_{source}.json",
                         limitations="Synthetic guidance only. No expert review or field outcomes."))

    for name, field in [("rows", "total_rows"), ("accepted", "accepted_rows"), ("rejected", "rejected_rows")]:
        add(name, quality[field], n, "dataset_quality", "Schema and quality checks")
    add("indexed", status["indexed_rows"], n, "integration_status", "Saved local import record")
    cases = f"{eligible} eligible of {challenge['challenge_size']} fixed scenarios"
    for name, arm, field in [
        ("baseline_method", "baseline", "expected_method_coverage"),
        ("assisted_method", "assisted", "expected_method_coverage"),
        ("relevant_at_1", "assisted", "relevant_at_one"),
        ("relevant_at_3", "assisted", "relevant_at_k"),
        ("retrieval_coverage", "assisted", "retrieval_coverage"),
    ]:
        score = challenge[arm][field]
        saved = configs["rules" if arm == "baseline" else "combined"]["metrics"][field]
        if score != saved:
            raise ValueError("Challenge and comparison disagree")
        add(name, score, eligible, "retrieval_evaluation", f"{field} ({round(score * eligible)}/{eligible})",
            cases + (" / rules" if arm == "baseline" else " / combined"))
    add("first_only_assisted_method", configs["first_only"]["metrics"]["expected_method_coverage"],
        eligible, "dataset_comparison", "Expected method coverage", cases + " / historical first export only")
    add("rare_category_relevant_at_3", rare["combined_rare_r3"] / rare["rare_category_cases"],
        rare["rare_category_cases"], "dataset_comparison", "Rare category and method match at three")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="Staging path outside the checkout")
    target = parser.parse_args().output.resolve()
    if target.is_relative_to(RESULTS.parents[1]):
        parser.error("Stage outside the checkout")
    target.write_text(json.dumps(summary(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
