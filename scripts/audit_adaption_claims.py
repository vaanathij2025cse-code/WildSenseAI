"""Offline, aggregate-only replay of the original rule. Never publishes completion text."""
import json
import re
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.engines import adaption_dataset as ds
from backend.services.research_evaluation import challenges
from backend.core.config import get_settings


def audit():
    path = ds.locate(get_settings().adaption_dataset_dir, None)
    counts = Counter()
    terms = Counter()
    current = ds.has_unsupported_claim
    def original(content):
        matches = [m for rule in (ds.EXTINCTION_CLAIM, ds.DISCOVERY_CLAIM) for m in rule.finditer(content)]
        if not matches:
            return False
        for m in matches:
            terms[m.group().lower()] += 1
        if not current(content):
            counts["explicit_caution"] += 1
        elif re.search(r"rather than|insufficient|cannot|uncertain|does not|no evidence", content, re.I):
            counts["caution_language_needs_review"] += 1
        else:
            counts["other_unresolved"] += 1
        return True

    prompts = [c["query"] for c in challenges()]
    with patch.object(ds, "has_unsupported_claim", original):
        q, _ = ds.validate(path, prompts)
    return dict(original=q.model_dump(), original_claim_screen=dict(counts),
                term_occurrences=dict(terms.most_common(10)))


if __name__ == "__main__":
    result = audit()
    print(result)
    (ROOT / "evaluation/results/adaption_claim_audit.json").write_text(json.dumps(result, indent=2)+"\n")
