"""Search using an actual indexed instruction and optionally review a real record."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.config import get_settings
from backend.engines.adaption_dataset import validate_many
from backend.engines.research_engine import recommend
from backend.engines.research_index import RECEIPT, current
from backend.schemas.research import RecommendationRequest
from backend.services.research_evaluation import challenges
from backend.services.research_evidence import resolve_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--observation-id")
    group.add_argument("--ghost", nargs=2, metavar=("SITE", "SPECIES"))
    args = parser.parse_args()
    settings = get_settings()
    corpus = current(settings)
    print(corpus.provenance.status)
    if corpus.index:
        receipt = json.loads((settings.adaption_dataset_dir / RECEIPT).read_bytes())
        sources = [Path(s["path"]) for s in receipt.get("sources", []) if s.get("path")]
        if not sources and receipt.get("source"):
            sources = [Path(receipt["source"])]
        _, rows = validate_many(sources, [case["query"] for case in challenges()])
        example, query = rows[0]
        print(f"Synthetic example self-search (diagnostic only; source: {example.source_filename})")
        for hit in corpus.index.search(query, example.category, 3, corpus.provenance.threshold):
            print(hit.model_dump_json(indent=2))
    if args.observation_id or args.ghost:
        request = RecommendationRequest(
            observation_id=args.observation_id,
            ghost=dict(site_id=args.ghost[0], species_id=args.ghost[1], focus="loss") if args.ghost else None,
        )
        print(recommend(resolve_evidence(settings, request), corpus).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
