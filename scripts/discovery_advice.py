"""Replay evidence with and without the active index. No archive writes."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from backend.core.config import get_settings
from backend.engines.research_engine import Evidence, recommend
from backend.engines.research_index import Corpus, current
from backend.services.research_evidence import ghost_evidence, GhostPopulationService, GhostQuery


def pilot_evidence(p, kind, item):
    labels = sorted({e["label"] for e in item.get("events", [])})
    detection = item.get("detection", {})
    species = p.get("species") or {}
    facts = [f"Nearest local reference cosine {p['nearest'][0]['score']:.3f}", *p["warnings"]]
    if labels:
        facts.append("Acoustic recording window labels " + ", ".join(labels))
    if detection.get("label"):
        facts.append(f"Camera image detection {detection['label']} confidence {detection['confidence']:.2f}")
    if species:
        facts.append(f"SpeciesNet classifier {species['taxon']} confidence {species['score']:.2f}")
    decision = p["decision"]
    flags = {"no_evidence"} if decision == "insufficient_evidence" else set()
    if flags:
        decision = "ambiguous"
    tags = {kind}
    if decision == "environmental_noise":
        tags.add("noise")
    return Evidence(p["id"], "Pilot " + kind + " " + decision.replace("_", " "), facts,
                    tags, decision=decision, flags=flags, uncertainty=["Provisional reference comparison"])


def main():
    settings = get_settings()
    active = current(settings)
    assert active.provenance.verified
    base = Corpus(active.provenance.model_copy(update={"verified":False}), active.quality)
    out = root / "evaluation/results"
    rows = {}
    def compare(e):
        a, b = recommend(e, base), recommend(e, active)
        rows[e.source_id] = dict(category=b.category, evidence=e.facts, rules=a.recommended_actions,
                                 matches=[h.model_dump() for h in b.retrieved_examples],
                                 added=[m for m in b.recommended_actions if m not in a.recommended_actions],
                                 fallback=b.fallback_reason)
    catalog = json.loads((root / "outputs/discovery_v2/catalog.json").read_bytes())
    for kind, group in json.loads((out / "discovery_clusters.json").read_bytes()).items():
        for point in group["points"]:
            compare(pilot_evidence(point, kind, catalog[point["id"]]))
    service = GhostPopulationService(settings)
    for site, species in [("SITE-113", "SP07"), ("SITE-001", "SP01"), ("SITE-041", "SP04"),
                          ("SITE-070", "SP02"), ("SITE-095", "SP05")]:
        compare(ghost_evidence(service, GhostQuery(site_id=site, species_id=species, focus="loss")))
    print("hits",sum(bool(r["matches"]) for r in rows.values()),"added",sum(bool(r["added"]) for r in rows.values()))
    print([(k,len(v["matches"]),len(v["added"])) for k,v in rows.items() if k.startswith("SITE")])
    (out / "adaption_project_examples.json").write_text(json.dumps(dict(
        checksum=active.provenance.sha256, version=active.provenance.index_version, examples=rows), indent=2)+"\n")


if __name__ == "__main__":
    main()
