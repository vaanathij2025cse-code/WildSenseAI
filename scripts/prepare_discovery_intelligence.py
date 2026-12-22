"""Prepare the offline pilot. No network, runtime fitting or changes to the frozen report."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(YOLO_OFFLINE="true", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import numpy as np
import torch
from backend.core.config import get_settings
from backend.engines.dataset_engine import safe_path
from backend.engines.representations import RATE, train, waveform, visual, unit
from backend.engines.yamnet_adapter import YamnetAudioClassifier
from backend.services.dataset_service import DatasetService

OUT = ROOT / "outputs/discovery_v2"
REPORT = ROOT / "evaluation/results"


def save(name, data):
    (REPORT / ("discovery_" + name + ".json")).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def prepare(args):
    cfg = get_settings()
    torch.set_num_threads(args.threads)
    catalog = DatasetService(cfg).validate()
    if not catalog.plan or catalog.path != "pilot/manifest.jsonl" or any(s.errors for s in catalog.rows):
        raise ValueError("Restore the validated pilot and frozen plan")
    rows = [s for s in catalog.rows if s.modality in ("image", "audio")]
    if len(set(s.sha256 for s in rows)) != len(rows):
        raise ValueError("Duplicate media")
    OUT.mkdir(parents=True, exist_ok=True)
    path = lambda s: safe_path(cfg.datasets_dir, s.relative_path)
    read = lambda s: waveform(path(s))
    checkpoint = OUT / "masked-mel-v1.pt"
    if args.reuse:
        from backend.engines.representations import reload_model, split_audio
        report = json.loads((REPORT / "discovery_training.json").read_text())
        a, b = split_audio(rows)
        if any(report[key] != [s.sample_id for s in group] for key, group in
               (("training_ids", a), ("validation_ids", b))):
            raise ValueError("Changed training partition")
        model = reload_model(checkpoint)
    else:
        model, report = train(rows, read, checkpoint, args.epochs)
        save("training", report)
    print("Training", report["mse"][-1], flush=True)
    yam = YamnetAudioClassifier(cfg.yamnet_model_path, cfg.yamnet_class_map_path)
    yam.load()

    def sound(x):
        out = yam.infer_waveform(x, RATE, confidence_threshold=.0, top_k=1)
        return unit(out.embeddings.mean(axis=0)), [dict(label=p.label, confidence=p.confidence,
                start=p.metadata.get("start_sec", i*.48)) for i, p in enumerate(out.predictions)]

    index = OUT / "features.npz"
    meta = OUT / "catalog.json"
    if not args.reuse or not index.exists():
        from ultralytics import YOLO
        if not cfg.yolo_model_path.is_file():
            raise FileNotFoundError(cfg.yolo_model_path)
        yolo = YOLO(str(cfg.yolo_model_path))
        vectors, items = {}, {}
        for s in rows:
            key = s.sample_id
            item = items[key] = dict(path=s.relative_path, split=s.split, kind=s.modality,
                                     group=s.recording_group, digest=s.sha256)
            if s.modality == "image":
                vectors[key], item["detection"] = visual(yolo, path(s))
            else:
                x = read(s)
                vectors[key], item["events"] = sound(x)
                vectors["ssl_"+key] = model.vector(x)
        np.savez(index, **vectors)
        meta.write_text(json.dumps(items), encoding="utf8")
    items = json.loads(meta.read_text())
    if any(items[s.sample_id]["digest"] != s.sha256 or items[s.sample_id]["split"] != s.split for s in rows):
        raise ValueError("Changed pilot")
    print("Features", len(items), flush=True)
    return rows, items, dict(np.load(index)), model, sound, read


def classified(path, taxa):
    candidates = []
    for det in json.loads(path.read_text())["detections"]:
        c = det.get("processed_classification") or {}
        parts = c.get("class", "").split(";")
        if len(parts) == 7 and parts[4] and parts[5] and det["label"] == "animal":
            latin = " ".join(parts[4:6]).lower()
            candidates.append(dict(taxon=taxa.get(latin, parts[6]), score=c["score"], detection=det["conf"]))
    if candidates:
        best = max(candidates, key=lambda c: c["score"]*c["detection"])
        best["conflict"] = any(c["taxon"] != best["taxon"] and c["score"] >= .7 for c in candidates)
        return best


def experiments(rows, items, vectors, model, sound, read):
    from backend.engines.discovery_experiments import cluster, neighbors, recognize, robust
    from sklearn.metrics import f1_score
    training = json.loads((REPORT / "discovery_training.json").read_text())
    names = {r["source_record_id"]: r.get("category") for r in
             map(json.loads, (ROOT / "datasets/pilot/manifest.jsonl").read_text(encoding="utf8").splitlines())}
    noise = robust(rows, names, vectors, model, sound, read, set(training["validation_ids"]))
    save("robustness", noise)
    print(noise["summary"], flush=True)
    frozen = json.loads((REPORT / "open_set_evaluation.json").read_text(encoding="utf8"))
    truth = {r["sample_id"]: r for r in frozen["per_sample_outcomes"]}
    groups, thresholds, outcomes, ranks = {}, {}, [], []
    for kind in ("audio", "image"):
        subset = [s for s in rows if s.modality == kind]
        refs = [s for s in subset if s.split == "reference" and (kind == "audio" or s.common_name)]
        covered = sorted({s.common_name for s in refs if s.common_name})
        taxa = {s.scientific_name.lower(): s.common_name for s in refs if s.scientific_name}
        # Lower quartile of the pooled development nearest-neighbor similarities.
        dev = refs + [s for s in subset if s.split == "calibration"]
        sims = [neighbors(s.sample_id, vectors, refs)[0]["score"] for s in dev]
        threshold = thresholds[kind] = float(np.quantile(sims, .25))
        points = []
        for s in subset:
            key = s.sample_id
            hits = neighbors(key, vectors, refs)
            item = items[key]
            if kind == "image" and s.split != "reference":
                item["species"] = classified(OUT / (s.sha256+".json"), taxa)
            decision, warnings = recognize(item, hits, covered, threshold)
            point = dict(id=key, group=item["group"], split=s.split, nearest=hits[:3],
                         decision=decision, warnings=warnings, novelty=1-hits[0]["score"])
            if kind == "audio":
                point["masked"] = neighbors(key, vectors, refs, "ssl_")[:3]
            else:
                point["detection"] = item["detection"]
                point["species"] = item.get("species")
                point["represented"] = (item.get("species") or {}).get("taxon", item["detection"]["label"]) in covered
            points.append(point)
            if s.split == "test":
                record = truth[key]
                outcomes.append(dict(id=key, expected=record["expected_category"],
                                     previous=record["predicted_category"], predicted=decision))
                if kind == "image" and s.common_name in covered:
                    ranks.append(next(i for i,h in enumerate(hits,1) if h["label"] == s.common_name))
        groups[kind] = cluster(points, vectors, .35 if kind == "audio" else float(1-np.median(sims)))
        groups[kind]["covered"] = covered
        groups[kind]["references"] = {s.sample_id:s.common_name or s.biological_label for s in refs}
    save("clusters", groups)
    save("visual", dict(model="YOLO11n supervised layer 9", dimensions=256, ranks=ranks,
                        recall1=sum(r == 1 for r in ranks)/len(ranks),
                        recall3=sum(r <= 3 for r in ranks)/len(ranks),
                        mrr=sum(1/r for r in ranks)/len(ranks)))
    scored = [r for r in outcomes if r["expected"]]
    metrics = {}
    for field in ("previous", "predicted"):
        expected = [r["expected"] for r in scored]
        output = [r[field] for r in scored]
        metrics[field] = dict(correct=sum(a == b for a,b in zip(expected, output)), n=len(scored),
                              macro_f1=f1_score(expected, output, labels=sorted(set(expected)), average="macro"),
                              false_known=sum(a != "known_species" and b == "known_species"
                                              for a,b in zip(expected, output)),
                              classes={c: dict(correct=sum(a == b == c for a,b in zip(expected, output)),
                                               n=expected.count(c)) for c in sorted(set(expected))})
    print(metrics)
    save("recognition", dict(version="pilot-v2", provisional=True, previously_observed=True,
                             thresholds=thresholds, metrics=metrics, observations=outcomes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--epochs", type=int, choices=range(1, 101), default=12)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    prepared = prepare(args)
    import subprocess
    subprocess.run([str(get_settings().speciesnet_python_path), str(ROOT / "scripts/pilot_species.py")], check=True)
    experiments(*prepared)
