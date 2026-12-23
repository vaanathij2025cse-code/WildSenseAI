"""Run with python -m scripts.audit_ghost_validation. Never writes production models."""
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

from backend.engines import ghost_intelligence_engine as g


def audit(directory):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    sites = {s["site_id"]: s for s in read(g.ARTIFACT_SITES)}
    species = {s["species_id"]: s for s in read(g.ARTIFACT_SPECIES)}
    habitat = {(s["site_id"], s["wave"]): s for s in read(g.ARTIFACT_HABITAT)}
    labels = {(r["site_id"], r["species_id"], r["wave"]): int(r["occupied"])
              for r in read(g.ARTIFACT_REF_CAL)}
    surveys, outputs = read(g.ARTIFACT_SURVEYS), read(g.ARTIFACT_DETECTOR)
    all_records = g.build_modeling_records(read(g.ARTIFACT_FEATURES), surveys, outputs)
    g.validate_partition(all_records, read(g.ARTIFACT_REF_CAL), sites)
    records = [r for r in all_records if r["split"] == "CAL"]
    by_key = {r["key"]: r for r in records}
    groups = np.array([r["site_id"] for r in records])
    y = np.array([labels[r["key"]] for r in records])
    raw, calibrated = np.zeros(len(y)), np.zeros(len(y))
    truth, decisions, folds = [], [], []
    family = "logistic_regression"

    def predict(train, test):
        # Even the visit model receives labels for training sites only.
        allowed = set(groups[train])
        assert allowed.isdisjoint(groups[test])
        visits, index = g._build_visit_table(
            surveys, outputs, species, habitat, sites,
            {k: v for k, v in labels.items() if k[0] in allowed})
        a, b = [records[i] for i in train], [records[i] for i in test]
        x, z, _ = g._cross_fit_visit_features(
            [r["key"] for r in a], groups[train], [r["key"] for r in b], visits, index)
        model = g._build_model_pipeline(family, seed=g.RANDOM_SEED)
        model.fit(g._assemble_matrix(a, x), y[train])
        return model.predict_proba(g._assemble_matrix(b, z))[:, 1]

    for train, test in GroupKFold(5).split(y, groups=groups):
        held = set(groups[test])
        scores = np.full(len(y), np.nan)
        for a, b in GroupKFold(4).split(y[train], groups=groups[train]):
            scores[train[b]] = predict(train[a], train[b])
        scores[test] = raw[test] = predict(train, test)
        assert np.isfinite(scores).all()
        scaler = g._fit_platt_scaler(scores[train], y[train])
        calibrated[test] = g._apply_platt_scaler(scaler, scores[test])
        # Fixed raw LR for loss. Withhold all outer test labels from threshold tuning.
        predictions = {r["key"]: dict(occupancy_probability=round(float(scores[i]), 6),
                                       raw_detected_flag=r["raw_detected_flag"])
                       for i, r in enumerate(records)}
        rows, metrics, _ = g._run_local_loss_analysis(
            predictions, by_key, {k: v for k, v in labels.items() if k[0] not in held},
            sites, species)
        threshold = metrics["selected_threshold"]
        folds.append(dict(test_sites=sorted(held), threshold=threshold))
        for row in rows:
            s, p = row["site_id"], row["species_id"]
            if s in held:
                truth.append(labels[s, p, "W0"] == 1 and labels[s, p, "W3"] == 0)
                decisions.append(row["loss_probability"] >= threshold)
        print("Finished fold", len(folds), threshold, flush=True)
    assert len(truth) * 4 == len(y)
    return dict(dataset_zip_sha256=read(g.ARTIFACT_MANIFEST)["zip_sha256"],
                family=family, feature_schema_hash=g.FEATURE_SCHEMA_HASH,
                folds=folds, occupancy_rows=len(y), loss_pairs=len(truth),
                raw_brier=brier_score_loss(y, raw), sigmoid_brier=brier_score_loss(y, calibrated),
                loss_f1=f1_score(truth, decisions), loss_precision=precision_score(truth, decisions),
                loss_recall=recall_score(truth, decisions))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    from backend.core.config import get_settings
    cfg = get_settings()
    state = g.check_artifact_staleness(cfg.ghost_population_processed_dir, cfg.ghost_models_dir,
                                       cfg.ghost_population_zip_path)
    if state["is_stale"] or not state.get("trained_at"):
        raise SystemExit("Prepare and train on the current archive before auditing")
    report = audit(cfg.ghost_population_processed_dir)
    report["training_run"] = state["trained_at"]
    print(report)
    (root / "evaluation/results/ghost_nested_validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
