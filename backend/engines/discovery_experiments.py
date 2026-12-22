"""Exploratory pilot experiments. Never fit parameters to the frozen outcomes."""
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA


def mix(x, noise, db):
    noise = np.resize(noise, x.shape)
    rms = lambda z: float(np.sqrt(np.mean(z*z)))
    if min(rms(x), rms(noise)) < 1e-7:
        raise ValueError("SNR undefined for silence")
    y = x + noise * (rms(x)/rms(noise)) * 10**(-db/20)
    return y/max(1., float(np.abs(y).max()))


def robust(rows, names, vectors, model, sound, read, validation):
    refs = [s for s in rows if s.modality == "audio" and s.split == "reference"]
    noises = {name: next(s for s in refs if names[s.source_record_id] == name)
              for name in ("rain", "wind", "sea_waves")}
    biology = [s for s in refs if s.biological_label == "biological"]
    # Prefer validation sources. Ensure several distinct biological sources.
    sources = sorted(biology, key=lambda s: s.sample_id not in validation)[:3]
    excluded = {r.sample_id for r in [*sources, *noises.values()]}
    pool = [s for s in refs if s.sample_id not in excluded and s.biological_label in ("noise", "biological")]
    result = []

    def classify(x, name, src=None, db=None):
        silent = np.max(np.abs(x)) < 1e-6
        for prefix, label in [("", "YAMNet"), ("ssl_", "Masked Mel")]:
            row = dict(model=label, source=src.sample_id if src else None, condition=name, snr=db,
                       prediction="insufficient_evidence", similarity=None)
            result.append(row)
            if silent:
                continue
            z = model.vector(x) if prefix else sound(x)[0]
            best = {kind: max(float(z @ vectors[prefix+s.sample_id]) for s in pool if s.biological_label == kind)
                    for kind in ("biological", "noise")}
            row.update(best, prediction=max(best, key=best.get), novelty=1-max(best.values()))
            if src:
                row["similarity"] = float(z @ vectors[prefix+src.sample_id])

    for src in sources:
        x = read(src)
        classify(x, "clean", src)
        classify(np.round(x*32)/32, "quantized", src)
        for name, noise in noises.items():
            for db in (20, 10, 0):
                classify(mix(x, read(noise), db), name, src, db)
    for name, noise in noises.items():
        classify(read(noise), name+" only")
    classify(np.zeros(16000), "silence")
    summary = []
    for label in ("YAMNet", "Masked Mel"):
        subset = [r for r in result if r["model"] == label]
        clean = {r["source"]: r for r in subset if r["condition"] == "clean"}
        for r in subset:
            if r["source"] and r["similarity"] is not None:
                base = clean[r["source"]]
                r.update(changed=base["prediction"] != r["prediction"], drift=r["novelty"]-base["novelty"])
        for db in (20, 10, 0):
            mix_rows = [r for r in subset if r["snr"] == db]
            summary.append(dict(model=label, snr=db, count=len(mix_rows),
                                changes=sum(r["changed"] for r in mix_rows),
                                similarity=float(np.mean([r["similarity"] for r in mix_rows])),
                                novelty_shift=float(np.mean([r["drift"] for r in mix_rows])),
                                biological=sum(r["prediction"] == "biological" for r in mix_rows),
                                noise_false_positives=sum(r["prediction"] == "biological" and not r["source"]
                                                          for r in subset)))
    return dict(synthetic=True, distinct_sources=len(excluded), noise_controls=3,
                noise_ids={k:v.sample_id for k,v in noises.items()}, summary=summary, trials=result)


def neighbors(key, vectors, refs, prefix=""):
    return sorted([dict(id=s.sample_id, score=float(vectors[prefix+key] @ vectors[prefix+s.sample_id]),
                        label=s.common_name or s.biological_label)
                   for s in refs if s.sample_id != key], key=lambda hit: -hit["score"])


def recognize(item, hits, covered, threshold):
    """Use only observable predictions, signal properties and reference metadata."""
    best = hits[0]
    if item["kind"] == "audio":
        if not item["events"]:
            return "insufficient_evidence", ["No usable acoustic windows"]
        if best["label"] == "noise" and best["score"] >= threshold:
            return "environmental_noise", ["Similar to environmental control"]
        return "ambiguous", ["Insufficient species-level acoustic coverage"]
    det = item["detection"]
    confidence = det["confidence"] or 0
    species = item.get("species")
    if species and species["score"] >= .7 and species["detection"] >= .45:
        name = species["taxon"]
        if species["conflict"]:
            return "ambiguous", ["Multiple high-confidence taxa"]
        if name in covered:
            if best["label"] == name and best["score"] >= threshold:
                return "known_species", []
            return "ambiguous", ["SpeciesNet and local visual support differ"]
        if ((confidence >= .45 and det["label"] in name.split()) or
                (best["score"] < threshold and species["score"] >= .9)):
            return "potentially_unfamiliar_biology", ["Pretrained taxon outside local coverage"]
        return "ambiguous", ["Local coverage gap without corroboration"]
    if confidence < .45:
        return "insufficient_evidence", ["Weak or missing animal crop"]
    if det["label"] in covered and best["label"] == det["label"] and best["score"] >= threshold:
        return "known_species", []
    if "species" not in item and (confidence >= .7 and det["label"] not in covered and best["score"] < threshold
            and len({h["label"] for h in hits[:3]}) > 1):
        return "potentially_unfamiliar_biology", ["Strong detection with weak, mixed local matches"]
    return "ambiguous", ["Insufficient agreement between detector and local references"]


def cluster(points, vectors, eps):
    matrix = np.stack([vectors[p["id"]] for p in points])
    coords = PCA(n_components=2, svd_solver="full").fit_transform(matrix)
    labels = DBSCAN(metric="cosine", eps=eps, min_samples=2).fit_predict(matrix)
    for p, xy, label in zip(points, coords, labels):
        p.update(x=float(xy[0]), y=float(xy[1]), cluster=int(label))
    groups = []
    for label in sorted(set(labels)):
        for ids in ([np.array([i]) for i in np.where(labels == label)[0]] if label == -1
                    else [np.where(labels == label)[0]]):
            members = [points[i] for i in ids]
            mid = int(np.argmax((matrix[ids] @ matrix[ids].T).mean(axis=1)))
            distinct = len({p["group"] or p["id"] for p in members})
            components = dict(recurrence=min(3, distinct-1),
                              unfamiliar=sum(p["decision"] == "potentially_unfamiliar_biology" for p in members),
                              caution=-sum(bool(p["warnings"]) for p in members))
            groups.append(dict(cluster=int(label), representative=members[mid]["id"], size=len(ids),
                               distinct=distinct, components=components, priority=sum(components.values()),
                               ids=[p["id"] for p in members]))
    return dict(points=points, groups=sorted(groups, key=lambda g: -g["priority"]), eps=eps)
