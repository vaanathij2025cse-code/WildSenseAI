"""Detection-aware occupancy modeling, loss analysis, sampling-bias & uncertainty engine (Phase 4B-4D).

Scientific posture:
- Supervised detection-aware probabilistic estimator with cross-fitted visit-level
  detection probability P(det=1 | occupied=1, x_visit) and false-positive probability
  P(det=1 | occupied=0, x_visit) likelihood-ratio features.
- NOT a Bayesian/MCMC hierarchical occupancy model.
- Uses strict GroupKFold(n_splits=5) grouped by site_id on CAL sites only.
- Fits all imputers, encoders, scalers, visit models, and calibration inside training folds.
- BLIND sites never influence preprocessing, hyperparameter selection, calibration, or model selection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.engines.ghost_engine import (
    sha256_file,
    ARTIFACT_DETECTOR,
    ARTIFACT_FEATURES,
    ARTIFACT_HABITAT,
    ARTIFACT_MANIFEST,
    ARTIFACT_REF_CAL,
    ARTIFACT_SITES,
    ARTIFACT_SPECIES,
    ARTIFACT_SURVEYS,
)
from backend.engines.ghost_optimizer import (
    compute_site_priorities,
    load_optimization_config,
    optimize_field_verification,
)

MODEL_SCHEMA_VERSION = "ghost-occ-v1"
RANDOM_SEED = 42
WAVES_ORDER = ["W0", "W1", "W2", "W3"]

CATEGORICAL_FEATURES = ["region", "guild", "audio_camera_agreement"]

NUMERIC_BASE_FEATURES = [
    "wave_idx",
    "total_scheduled_surveys",
    "valid_operational_surveys",
    "failed_surveys",
    "missing_observation_count",
    "total_scheduled_minutes",
    "total_active_minutes",
    "active_hours",
    "operational_effort_ratio",
    "valid_detection_count",
    "positive_detection_count",
    "detection_rate",
    "detections_per_active_hour",
    "mean_valid_model_score",
    "max_valid_model_score",
    "min_valid_model_score",
    "std_valid_model_score",
    "p25_valid_model_score",
    "p50_valid_model_score",
    "p75_valid_model_score",
    "p90_valid_model_score",
    "event_count_sum",
    "event_count_mean",
    "event_count_max",
    "audio_valid_detections",
    "audio_positive_detections",
    "audio_detection_rate",
    "audio_score_mean",
    "audio_score_max",
    "camera_valid_detections",
    "camera_positive_detections",
    "camera_detection_rate",
    "camera_score_mean",
    "camera_score_max",
    "audio_suitability",
    "camera_suitability",
    "conservation_weight",
    "noise_index_mean",
    "obstruction_index_mean",
    "rain_index_mean",
    "firmware_f1_frac",
    "firmware_f2_frac",
    "tod_dawn_frac",
    "tod_day_frac",
    "tod_night_frac",
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
    "elevation_m",
    "initial_isolation",
    "quality_issue_count",
    "miss_habitat",
    "miss_noise",
    "miss_obstruction",
    "miss_rain",
    "miss_no_valid_visits",
    "miss_no_valid_scores",
    # Interactions
    "int_effort_x_audio_suit",
    "int_effort_x_camera_suit",
    "int_noise_x_audio_suit",
    "int_rain_x_audio_suit",
    "int_obstr_x_camera_suit",
    "int_audio_det_x_suit",
    "int_camera_det_x_suit",
    "int_mean_score_x_effort",
    "int_max_score_x_valid",
    "int_canopy_x_intact",
    "int_audio_minus_cam_det",
]

VISIT_DERIVED_FEATURES = [
    "visit_llr_sum",
    "visit_llr_mean",
    "visit_p1_mean",
    "visit_p0_mean",
    "visit_expected_det_if_present",
    "visit_expected_det_if_absent",
    "visit_excess_detections",
]

ALL_NUMERIC_FEATURES = NUMERIC_BASE_FEATURES + VISIT_DERIVED_FEATURES
FEATURE_SCHEMA_HASH = hashlib.sha256(
    json.dumps({"num": ALL_NUMERIC_FEATURES, "cat": CATEGORICAL_FEATURES}).encode("utf-8")
).hexdigest()[:16]


def _safe_float(v: Any) -> float:
    if v is None:
        return float("nan")
    try:
        f = float(v)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _clean_json_num(v: Any, digits: int = 6) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def _entropy_norm(p: np.ndarray) -> np.ndarray:
    pc = _clip_prob(p, 1e-9)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def _is_valid_survey(s: dict[str, Any]) -> bool:
    sched = s.get("scheduled_minutes")
    active = s.get("active_minutes")
    return (
        s.get("effort_status") == "valid_operational"
        and sched is not None
        and active is not None
        and 0 < active <= sched
    )


def _build_visit_table(
    surveys: list[dict[str, Any]],
    detector_outputs: list[dict[str, Any]],
    species_map: dict[str, dict[str, Any]],
    habitat_map: dict[tuple[str, str], dict[str, Any]],
    sites_map: dict[str, dict[str, Any]],
    ref_cal_map: dict[tuple[str, str, str], int],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], list[int]]]:
    """Build valid visit records with visit-level features for cross-fitted detection/FP models."""
    srv_map = {s["survey_id"]: s for s in surveys}
    visits: list[dict[str, Any]] = []
    pair_to_visit_idx: dict[tuple[str, str, str], list[int]] = defaultdict(list)

    for d in detector_outputs:
        srvid = d["survey_id"]
        spid = d["species_id"]
        srv = srv_map.get(srvid)
        if srv is None or not _is_valid_survey(srv):
            continue
        rep_det = d.get("reported_detection")
        if rep_det is None:
            continue

        sid = srv["site_id"]
        wave = srv["wave"]
        sp = species_map.get(spid, {})
        hab = habitat_map.get((sid, wave), {})
        site = sites_map.get(sid, {})
        mod = srv.get("modality") or ""
        is_audio = 1.0 if mod == "audio" else 0.0
        is_cam = 1.0 if mod == "camera" else 0.0
        suit = float(sp.get("audio_suitability") or 0.5) if is_audio else float(sp.get("camera_suitability") or 0.5)
        active = float(srv.get("active_minutes") or 0.0)
        sched = float(srv.get("scheduled_minutes") or 1.0)
        fw_f2 = 1.0 if srv.get("firmware") == "F2" else 0.0
        tod = srv.get("time_of_day") or ""

        idx = len(visits)
        visits.append(
            {
                "site_id": sid,
                "species_id": spid,
                "wave": wave,
                "split": site.get("split", "BLIND"),
                "y_det": int(rep_det),
                "y_occ": ref_cal_map.get((sid, spid, wave)),  # None for BLIND
                "x": [
                    is_audio,
                    is_cam,
                    suit,
                    active / 60.0,
                    active / max(sched, 1.0),
                    _safe_float(srv.get("noise_index")),
                    _safe_float(srv.get("obstruction_index")),
                    _safe_float(srv.get("rain_index")),
                    fw_f2,
                    1.0 if tod == "dawn" else 0.0,
                    1.0 if tod == "night" else 0.0,
                    _safe_float(hab.get("canopy_fraction")),
                    _safe_float(hab.get("disturbance_index")),
                    _safe_float(d.get("model_score")),
                    _safe_float(d.get("event_count")),
                ],
                "x_env_only": [
                    is_audio,
                    is_cam,
                    suit,
                    active / 60.0,
                    active / max(sched, 1.0),
                    _safe_float(srv.get("noise_index")),
                    _safe_float(srv.get("obstruction_index")),
                    _safe_float(srv.get("rain_index")),
                    fw_f2,
                    1.0 if tod == "dawn" else 0.0,
                    1.0 if tod == "night" else 0.0,
                    _safe_float(hab.get("canopy_fraction")),
                    _safe_float(hab.get("disturbance_index")),
                ],
            }
        )
        pair_to_visit_idx[(sid, spid, wave)].append(idx)

    return visits, pair_to_visit_idx


def _fit_visit_models(
    X_env: np.ndarray,
    y_det: np.ndarray,
    y_occ: np.ndarray,
) -> tuple[Pipeline, Pipeline]:
    """Fit P(det=1 | occ=1, env) and P(det=1 | occ=0, env) strictly on training fold visits."""
    m_present = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED)),
        ]
    )
    m_absent = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED)),
        ]
    )
    mask1 = y_occ == 1
    mask0 = y_occ == 0
    m_present.fit(X_env[mask1], y_det[mask1])
    m_absent.fit(X_env[mask0], y_det[mask0])
    return m_present, m_absent


def _aggregate_visit_likelihood(
    keys: list[tuple[str, str, str]],
    pair_to_visit_idx: dict[tuple[str, str, str], list[int]],
    visits: list[dict[str, Any]],
    p1_all: np.ndarray,
    p0_all: np.ndarray,
) -> np.ndarray:
    """Aggregate visit-level conditional detection/FP probabilities to site-species-wave rows."""
    out = np.full((len(keys), len(VISIT_DERIVED_FEATURES)), np.nan, dtype=float)
    for row_i, k in enumerate(keys):
        vidxs = pair_to_visit_idx.get(k, [])
        if not vidxs:
            continue
        p1 = _clip_prob(p1_all[vidxs], 1e-4)
        p0 = _clip_prob(p0_all[vidxs], 1e-4)
        yd = np.array([visits[j]["y_det"] for j in vidxs], dtype=float)
        ll_1 = yd * np.log(p1) + (1.0 - yd) * np.log(1.0 - p1)
        ll_0 = yd * np.log(p0) + (1.0 - yd) * np.log(1.0 - p0)
        llr = ll_1 - ll_0
        out[row_i, 0] = float(np.sum(llr))
        out[row_i, 1] = float(np.mean(llr))
        out[row_i, 2] = float(np.mean(p1))
        out[row_i, 3] = float(np.mean(p0))
        out[row_i, 4] = float(np.sum(p1))
        out[row_i, 5] = float(np.sum(p0))
        out[row_i, 6] = float(np.sum(yd) - np.sum(p0))
    return out


def _cross_fit_visit_features(
    train_keys: list[tuple[str, str, str]],
    train_sites: np.ndarray,
    eval_keys: list[tuple[str, str, str]],
    visits: list[dict[str, Any]],
    pair_to_visit_idx: dict[tuple[str, str, str], list[int]],
) -> tuple[np.ndarray, np.ndarray, tuple[Pipeline, Pipeline]]:
    """Inner site-grouped cross-fitting for visit detection/FP likelihood features (zero leakage)."""
    train_site_set = set(train_sites.tolist())
    # Gather visit indices belonging to training sites
    tr_v_idx = [i for i, v in enumerate(visits) if v["site_id"] in train_site_set and v["y_occ"] is not None]
    X_env_all = np.array([v["x_env_only"] for v in visits], dtype=float)
    y_det_all = np.array([v["y_det"] for v in visits], dtype=int)
    y_occ_all = np.array([v["y_occ"] if v["y_occ"] is not None else -1 for v in visits], dtype=int)
    v_sites_all = np.array([v["site_id"] for v in visits])

    p1_oof = np.full(len(visits), np.nan, dtype=float)
    p0_oof = np.full(len(visits), np.nan, dtype=float)

    tr_v_arr = np.array(tr_v_idx, dtype=int)
    gkf = GroupKFold(n_splits=3)
    for in_tr, in_va in gkf.split(tr_v_arr, y_det_all[tr_v_arr], v_sites_all[tr_v_arr]):
        gi_tr = tr_v_arr[in_tr]
        gi_va = tr_v_arr[in_va]
        m1, m0 = _fit_visit_models(X_env_all[gi_tr], y_det_all[gi_tr], y_occ_all[gi_tr])
        p1_oof[gi_va] = m1.predict_proba(X_env_all[gi_va])[:, 1]
        p0_oof[gi_va] = m0.predict_proba(X_env_all[gi_va])[:, 1]

    tr_feats = _aggregate_visit_likelihood(train_keys, pair_to_visit_idx, visits, p1_oof, p0_oof)

    # Fit final fold visit models on all training fold visits, apply to eval_keys
    full_m1, full_m0 = _fit_visit_models(X_env_all[tr_v_arr], y_det_all[tr_v_arr], y_occ_all[tr_v_arr])
    ev_v_idx = sorted({j for k in eval_keys for j in pair_to_visit_idx.get(k, [])})
    p1_ev = np.full(len(visits), np.nan, dtype=float)
    p0_ev = np.full(len(visits), np.nan, dtype=float)
    if ev_v_idx:
        ev_arr = np.array(ev_v_idx, dtype=int)
        p1_ev[ev_arr] = full_m1.predict_proba(X_env_all[ev_arr])[:, 1]
        p0_ev[ev_arr] = full_m0.predict_proba(X_env_all[ev_arr])[:, 1]
    ev_feats = _aggregate_visit_likelihood(eval_keys, pair_to_visit_idx, visits, p1_ev, p0_ev)
    return tr_feats, ev_feats, (full_m1, full_m0)


def build_modeling_records(
    features: list[dict[str, Any]],
    surveys: list[dict[str, Any]],
    detector_outputs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Expand Phase 4A feature grid rows with distribution, interaction, and agreement features."""
    srv_by_site_wave: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    srv_by_id: dict[str, dict[str, Any]] = {}
    for s in surveys:
        srv_by_site_wave[(s["site_id"], s["wave"])].append(s)
        srv_by_id[s["survey_id"]] = s

    det_map = {(d["survey_id"], d["species_id"]): d for d in detector_outputs}

    records: list[dict[str, Any]] = []
    for f in features:
        sid = f["site_id"]
        spid = f["species_id"]
        wave = f["wave"]
        srvs = srv_by_site_wave.get((sid, wave), [])

        valid_scores: list[float] = []
        valid_events: list[int] = []
        audio_scores: list[float] = []
        cam_scores: list[float] = []

        for srv in srvs:
            if not _is_valid_survey(srv):
                continue
            d = det_map.get((srv["survey_id"], spid))
            if d is None:
                continue
            sc = d.get("model_score")
            ev = d.get("event_count")
            if sc is not None:
                scf = float(sc)
                valid_scores.append(scf)
                if srv.get("modality") == "audio":
                    audio_scores.append(scf)
                elif srv.get("modality") == "camera":
                    cam_scores.append(scf)
            if ev is not None:
                valid_events.append(int(ev))

        if valid_scores:
            arr = np.array(valid_scores, dtype=float)
            s_min, s_std = float(np.min(arr)), float(np.std(arr))
            s_p25, s_p50, s_p75, s_p90 = [float(x) for x in np.percentile(arr, [25, 50, 75, 90])]
        else:
            s_min = s_std = s_p25 = s_p50 = s_p75 = s_p90 = float("nan")

        total_active_min = _safe_float(f.get("total_active_minutes"))
        active_hours = total_active_min / 60.0 if math.isfinite(total_active_min) else float("nan")
        pos_det = float(f.get("positive_detection_count", 0))
        det_per_hr = pos_det / active_hours if (math.isfinite(active_hours) and active_hours > 0) else float("nan")

        a_valid = int(f.get("audio_valid_detections", 0))
        a_pos = int(f.get("audio_positive_detections", 0))
        c_valid = int(f.get("camera_valid_detections", 0))
        c_pos = int(f.get("camera_positive_detections", 0))
        if a_valid > 0 and c_valid > 0:
            if a_pos > 0 and c_pos > 0:
                agree = "both_positive"
            elif a_pos == 0 and c_pos == 0:
                agree = "both_negative"
            else:
                agree = "conflict"
        elif a_valid > 0 or c_valid > 0:
            agree = "single_modality"
        else:
            agree = "none"

        fw_dist = f.get("firmware_distribution") or {}
        fw_tot = sum(fw_dist.values()) or 1
        tod_dist = f.get("time_of_day_distribution") or {}
        tod_tot = sum(tod_dist.values()) or 1

        eff = _safe_float(f.get("operational_effort_ratio"))
        a_suit = _safe_float(f.get("audio_suitability"))
        c_suit = _safe_float(f.get("camera_suitability"))
        noise = _safe_float(f.get("noise_index_mean"))
        rain = _safe_float(f.get("rain_index_mean"))
        obstr = _safe_float(f.get("obstruction_index_mean"))
        a_dr = _safe_float(f.get("audio_detection_rate"))
        c_dr = _safe_float(f.get("camera_detection_rate"))
        mean_sc = _safe_float(f.get("mean_valid_model_score"))
        max_sc = _safe_float(f.get("max_valid_model_score"))
        canopy = _safe_float(f.get("canopy_fraction"))
        frag = _safe_float(f.get("fragmentation"))
        miss = f.get("missingness_indicators") or {}

        wave_idx = WAVES_ORDER.index(wave) if wave in WAVES_ORDER else -1

        def _mul(a: float, b: float) -> float:
            return a * b if (math.isfinite(a) and math.isfinite(b)) else float("nan")

        def _sub(a: float, b: float) -> float:
            return a - b if (math.isfinite(a) and math.isfinite(b)) else float("nan")

        num_vals = {
            "wave_idx": float(wave_idx),
            "total_scheduled_surveys": float(f.get("total_scheduled_surveys", 0)),
            "valid_operational_surveys": float(f.get("valid_operational_surveys", 0)),
            "failed_surveys": float(f.get("failed_surveys", 0)),
            "missing_observation_count": float(f.get("missing_observation_count", 0)),
            "total_scheduled_minutes": _safe_float(f.get("total_scheduled_minutes")),
            "total_active_minutes": total_active_min,
            "active_hours": active_hours,
            "operational_effort_ratio": eff,
            "valid_detection_count": float(f.get("valid_detection_count", 0)),
            "positive_detection_count": pos_det,
            "detection_rate": _safe_float(f.get("detection_rate")),
            "detections_per_active_hour": det_per_hr,
            "mean_valid_model_score": mean_sc,
            "max_valid_model_score": max_sc,
            "min_valid_model_score": s_min,
            "std_valid_model_score": s_std,
            "p25_valid_model_score": s_p25,
            "p50_valid_model_score": s_p50,
            "p75_valid_model_score": s_p75,
            "p90_valid_model_score": s_p90,
            "event_count_sum": _safe_float(f.get("event_count_sum")),
            "event_count_mean": _safe_float(f.get("event_count_mean")),
            "event_count_max": float(max(valid_events)) if valid_events else float("nan"),
            "audio_valid_detections": float(a_valid),
            "audio_positive_detections": float(a_pos),
            "audio_detection_rate": a_dr,
            "audio_score_mean": float(np.mean(audio_scores)) if audio_scores else float("nan"),
            "audio_score_max": float(np.max(audio_scores)) if audio_scores else float("nan"),
            "camera_valid_detections": float(c_valid),
            "camera_positive_detections": float(c_pos),
            "camera_detection_rate": c_dr,
            "camera_score_mean": float(np.mean(cam_scores)) if cam_scores else float("nan"),
            "camera_score_max": float(np.max(cam_scores)) if cam_scores else float("nan"),
            "audio_suitability": a_suit,
            "camera_suitability": c_suit,
            "conservation_weight": _safe_float(f.get("conservation_weight")),
            "noise_index_mean": noise,
            "obstruction_index_mean": obstr,
            "rain_index_mean": rain,
            "firmware_f1_frac": float(fw_dist.get("F1", 0)) / fw_tot,
            "firmware_f2_frac": float(fw_dist.get("F2", 0)) / fw_tot,
            "tod_dawn_frac": float(tod_dist.get("dawn", 0)) / tod_tot,
            "tod_day_frac": float(tod_dist.get("day", 0)) / tod_tot,
            "tod_night_frac": float(tod_dist.get("night", 0)) / tod_tot,
            "canopy_fraction": canopy,
            "fragmentation": frag,
            "disturbance_index": _safe_float(f.get("disturbance_index")),
            "water_availability": _safe_float(f.get("water_availability")),
            "elevation_m": _safe_float(f.get("elevation_m")),
            "initial_isolation": _safe_float(f.get("initial_isolation")),
            "quality_issue_count": float(f.get("quality_issue_count", 0)),
            "miss_habitat": 1.0 if miss.get("habitat_missing") else 0.0,
            "miss_noise": 1.0 if miss.get("noise_index_missing") else 0.0,
            "miss_obstruction": 1.0 if miss.get("obstruction_index_missing") else 0.0,
            "miss_rain": 1.0 if miss.get("rain_index_missing") else 0.0,
            "miss_no_valid_visits": 1.0 if miss.get("no_valid_detection_visits") else 0.0,
            "miss_no_valid_scores": 1.0 if miss.get("no_valid_model_scores") else 0.0,
            "int_effort_x_audio_suit": _mul(eff, a_suit),
            "int_effort_x_camera_suit": _mul(eff, c_suit),
            "int_noise_x_audio_suit": _mul(noise, a_suit),
            "int_rain_x_audio_suit": _mul(rain, a_suit),
            "int_obstr_x_camera_suit": _mul(obstr, c_suit),
            "int_audio_det_x_suit": _mul(a_dr, a_suit),
            "int_camera_det_x_suit": _mul(c_dr, c_suit),
            "int_mean_score_x_effort": _mul(mean_sc, eff),
            "int_max_score_x_valid": _mul(max_sc, float(f.get("valid_operational_surveys", 0))),
            "int_canopy_x_intact": _mul(canopy, 1.0 - frag) if math.isfinite(frag) else float("nan"),
            "int_audio_minus_cam_det": _sub(a_dr, c_dr),
        }

        records.append(
            {
                "key": (sid, spid, wave),
                "site_id": sid,
                "species_id": spid,
                "wave": wave,
                "region": f["region"],
                "split": f["split"],
                "guild": f["guild"],
                "audio_camera_agreement": agree,
                "raw_detected_flag": (
                    (1 if int(f.get("positive_detection_count", 0)) > 0 else 0)
                    if int(f.get("valid_detection_count", 0)) > 0
                    else None
                ),
                "num_vals": num_vals,
                "base_feature": f,
            }
        )
    return records


def _build_model_pipeline(model_name: str, seed: int = RANDOM_SEED) -> Pipeline:
    """Create a scikit-learn pipeline with all preprocessing fit inside training folds."""
    num_idx = list(range(len(ALL_NUMERIC_FEATURES)))
    cat_idx = list(range(len(ALL_NUMERIC_FEATURES), len(ALL_NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)))

    if model_name == "logistic_regression":
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_idx),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_idx),
            ]
        )
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
    elif model_name == "random_forest":
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_idx),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_idx),
            ]
        )
        clf = RandomForestClassifier(
            n_estimators=220,
            max_depth=12,
            min_samples_leaf=4,
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "hist_gradient_boosting":
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_idx),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_idx),
            ]
        )
        clf = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return Pipeline([("prep", prep), ("clf", clf)])


def _assemble_matrix(records: list[dict[str, Any]], visit_feats: np.ndarray) -> np.ndarray:
    """Assemble object matrix [numeric_base | visit_derived | categorical] for ColumnTransformer."""
    n = len(records)
    m = len(ALL_NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
    X = np.empty((n, m), dtype=object)
    nb = len(NUMERIC_BASE_FEATURES)
    nv = len(VISIT_DERIVED_FEATURES)
    for i, r in enumerate(records):
        for j, col in enumerate(NUMERIC_BASE_FEATURES):
            X[i, j] = r["num_vals"][col]
        for j in range(nv):
            v = visit_feats[i, j]
            X[i, nb + j] = float(v) if np.isfinite(v) else float("nan")
        for j, col in enumerate(CATEGORICAL_FEATURES):
            X[i, nb + nv + j] = r[col]
    return X


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute comprehensive binary evaluation metrics handling single-class subsets safely."""
    yt = np.asarray(y_true, dtype=int)
    yp = _clip_prob(y_prob, 1e-6)
    pred = (yp >= threshold).astype(int)
    n = len(yt)
    if n == 0:
        return {"n": 0, "single_class": True}

    tp = int(np.sum((pred == 1) & (yt == 1)))
    tn = int(np.sum((pred == 0) & (yt == 0)))
    fp = int(np.sum((pred == 1) & (yt == 0)))
    fn = int(np.sum((pred == 0) & (yt == 1)))
    unique_classes = set(yt.tolist())
    single_class = len(unique_classes) < 2

    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    tnr = tn / (tn + fp) if (tn + fp) > 0 else None
    bal = ((rec + tnr) / 2.0) if (rec is not None and tnr is not None) else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    fnr = fn / (fn + tp) if (fn + tp) > 0 else None

    brier = float(brier_score_loss(yt, yp))
    ll = float(log_loss(yt, yp, labels=[0, 1]))
    roc = float(roc_auc_score(yt, yp)) if not single_class else None
    pr = float(average_precision_score(yt, yp)) if not single_class else None

    return {
        "n": n,
        "positives": int(np.sum(yt == 1)),
        "negatives": int(np.sum(yt == 0)),
        "single_class": single_class,
        "threshold": round(threshold, 4),
        "brier_score": _clean_json_num(brier),
        "log_loss": _clean_json_num(ll),
        "roc_auc": _clean_json_num(roc),
        "pr_auc": _clean_json_num(pr),
        "accuracy": _clean_json_num(acc),
        "balanced_accuracy": _clean_json_num(bal),
        "precision": _clean_json_num(prec),
        "recall": _clean_json_num(rec),
        "f1_score": _clean_json_num(f1),
        "false_positive_rate": _clean_json_num(fpr),
        "false_negative_rate": _clean_json_num(fnr),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def _reliability_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        bins.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_predicted": _clean_json_num(float(np.mean(y_prob[mask]))) if cnt > 0 else None,
                "empirical_rate": _clean_json_num(float(np.mean(y_true[mask]))) if cnt > 0 else None,
            }
        )
    return bins


def _fit_platt_scaler(oof_probs: np.ndarray, y_true: np.ndarray) -> LogisticRegression:
    logits = np.log(_clip_prob(oof_probs) / (1.0 - _clip_prob(oof_probs))).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED)
    lr.fit(logits, y_true)
    return lr


def _apply_platt_scaler(scaler: LogisticRegression, probs: np.ndarray) -> np.ndarray:
    logits = np.log(_clip_prob(probs) / (1.0 - _clip_prob(probs))).reshape(-1, 1)
    return scaler.predict_proba(logits)[:, 1]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            out = {}
            for k, v in r.items():
                if isinstance(v, (dict, list)):
                    out[k] = json.dumps(v)
                else:
                    out[k] = v
            w.writerow(out)


def _breakdown_metrics(
    records: list[dict[str, Any]],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    field: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        buckets[str(r[field])].append(i)
    return {
        k: compute_binary_metrics(y_true[idxs], y_prob[idxs], threshold=threshold)
        for k, idxs in sorted(buckets.items())
    }


VERIFICATION_ACTIONS = {
    "potential_local_loss": "Priority field verification (acoustic + camera check) to confirm suspected local disappearance.",
    "potential_colonization": "Confirm presence with targeted survey to verify apparent expansion.",
    "apparent_decline_monitoring_change": "Restore monitoring effort before interpreting non-detection as ecological decline.",
    "temporary_non_detection": "Maintain routine monitoring; model indicates species likely persists despite missed detection.",
    "persistent_presence": "Continue standard monitoring cadence.",
    "persistent_absence": "No urgent audit required unless habitat improves.",
    "uncertain_ecological_change": "Review environmental covariates and schedule follow-up survey if high conservation weight.",
}


def _run_local_loss_analysis(
    pred_map: dict[tuple[str, str, str], dict[str, Any]],
    all_records_map: dict[tuple[str, str, str], dict[str, Any]],
    ref_cal_map: dict[tuple[str, str, str], int],
    sites_map: dict[str, dict[str, Any]],
    species_map: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Module 3: W0->W3 and consecutive wave-to-wave local loss detection + supervised transition model."""
    site_species_pairs = sorted({(k[0], k[1]) for k in pred_map.keys()})

    # Build W0->W3 transition feature table
    cal_rows_idx: list[int] = []
    X_trans: list[list[float]] = []
    y_loss_cal: list[int] = []
    trans_meta: list[dict[str, Any]] = []

    for sid, spid in site_species_pairs:
        p0 = pred_map.get((sid, spid, "W0"))
        p1 = pred_map.get((sid, spid, "W1"))
        p2 = pred_map.get((sid, spid, "W2"))
        p3 = pred_map.get((sid, spid, "W3"))
        if not p0 or not p3:
            continue
        r0 = all_records_map[(sid, spid, "W0")]["num_vals"]
        r3 = all_records_map[(sid, spid, "W3")]["num_vals"]
        f0 = all_records_map[(sid, spid, "W0")]["base_feature"]
        f3 = all_records_map[(sid, spid, "W3")]["base_feature"]

        pr0 = float(p0["occupancy_probability"])
        pr1 = float(p1["occupancy_probability"]) if p1 else float("nan")
        pr2 = float(p2["occupancy_probability"]) if p2 else float("nan")
        pr3 = float(p3["occupancy_probability"])
        decline_score = pr0 * (1.0 - pr3)
        delta_occ = pr3 - pr0

        d0 = p0.get("raw_detected_flag")
        d3 = p3.get("raw_detected_flag")
        eff_delta = _safe_float(f3.get("operational_effort_ratio")) - _safe_float(f0.get("operational_effort_ratio"))
        canopy_delta = _safe_float(f3.get("canopy_fraction")) - _safe_float(f0.get("canopy_fraction"))
        disturb_delta = _safe_float(f3.get("disturbance_index")) - _safe_float(f0.get("disturbance_index"))
        noise_delta = _safe_float(f3.get("noise_index_mean")) - _safe_float(f0.get("noise_index_mean"))
        rain_delta = _safe_float(f3.get("rain_index_mean")) - _safe_float(f0.get("rain_index_mean"))
        obstr_delta = _safe_float(f3.get("obstruction_index_mean")) - _safe_float(f0.get("obstruction_index_mean"))

        X_trans.append(
            [
                pr0, pr1, pr2, pr3, delta_occ, decline_score,
                float(d0) if d0 is not None else float("nan"),
                float(d3) if d3 is not None else float("nan"),
                _safe_float(r0.get("mean_valid_model_score")),
                _safe_float(r3.get("mean_valid_model_score")),
                _safe_float(r0.get("max_valid_model_score")),
                _safe_float(r3.get("max_valid_model_score")),
                _safe_float(r0.get("operational_effort_ratio")),
                _safe_float(r3.get("operational_effort_ratio")),
                eff_delta, canopy_delta, disturb_delta, noise_delta, rain_delta, obstr_delta,
                _safe_float(r0.get("audio_suitability")),
                _safe_float(r0.get("camera_suitability")),
                _safe_float(r0.get("conservation_weight")),
            ]
        )

        split = sites_map[sid]["split"]
        idx = len(trans_meta)
        if split == "CAL" and (sid, spid, "W0") in ref_cal_map and (sid, spid, "W3") in ref_cal_map:
            t0 = ref_cal_map[(sid, spid, "W0")]
            t3 = ref_cal_map[(sid, spid, "W3")]
            cal_rows_idx.append(idx)
            y_loss_cal.append(1 if (t0 == 1 and t3 == 0) else 0)

        trans_meta.append(
            {
                "site_id": sid,
                "species_id": spid,
                "region": sites_map[sid]["region"],
                "partition": split,
                "guild": species_map[spid]["guild"],
                "conservation_weight": species_map[spid].get("conservation_weight"),
                "occ_prob_start": round(pr0, 6),
                "occ_prob_w1": _clean_json_num(pr1),
                "occ_prob_w2": _clean_json_num(pr2),
                "occ_prob_end": round(pr3, 6),
                "delta_occupancy": round(delta_occ, 6),
                "decline_score": round(decline_score, 6),
                "raw_det_w0": d0,
                "raw_det_w1": p1.get("raw_detected_flag") if p1 else None,
                "raw_det_w2": p2.get("raw_detected_flag") if p2 else None,
                "raw_det_w3": d3,
                "effort_w0": _clean_json_num(f0.get("operational_effort_ratio")),
                "effort_w3": _clean_json_num(f3.get("operational_effort_ratio")),
                "effort_change": _clean_json_num(eff_delta),
                "canopy_change": _clean_json_num(canopy_delta),
                "disturbance_change": _clean_json_num(disturb_delta),
                "noise_change": _clean_json_num(noise_delta),
                "rain_change": _clean_json_num(rain_delta),
                "obstruction_change": _clean_json_num(obstr_delta),
                "consecutive_deltas": {
                    "W0_to_W1": _clean_json_num(pr1 - pr0) if math.isfinite(pr1) else None,
                    "W1_to_W2": _clean_json_num(pr2 - pr1) if (math.isfinite(pr1) and math.isfinite(pr2)) else None,
                    "W2_to_W3": _clean_json_num(pr3 - pr2) if math.isfinite(pr2) else None,
                },
            }
        )

    X_arr = np.array(X_trans, dtype=float)
    cal_idx_arr = np.array(cal_rows_idx, dtype=int)
    y_cal_arr = np.array(y_loss_cal, dtype=int)
    cal_sites_arr = np.array([trans_meta[i]["site_id"] for i in cal_rows_idx])

    # Development GroupKFold(5) for supervised transition classifier on CAL pairs
    loss_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )
    oof_loss_prob = np.zeros(len(cal_rows_idx), dtype=float)
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(X_arr[cal_idx_arr], y_cal_arr, cal_sites_arr):
        loss_pipe.fit(X_arr[cal_idx_arr[tr]], y_cal_arr[tr])
        oof_loss_prob[va] = loss_pipe.predict_proba(X_arr[cal_idx_arr[va]])[:, 1]

    # Fit on all CAL transition pairs for BLIND predictions
    loss_pipe.fit(X_arr[cal_idx_arr], y_cal_arr)
    all_loss_prob = np.zeros(len(trans_meta), dtype=float)
    cal_pos_map = {orig_i: pos for pos, orig_i in enumerate(cal_rows_idx)}
    blind_indices = [i for i in range(len(trans_meta)) if i not in cal_pos_map]
    for orig_i, pos in cal_pos_map.items():
        all_loss_prob[orig_i] = oof_loss_prob[pos]
    if blind_indices:
        all_loss_prob[blind_indices] = loss_pipe.predict_proba(X_arr[blind_indices])[:, 1]

    # Choose reporting threshold on CAL OOF maximizing F1 (conservative lower bound 0.25..0.65)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.25, 0.65, 9):
        m = compute_binary_metrics(y_cal_arr, oof_loss_prob, threshold=float(thr))
        f1v = m.get("f1_score") or 0.0
        if f1v > best_f1:
            best_f1 = f1v
            best_thr = float(thr)

    loss_rows: list[dict[str, Any]] = []
    for i, meta in enumerate(trans_meta):
        lp = float(all_loss_prob[i])
        pr0 = meta["occ_prob_start"]
        pr3 = meta["occ_prob_end"]
        pr1 = meta["occ_prob_w1"]
        pr2 = meta["occ_prob_w2"]
        d0 = meta["raw_det_w0"]
        d3 = meta["raw_det_w3"]
        eff_chg = meta["effort_change"] or 0.0
        unc_flag = (abs(pr0 - 0.5) < 0.15 and abs(pr3 - 0.5) < 0.15) or meta["effort_w3"] is None

        if lp >= best_thr or (pr0 >= 0.60 and pr3 <= 0.40):
            category = "potential_local_loss"
        elif pr0 <= 0.40 and pr3 >= 0.60:
            category = "potential_colonization"
        elif d0 == 1 and d3 == 0 and pr3 >= 0.50 and eff_chg < -0.10:
            category = "apparent_decline_monitoring_change"
        elif d0 == 1 and d3 == 0 and pr3 >= 0.50:
            category = "temporary_non_detection"
        elif pr0 >= 0.60 and pr3 >= 0.60:
            category = "persistent_presence"
        elif pr0 <= 0.40 and pr3 <= 0.40:
            category = "persistent_absence"
        else:
            category = "uncertain_ecological_change"

        row = dict(meta)
        row["loss_probability"] = round(lp, 6)
        row["prediction_source"] = "cal_oof" if meta["partition"] == "CAL" else "full_cal_fit"
        row["change_category"] = category
        row["evidence_explanation"] = (
            f"Occupancy {pr0:.2f} (W0) -> {pr3:.2f} (W3); decline score {meta['decline_score']:.2f}; "
            f"raw det {d0}->{d3}; effort delta {eff_chg:+.2f}."
        )
        row["recommended_verification_action"] = (
            "Collect additional replicate surveys to resolve ambiguous trajectory."
            if category == "uncertain_ecological_change" and unc_flag else VERIFICATION_ACTIONS[category]
        )
        row["loss_model_threshold"] = round(best_thr, 4)
        loss_rows.append(row)

    # Sort highest loss risk first
    loss_rows.sort(key=lambda x: (-x["loss_probability"], -x["decline_score"], x["site_id"], x["species_id"]))

    # Evaluation metrics strictly on CAL OOF
    sup_metrics = compute_binary_metrics(y_cal_arr, oof_loss_prob, threshold=best_thr)
    sup_metrics_05 = compute_binary_metrics(y_cal_arr, oof_loss_prob, threshold=0.5)
    decline_arr = np.array([trans_meta[i]["decline_score"] for i in cal_rows_idx], dtype=float)
    decline_metrics = compute_binary_metrics(y_cal_arr, decline_arr, threshold=0.5)

    # Consecutive wave-to-wave summary counts
    consec_summary: dict[str, dict[str, int]] = {}
    for w_a, w_b in [("W0", "W1"), ("W1", "W2"), ("W2", "W3")]:
        c_loss = 0
        c_col = 0
        c_pers = 0
        for sid, spid in site_species_pairs:
            pa = pred_map.get((sid, spid, w_a))
            pb = pred_map.get((sid, spid, w_b))
            if not pa or not pb:
                continue
            va, vb = float(pa["occupancy_probability"]), float(pb["occupancy_probability"])
            if va >= 0.6 and vb <= 0.4:
                c_loss += 1
            elif va <= 0.4 and vb >= 0.6:
                c_col += 1
            elif va >= 0.6 and vb >= 0.6:
                c_pers += 1
        consec_summary[f"{w_a}_to_{w_b}"] = {
            "potential_local_loss": c_loss,
            "potential_colonization": c_col,
            "persistent_presence": c_pers,
        }

    eval_summary = {
        "transition_model": "logistic_regression_oof_groupkfold5",
        "selected_threshold": round(best_thr, 4),
        "supervised_loss_cal_oof": sup_metrics,
        "supervised_loss_cal_oof_thr_0_5": sup_metrics_05,
        "marginal_decline_score_cal": decline_metrics,
        "phase_4a_naive_baseline_reference": {
            "precision": 0.391667,
            "recall": 0.465347,
            "actual_local_losses": 101,
            "apparent_local_losses": 120,
            "correctly_identified_losses": 47,
        },
        "consecutive_transitions_all_sites": consec_summary,
        "note": (
            "decline_score = p(W0)*(1-p(W3)) is labeled as a marginal decline score (not an exact joint probability "
            "without assuming temporal independence). loss_probability is estimated by a separate site-grouped "
            "supervised transition classifier. Species are never classified as extinct."
        ),
    }
    return loss_rows, eval_summary, consec_summary


def _run_sampling_bias_analysis(
    predictions: list[dict[str, Any]],
    features: list[dict[str, Any]],
    ref_cal_map: dict[tuple[str, str, str], int],
) -> dict[str, Any]:
    """Module 4: Compare raw detector richness, corrected expected richness, and actual CAL richness."""
    feat_map = {(f["site_id"], f["species_id"], f["wave"]): f for f in features}
    by_rw_site: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for p in predictions:
        by_rw_site[(p["region"], p["wave"], p["site_id"])].append(p)

    # Aggregate per region & wave (ALL sites + CAL-only comparison)
    regions = sorted({p["region"] for p in predictions})
    waves = sorted({p["wave"] for p in predictions})
    rows: list[dict[str, Any]] = []

    for reg in regions:
        for w in waves:
            site_keys = [k for k in by_rw_site.keys() if k[0] == reg and k[1] == w]
            obs_rich_list: list[float] = []
            corr_rich_list: list[float] = []
            cal_obs_list: list[float] = []
            cal_corr_list: list[float] = []
            cal_actual_list: list[float] = []
            efforts: list[float] = []
            noises: list[float] = []
            rains: list[float] = []
            obstrs: list[float] = []
            f2_fracs: list[float] = []
            low_effort_sites = 0

            for _, _, sid in site_keys:
                plist = by_rw_site[(reg, w, sid)]
                obs_r = sum(1 for p in plist if p.get("raw_detected_flag") == 1)
                corr_r = sum(float(p["occupancy_probability"]) for p in plist)
                obs_rich_list.append(float(obs_r))
                corr_rich_list.append(float(corr_r))

                split = plist[0]["partition"]
                if split == "CAL":
                    cal_obs_list.append(float(obs_r))
                    cal_corr_list.append(float(corr_r))
                    act_r = sum(ref_cal_map.get((sid, p["species_id"], w), 0) for p in plist)
                    cal_actual_list.append(float(act_r))

                f0 = feat_map.get((sid, plist[0]["species_id"], w))
                if f0:
                    eff = f0.get("operational_effort_ratio")
                    if eff is not None:
                        efforts.append(float(eff))
                        if eff < 0.7:
                            low_effort_sites += 1
                    if f0.get("noise_index_mean") is not None:
                        noises.append(float(f0["noise_index_mean"]))
                    if f0.get("rain_index_mean") is not None:
                        rains.append(float(f0["rain_index_mean"]))
                    if f0.get("obstruction_index_mean") is not None:
                        obstrs.append(float(f0["obstruction_index_mean"]))
                    fwd = f0.get("firmware_distribution") or {}
                    ftot = sum(fwd.values()) or 1
                    f2_fracs.append(fwd.get("F2", 0) / ftot)

            mean_obs = float(np.mean(obs_rich_list)) if obs_rich_list else 0.0
            mean_corr = float(np.mean(corr_rich_list)) if corr_rich_list else 0.0
            diff = mean_obs - mean_corr
            mean_eff = float(np.mean(efforts)) if efforts else None
            mean_f2 = float(np.mean(f2_fracs)) if f2_fracs else 0.0
            mean_noise = float(np.mean(noises)) if noises else None
            mean_rain = float(np.mean(rains)) if rains else None
            mean_obstr = float(np.mean(obstrs)) if obstrs else None

            if not efforts:
                reliability = "insufficient_data"
            elif low_effort_sites >= max(1, len(site_keys) // 3):
                reliability = "degraded_effort"
            elif mean_f2 > 0.35 or (mean_noise is not None and mean_noise > 0.55):
                reliability = "elevated_fp_risk"
            else:
                reliability = "standard"

            rows.append(
                {
                    "region": reg,
                    "wave": w,
                    "sites_count": len(site_keys),
                    "observed_richness_mean": round(mean_obs, 4),
                    "corrected_richness_mean": round(mean_corr, 4),
                    "difference_obs_minus_corr": round(diff, 4),
                    "cal_observed_richness_mean": _clean_json_num(float(np.mean(cal_obs_list)), 4) if cal_obs_list else None,
                    "cal_corrected_richness_mean": _clean_json_num(float(np.mean(cal_corr_list)), 4) if cal_corr_list else None,
                    "cal_actual_richness_mean": _clean_json_num(float(np.mean(cal_actual_list)), 4) if cal_actual_list else None,
                    "mean_effort_ratio": _clean_json_num(mean_eff, 4),
                    "mean_noise_index": _clean_json_num(mean_noise, 4),
                    "mean_rain_index": _clean_json_num(mean_rain, 4),
                    "mean_obstruction_index": _clean_json_num(mean_obstr, 4),
                    "firmware_f2_fraction": round(mean_f2, 4),
                    "low_effort_sites": low_effort_sites,
                    "reliability_indicator": reliability,
                }
            )

    # Trend classification comparing W0 -> W3 per region
    trend_classifications: list[dict[str, Any]] = []
    rw_map = {(r["region"], r["wave"]): r for r in rows}
    for reg in regions:
        r0 = rw_map.get((reg, "W0"))
        r3 = rw_map.get((reg, "W3"))
        if not r0 or not r3:
            continue
        d_obs = r3["observed_richness_mean"] - r0["observed_richness_mean"]
        d_corr = r3["corrected_richness_mean"] - r0["corrected_richness_mean"]
        d_eff = (r3["mean_effort_ratio"] or 0.0) - (r0["mean_effort_ratio"] or 0.0)
        d_f2 = r3["firmware_f2_fraction"] - r0["firmware_f2_fraction"]

        if r3["reliability_indicator"] == "insufficient_data":
            cls = "insufficient_data"
            ev = "Missing operational effort data in W3."
        elif d_obs < -0.25 and d_corr >= -0.15:
            cls = "detection_declines_occupancy_stable"
            ev = f"Raw richness shifted {d_obs:+.2f} while corrected richness shifted {d_corr:+.2f} (effort delta {d_eff:+.2f})."
        elif d_obs > 0.15 and d_corr < -0.25:
            cls = "detection_increases_occupancy_declines"
            ev = (
                f"Raw richness rose {d_obs:+.2f} while corrected richness declined {d_corr:+.2f}; "
                f"associated with firmware F2 shift {d_f2:+.2f} (association, not proven causation)."
            )
        elif d_eff < -0.10 and d_obs < 0:
            cls = "lower_effort_coincides_with_decline"
            ev = f"Effort dropped {d_eff:+.2f} alongside raw richness change {d_obs:+.2f}."
        elif d_f2 > 0.25 and r3["difference_obs_minus_corr"] > 0.5:
            cls = "firmware_or_env_fp_risk"
            ev = f"Firmware F2 fraction shifted {d_f2:+.2f}; raw exceeds corrected richness by {r3['difference_obs_minus_corr']:+.2f}."
        else:
            cls = "consistent_trend"
            ev = f"Raw richness {d_obs:+.2f} and corrected richness {d_corr:+.2f} move consistently."

        trend_classifications.append(
            {
                "region": reg,
                "wave_start": "W0",
                "wave_end": "W3",
                "observed_richness_delta": round(d_obs, 4),
                "corrected_richness_delta": round(d_corr, 4),
                "effort_ratio_delta": round(d_eff, 4),
                "firmware_f2_delta": round(d_f2, 4),
                "trend_classification": cls,
                "supporting_evidence": ev,
            }
        )

    return {
        "namespace": "ghost_population",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Expected species richness = sum of predicted occupancy probabilities over all 10 species. "
            "Trend associations describe observed co-movements and are not claims of proven causality."
        ),
        "region_wave_summary": rows,
        "regional_trend_classifications": trend_classifications,
    }


def validate_partition(records, labels, sites):
    keys = {(r["site_id"], r["species_id"], r["wave"]) for r in labels}
    cal = {r["key"] for r in records if r["split"] == "CAL"}
    if (keys != cal or len(keys) != len(labels)
            or len({r["key"] for r in records}) != len(records)
            or any(r["split"] not in {"CAL", "BLIND"} or
                   sites[r["site_id"]]["split"] != r["split"] for r in records)):
        raise ValueError("Expected unique CAL-only labels and disjoint BLIND complement")


def run_ghost_intelligence_pipeline(
    *,
    processed_dir: Path,
    models_dir: Path,
    eval_dir: Path,
    optimization_config_path: Path,
    n_bootstrap: int = 30,
) -> dict[str, Any]:
    """Run Modules 1–6 end-to-end and persist models + machine-readable evaluation artifacts."""
    manifest = json.loads((processed_dir / ARTIFACT_MANIFEST).read_text(encoding="utf-8"))
    sites = json.loads((processed_dir / ARTIFACT_SITES).read_text(encoding="utf-8"))
    species = json.loads((processed_dir / ARTIFACT_SPECIES).read_text(encoding="utf-8"))
    habitat = json.loads((processed_dir / ARTIFACT_HABITAT).read_text(encoding="utf-8"))
    surveys = json.loads((processed_dir / ARTIFACT_SURVEYS).read_text(encoding="utf-8"))
    detector_outputs = json.loads((processed_dir / ARTIFACT_DETECTOR).read_text(encoding="utf-8"))
    features = json.loads((processed_dir / ARTIFACT_FEATURES).read_text(encoding="utf-8"))
    ref_cal = json.loads((processed_dir / ARTIFACT_REF_CAL).read_text(encoding="utf-8"))

    sites_map = {s["site_id"]: s for s in sites}
    species_map = {sp["species_id"]: sp for sp in species}
    hab_map = {(h["site_id"], h["wave"]): h for h in habitat}
    ref_cal_map = {(r["site_id"], r["species_id"], r["wave"]): int(r["occupied"]) for r in ref_cal}

    # Build expanded feature records (4,800 rows) + valid visits for cross-fitted likelihood ratios
    all_records = build_modeling_records(features, surveys, detector_outputs)
    all_records_map = {r["key"]: r for r in all_records}
    validate_partition(all_records, ref_cal, sites_map)
    visits, pair_to_visit_idx = _build_visit_table(
        surveys, detector_outputs, species_map, hab_map, sites_map, ref_cal_map
    )

    cal_records = [r for r in all_records if r["split"] == "CAL" and r["key"] in ref_cal_map]
    blind_records = [r for r in all_records if r["split"] == "BLIND"]
    y_cal = np.array([ref_cal_map[r["key"]] for r in cal_records], dtype=int)
    cal_sites_arr = np.array([r["site_id"] for r in cal_records])
    cal_keys = [r["key"] for r in cal_records]
    blind_keys = [r["key"] for r in blind_records]

    # Verify strict site-grouped CV (no site overlap across folds)
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(np.zeros(len(cal_records)), y_cal, cal_sites_arr))
    for fi, (tr, va) in enumerate(folds):
        assert len(set(cal_sites_arr[tr]) & set(cal_sites_arr[va])) == 0, f"Site leakage in fold {fi}"

    # 1. Existing Phase 4A naive baseline evaluated on identical eligible CAL observations
    naive_eligible_idx = [i for i, r in enumerate(cal_records) if r["raw_detected_flag"] is not None]
    naive_probs_elig = np.array([float(cal_records[i]["raw_detected_flag"]) for i in naive_eligible_idx])
    naive_metrics = compute_binary_metrics(y_cal[naive_eligible_idx], naive_probs_elig, threshold=0.5)
    naive_metrics["excluded_no_valid_visit"] = len(cal_records) - len(naive_eligible_idx)

    # 2. Precompute outer-fold cross-fitted visit likelihood features (zero leakage!)
    fold_matrices: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr, va in folds:
        tr_k = [cal_keys[i] for i in tr]
        va_k = [cal_keys[i] for i in va]
        tr_vf, va_vf, _ = _cross_fit_visit_features(tr_k, cal_sites_arr[tr], va_k, visits, pair_to_visit_idx)
        X_tr = _assemble_matrix([cal_records[i] for i in tr], tr_vf)
        X_va = _assemble_matrix([cal_records[i] for i in va], va_vf)
        fold_matrices.append((X_tr, y_cal[tr], X_va, va))

    # Full CAL cross-fitted visit features + BLIND visit features (fit ONLY on CAL)
    full_cal_vf, blind_vf, full_visit_models = _cross_fit_visit_features(
        cal_keys, cal_sites_arr, blind_keys, visits, pair_to_visit_idx
    )
    X_cal_full = _assemble_matrix(cal_records, full_cal_vf)
    X_blind_full = _assemble_matrix(blind_records, blind_vf)

    # 3. Compare models via GroupKFold(5) + check sigmoid calibration
    candidate_models = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
    oof_probs_by_model: dict[str, np.ndarray] = {}
    model_results: dict[str, Any] = {
        "naive_baseline": {
            "model_name": "naive_baseline",
            "calibration_applied": False,
            "cal_oof_metrics": naive_metrics,
            "by_wave": _breakdown_metrics(
                [cal_records[i] for i in naive_eligible_idx],
                y_cal[naive_eligible_idx],
                naive_probs_elig,
                "wave",
            ),
            "by_region": _breakdown_metrics(
                [cal_records[i] for i in naive_eligible_idx],
                y_cal[naive_eligible_idx],
                naive_probs_elig,
                "region",
            ),
            "by_species": _breakdown_metrics(
                [cal_records[i] for i in naive_eligible_idx],
                y_cal[naive_eligible_idx],
                naive_probs_elig,
                "species_id",
            ),
        }
    }

    raw_by_model = {}
    for mname in candidate_models:
        oof_raw = np.zeros(len(cal_records), dtype=float)
        for X_tr, y_tr, X_va, va_idx in fold_matrices:
            pipe = _build_model_pipeline(mname, seed=RANDOM_SEED)
            pipe.fit(X_tr, y_tr)
            oof_raw[va_idx] = pipe.predict_proba(X_va)[:, 1]

        raw_by_model[mname] = oof_raw
        # Development comparison only. See scripts.audit_ghost_validation for nested scoring.
        oof_cal = np.zeros(len(cal_records), dtype=float)
        for tr, va in folds:
            scaler = _fit_platt_scaler(oof_raw[tr], y_cal[tr])
            oof_cal[va] = _apply_platt_scaler(scaler, oof_raw[va])

        brier_raw = float(brier_score_loss(y_cal, _clip_prob(oof_raw)))
        brier_cal = float(brier_score_loss(y_cal, _clip_prob(oof_cal)))
        use_cal = brier_cal + 1e-6 < brier_raw
        chosen_oof = oof_cal if use_cal else oof_raw
        oof_probs_by_model[mname] = chosen_oof

        model_results[mname] = {
            "model_name": mname,
            "calibration_applied": use_cal,
            "brier_raw": _clean_json_num(brier_raw),
            "brier_sigmoid_calibrated": _clean_json_num(brier_cal),
            "cal_oof_metrics": compute_binary_metrics(y_cal, chosen_oof),
            "reliability_curve": _reliability_curve(y_cal, chosen_oof),
            "by_wave": _breakdown_metrics(cal_records, y_cal, chosen_oof, "wave"),
            "by_region": _breakdown_metrics(cal_records, y_cal, chosen_oof, "region"),
            "by_species": _breakdown_metrics(cal_records, y_cal, chosen_oof, "species_id"),
        }

    # Select best model strictly by lowest Brier score on CAL OOF
    best_model_name = min(
        candidate_models,
        key=lambda m: float(model_results[m]["cal_oof_metrics"]["brier_score"]),
    )
    best_cal_oof = oof_probs_by_model[best_model_name]
    best_use_cal = bool(model_results[best_model_name]["calibration_applied"])

    # Fit selected model on ALL 60 CAL sites for BLIND prediction
    final_pipe = _build_model_pipeline(best_model_name, seed=RANDOM_SEED)
    final_pipe.fit(X_cal_full, y_cal)
    blind_raw = final_pipe.predict_proba(X_blind_full)[:, 1]
    final_calibrator: LogisticRegression | None = None
    if best_use_cal:
        final_calibrator = _fit_platt_scaler(raw_by_model[best_model_name], y_cal)
        blind_probs = _apply_platt_scaler(final_calibrator, blind_raw)
    else:
        blind_probs = blind_raw

    # Also collect model disagreement across the 3 ML families for uncertainty flags
    blind_disagree_stack = []
    cal_disagree_stack = []
    for mname in candidate_models:
        cal_disagree_stack.append(oof_probs_by_model[mname])
        mp = _build_model_pipeline(mname, seed=RANDOM_SEED)
        mp.fit(X_cal_full, y_cal)
        bp = mp.predict_proba(X_blind_full)[:, 1]
        blind_disagree_stack.append(bp)
    cal_model_std = np.std(np.vstack(cal_disagree_stack), axis=0)
    blind_model_std = np.std(np.vstack(blind_disagree_stack), axis=0)

    # 4. Module 5: Site-level bootstrap ensemble uncertainty (resampling complete CAL sites with replacement)
    rng = np.random.default_rng(RANDOM_SEED)
    unique_cal_sites = sorted(set(cal_sites_arr.tolist()))
    site_to_rows: dict[str, list[int]] = defaultdict(list)
    for i, sid in enumerate(cal_sites_arr):
        site_to_rows[sid].append(i)

    cal_boot_preds: list[list[float]] = [[] for _ in range(len(cal_records))]
    blind_boot_preds = np.zeros((n_bootstrap, len(blind_records)), dtype=float)

    for b in range(n_bootstrap):
        sampled_sites = rng.choice(unique_cal_sites, size=len(unique_cal_sites), replace=True)
        oob_sites = set(unique_cal_sites) - set(sampled_sites.tolist())
        boot_idx: list[int] = []
        for s in sampled_sites:
            boot_idx.extend(site_to_rows[str(s)])
        b_arr = np.array(boot_idx, dtype=int)
        bp_model = _build_model_pipeline(best_model_name, seed=RANDOM_SEED + 100 + b)
        bp_model.fit(X_cal_full[b_arr], y_cal[b_arr])
        blind_boot_preds[b] = bp_model.predict_proba(X_blind_full)[:, 1]
        oob_idx = [i for s in oob_sites for i in site_to_rows[s]]
        if oob_idx:
            oob_p = bp_model.predict_proba(X_cal_full[oob_idx])[:, 1]
            for pos, gi in enumerate(oob_idx):
                cal_boot_preds[gi].append(float(oob_p[pos]))

    # Assemble 4,800 keyed occupancy predictions + uncertainty rows
    predictions: list[dict[str, Any]] = []
    uncertainty_rows: list[dict[str, Any]] = []

    def _append_pred_and_unc(
        rec: dict[str, Any],
        prob: float,
        boot_vals: list[float],
        mod_std: float,
        source: str,
    ) -> None:
        p = float(np.clip(prob, 0.0, 1.0))
        ent = float(_entropy_norm(np.array([p]))[0])
        if len(boot_vals) >= 3:
            ci_lo = float(np.percentile(boot_vals, 5))
            ci_hi = float(np.percentile(boot_vals, 95))
            b_std = float(np.std(boot_vals))
        else:
            ci_lo = max(0.0, p - ent * 0.2)
            ci_hi = min(1.0, p + ent * 0.2)
            b_std = 0.0
        ci_w = max(0.0, ci_hi - ci_lo)

        f = rec["base_feature"]
        qflags: list[str] = []
        if f.get("valid_detection_count", 0) == 0:
            qflags.append("missing_survey_evidence")
        if f.get("operational_effort_ratio") is not None and f["operational_effort_ratio"] < 0.7:
            qflags.append("low_monitoring_effort")
        if rec["audio_camera_agreement"] == "conflict":
            qflags.append("conflicting_detector_evidence")
        if (f.get("noise_index_mean") or 0) > 0.6 or (f.get("rain_index_mean") or 0) > 0.6 or (f.get("obstruction_index_mean") or 0) > 0.6:
            qflags.append("high_environmental_interference")
        if mod_std > 0.12:
            qflags.append("high_model_disagreement")

        ev_sum = (
            f"Valid visits={f.get('valid_detection_count', 0)}, pos={f.get('positive_detection_count', 0)}, "
            f"effort={f.get('operational_effort_ratio')}, mean_score={f.get('mean_valid_model_score')}, "
            f"agree={rec['audio_camera_agreement']}."
        )
        predictions.append(
            {
                "site_id": rec["site_id"],
                "species_id": rec["species_id"],
                "wave": rec["wave"],
                "region": rec["region"],
                "partition": rec["split"],
                "occupancy_probability": round(p, 6),
                "predicted_presence": 1 if p >= 0.5 else 0,
                "uncertainty": round(ent, 6),
                "ci_lower_90": round(ci_lo, 6),
                "ci_upper_90": round(ci_hi, 6),
                "raw_detected_flag": rec["raw_detected_flag"],
                "prediction_source": source,
                "model_name": best_model_name,
                "quality_flags": qflags,
                "evidence_summary": ev_sum,
            }
        )
        uncertainty_rows.append(
            {
                "site_id": rec["site_id"],
                "species_id": rec["species_id"],
                "wave": rec["wave"],
                "region": rec["region"],
                "partition": rec["split"],
                "occupancy_probability": round(p, 6),
                "predictive_entropy": round(ent, 6),
                "bootstrap_std": round(b_std, 6),
                "ci_lower_90": round(ci_lo, 6),
                "ci_upper_90": round(ci_hi, 6),
                "ci_width_90": round(ci_w, 6),
                "bootstrap_n_samples": len(boot_vals),
                "model_disagreement_std": round(float(mod_std), 6),
                "uncertainty_drivers": qflags,
            }
        )

    for i, r in enumerate(cal_records):
        _append_pred_and_unc(r, float(best_cal_oof[i]), cal_boot_preds[i], float(cal_model_std[i]), "cal_oof")
    for i, r in enumerate(blind_records):
        _append_pred_and_unc(
            r, float(blind_probs[i]), blind_boot_preds[:, i].tolist(), float(blind_model_std[i]), "full_cal_fit"
        )

    predictions.sort(key=lambda x: (x["site_id"], x["species_id"], x["wave"]))
    uncertainty_rows.sort(key=lambda x: (-x["predictive_entropy"], x["site_id"], x["species_id"], x["wave"]))
    pred_map = {(p["site_id"], p["species_id"], p["wave"]): p for p in predictions}

    # 5. Module 3: Local Species Loss Detection
    loss_rows, loss_eval, _ = _run_local_loss_analysis(
        pred_map, all_records_map, ref_cal_map, sites_map, species_map
    )

    # 6. Module 4: Sampling Bias & Misleading Biodiversity Trends
    sampling_bias = _run_sampling_bias_analysis(predictions, features, ref_cal_map)

    # 7. Module 6: Exact Field Verification Optimizer (BLIND default, budget=30, min 2/region)
    opt_cfg = load_optimization_config(optimization_config_path)
    priorities = compute_site_priorities(
        sites,
        predictions,
        loss_rows,
        uncertainty_rows,
        features,
        species_map,
        opt_cfg,
        candidate_scope=opt_cfg.get("default_candidate_scope", "BLIND"),
    )
    ver_plan = optimize_field_verification(
        priorities,
        budget=float(opt_cfg.get("official_budget", 30)),
        min_per_region=int(opt_cfg.get("min_sites_per_region", 2)),
        regions=opt_cfg.get("regions", ["CENTRAL", "NORTH", "SOUTH"]),
        candidate_scope=opt_cfg.get("default_candidate_scope", "BLIND"),
    )
    ver_plan["config"] = opt_cfg
    ver_plan["all_candidate_priorities"] = priorities
    ver_plan["generated_at"] = datetime.now(timezone.utc).isoformat()

    # 8. Persist models + metadata (gitignored) and evaluation artifacts
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    now_iso = datetime.now(timezone.utc).isoformat()
    model_artifact_path = models_dir / "ghost_occupancy_model.joblib"
    joblib.dump(
        {
            "model_name": best_model_name,
            "pipeline": final_pipe,
            "platt_calibrator": final_calibrator,
            "visit_models": full_visit_models,
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "numeric_features": ALL_NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "dataset_zip_sha256": manifest["zip_sha256"],
            "model_version": MODEL_SCHEMA_VERSION,
            "random_seed": RANDOM_SEED,
            "trained_at": now_iso,
        },
        model_artifact_path,
    )

    model_meta = {
        "model_version": MODEL_SCHEMA_VERSION,
        "selected_model": best_model_name,
        "calibration_applied": best_use_cal,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "feature_count": len(ALL_NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "training_partition": "CAL",
        "training_sites": len(unique_cal_sites),
        "training_rows": len(cal_records),
        "blind_prediction_rows": len(blind_records),
        "dataset_zip_sha256": manifest["zip_sha256"],
        "random_seed": RANDOM_SEED,
        "n_bootstrap": n_bootstrap,
        "cv_scheme": "GroupKFold(n_splits=5, group=site_id)",
        "trained_at": now_iso,
        "model_file": model_artifact_path.name,
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(model_meta, indent=2), encoding="utf-8")

    # Machine-readable outputs required by Module 7
    model_comparison = {
        "namespace": "ghost_population",
        "generated_at": now_iso,
        "dataset_zip_sha256": manifest["zip_sha256"],
        "model_version": MODEL_SCHEMA_VERSION,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "cv_scheme": "GroupKFold(n_splits=5, group=site_id)",
        "selection_metric": "brier_score (lower is better)",
        "selected_model": best_model_name,
        "estimator_note": (
            "Supervised detection-aware probabilistic estimator using inner site-grouped cross-fitted "
            "visit-level detection and false-positive likelihood features. Not a Bayesian/MCMC hierarchical model."
        ),
        "models": model_results,
    }

    (eval_dir / "ghost_model_comparison.json").write_text(
        json.dumps(model_comparison, indent=2), encoding="utf-8"
    )
    _write_csv(eval_dir / "ghost_occupancy_predictions.csv", predictions)
    blind_only_preds = [p for p in predictions if p["partition"] == "BLIND"]
    _write_csv(eval_dir / "ghost_blind_predictions.csv", blind_only_preds)
    _write_csv(eval_dir / "ghost_local_loss.csv", loss_rows)
    (eval_dir / "ghost_sampling_bias.json").write_text(
        json.dumps(sampling_bias, indent=2), encoding="utf-8"
    )
    _write_csv(eval_dir / "ghost_uncertainty.csv", uncertainty_rows)
    (eval_dir / "ghost_verification_plan.json").write_text(
        json.dumps(ver_plan, indent=2), encoding="utf-8"
    )
    _write_csv(eval_dir / "ghost_verification_plan.csv", ver_plan["selected_sites"])

    # Uncertainty summary
    ent_all = np.array([u["predictive_entropy"] for u in uncertainty_rows])
    cw_all = np.array([u["ci_width_90"] for u in uncertainty_rows])
    driver_counts = Counter(d for u in uncertainty_rows for d in u["uncertainty_drivers"])

    evaluation_summary = {
        "namespace": "ghost_population",
        "generated_at": now_iso,
        "model_version": MODEL_SCHEMA_VERSION,
        "dataset_zip_sha256": manifest["zip_sha256"],
        "selected_model": best_model_name,
        "calibration_applied": best_use_cal,
        "prediction_counts": {
            "total_predictions": len(predictions),
            "cal_oof_predictions": len(cal_records),
            "blind_predictions": len(blind_only_preds),
        },
        "naive_baseline_cal": naive_metrics,
        "selected_model_cal_oof": model_results[best_model_name]["cal_oof_metrics"],
        "brier_improvement_vs_naive": _clean_json_num(
            float(naive_metrics["brier_score"]) - float(model_results[best_model_name]["cal_oof_metrics"]["brier_score"])
        ),
        "accuracy_improvement_vs_naive": _clean_json_num(
            float(model_results[best_model_name]["cal_oof_metrics"]["accuracy"]) - float(naive_metrics["accuracy"])
        ),
        "local_loss_evaluation": loss_eval,
        "uncertainty_summary": {
            "n_bootstrap": n_bootstrap,
            "mean_predictive_entropy": _clean_json_num(float(np.mean(ent_all))),
            "p90_predictive_entropy": _clean_json_num(float(np.percentile(ent_all, 90))),
            "mean_bootstrap_ci_width_90": _clean_json_num(float(np.mean(cw_all))),
            "driver_counts": dict(driver_counts.most_common()),
            "note": (
                "Bootstrap 90% percentile intervals reflect site-level resampling variability across CAL sites "
                "and are not guaranteed finite-sample frequentist coverage intervals."
            ),
        },
        "field_verification_summary": {
            "solver": ver_plan["solver"],
            "status": ver_plan["status"],
            "budget": ver_plan["budget"],
            "total_cost": ver_plan["total_cost"],
            "remaining_budget": ver_plan["remaining_budget"],
            "total_utility": ver_plan["total_utility"],
            "selected_count": len(ver_plan["selected_sites"]),
            "region_counts": ver_plan["region_counts"],
            "constraints_satisfied": ver_plan["validation"]["feasible"],
            "greedy_comparison": ver_plan["greedy_comparison"],
        },
        "stale_check": {
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "dataset_zip_sha256": manifest["zip_sha256"],
        },
    }
    (eval_dir / "ghost_evaluation.json").write_text(
        json.dumps(evaluation_summary, indent=2), encoding="utf-8"
    )

    return {
        "model_metadata": model_meta,
        "model_comparison": model_comparison,
        "evaluation": evaluation_summary,
        "sampling_bias": sampling_bias,
        "verification_plan": ver_plan,
    }


def check_artifact_staleness(processed_dir: Path, models_dir: Path, archive: Path | None = None) -> dict[str, Any]:
    """Check whether saved Ghost Population model artifacts match current dataset & feature schema."""
    meta_path = models_dir / "model_metadata.json"
    manifest_path = processed_dir / ARTIFACT_MANIFEST
    if not meta_path.is_file():
        return {"is_stale": True, "reason": "model_metadata_missing"}
    if not manifest_path.is_file():
        return {"is_stale": True, "reason": "processed_manifest_missing"}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if archive is None:
        archive = processed_dir.parent / "raw/PS2_THE_GHOST_POPULATION_Datasets_Final.zip"
    if not archive.is_file() or sha256_file(archive) != manifest.get("zip_sha256"):
        return {"is_stale": True, "reason": "archive_missing_or_changed"}
    if meta.get("dataset_zip_sha256") != manifest.get("zip_sha256"):
        return {"is_stale": True, "reason": "dataset_checksum_changed"}
    if meta.get("feature_schema_hash") != FEATURE_SCHEMA_HASH:
        return {"is_stale": True, "reason": "feature_schema_changed"}
    return {"is_stale": False, "reason": "up_to_date", "trained_at": meta.get("trained_at"), "model_version": meta.get("model_version")}
