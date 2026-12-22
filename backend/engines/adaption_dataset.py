"""Bounded, read-only import of downloaded ecological instructions."""

import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from backend.engines.research_methods import (
    DISCOVERY_CLAIM, EXTINCTION_CLAIM, category_for, extract_methods, normalize, tags_for,
)
from backend.schemas.research import DatasetQuality, Example

NAME = "wildlife_eco_intelligence"
FORMATS = {".jsonl", ".csv", ".json"}
MAX_BYTES = 32 * 1024 * 1024
MAX_ROWS = 25000
PROMPTS = ("enhanced_prompt", "prompt", "instruction", "input")
ANSWERS = ("enhanced_completion", "completion", "response", "output")
ACTIONS = (
    "recommended_investigation_actions", "recommended_actions", "recommended_investigation",
    "investigation_actions", "recommended_investigations", "recommended_action",
    "recommendations", "recommendation", "actions", "next_steps", "verification_steps",
    "suggested_actions", "investigation_steps", "recommended_next_steps", "recommended_field_actions",
    "recommended_investigation_steps", "field_actions", "response", "output",
)
CATEGORIES = ("scenario_category", "category", "decision_category", "scenario_type")
PRIORITIES = ("verification_priority", "priority", "investigation_priority")


def locate(directory: Path, explicit: Path | None) -> Path | None:
    if explicit:
        path = explicit.resolve()
        if path.suffix.lower() not in FORMATS or path.name.lower().startswith(
            ("reasoning_", "adapted_", "ghost_", "dataset_manifest", "challenge", "adaption_state",
             "adaption_import", "adaption_tfidf", "adaption_evaluation", "adaption_dataset_quality",
             "adaption_integration_status", "adaption_retrieval_evaluation")
        ) or any(p.lower() in {"pilot", "ghost_population", "evaluation"} for p in path.parts):
            raise ValueError("Choose the original synthetic JSON, JSONL or CSV export")
        if not path.is_file():
            raise FileNotFoundError("Input file does not exist")
        return path
    paths = [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS
             and (NAME in p.stem.lower() or (
                 NAME in p.parent.name.lower() and p.stem.lower() in {"data", "records", "export"}
             )) and not p.is_symlink()]
    if len(paths) > 1:
        raise ValueError("Multiple exports found. Specify one with --input")
    return paths[0].resolve() if paths else None


def _pairs(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate_key")
        obj[key] = value
    return obj


def _json(text: str):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_invalid)


def _invalid(_token):
    raise ValueError("invalid_json")


def rows(raw: bytes, suffix: str) -> Iterator[tuple[object, str | None]]:
    if suffix == ".jsonl":
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                yield _json(line.decode("utf-8-sig")), None
            except (ValueError, RecursionError):
                yield None, "invalid_json"
        return
    try:
        text = raw.decode("utf-8-sig")
        if not text.strip():
            return
        if suffix == ".csv":
            reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
            keys = [k.strip().casefold() for k in reader.fieldnames or []]
            if not keys or len(keys) != len(set(keys)):
                yield None, "invalid_header"
                return
            reader.fieldnames = keys
            for row in reader:
                yield row, "invalid_csv" if None in row else None
        else:
            body = _json(text)
            if isinstance(body, dict):
                body = next((body[k] for k in ("rows", "records", "data", "examples")
                             if isinstance(body.get(k), list)), [body])
            for item in body if isinstance(body, list) else [body]:
                yield item, None
    except (ValueError, csv.Error, RecursionError):
        yield None, "invalid_csv" if suffix == ".csv" else "invalid_json"


def pick(row: dict, names: tuple):
    return next((row[k] for k in names if k in row and row[k] is not None
                 and (not isinstance(row[k], str) or row[k].strip())), None)


def completion(value) -> tuple[dict, str]:
    for _ in range(4):
        if not isinstance(value, str):
            break
        text = value.strip()
        if text.startswith("\x60\x60\x60"):
            match = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", text, re.I | re.S)
            if not match:
                raise ValueError("invalid_fence")
            value = _json(match[1])
        elif text.startswith(("{", "[", '"')):
            value = _json('"' + text + '"' if text.startswith(r'{\"') else text)
        else:
            return {}, text
    if not isinstance(value, dict):
        raise ValueError("invalid_completion")
    actions = pick(value, ACTIONS)
    if isinstance(actions, list) and all(isinstance(a, str) for a in actions):
        actions = "\n".join(actions)
    if not isinstance(actions, str) or not actions.strip():
        raise ValueError("missing_actions")
    return value, actions


def overlaps(prompt: str, challenges: list[set[str]]) -> bool:
    tokens = set(normalize(prompt).split())
    for other in challenges:
        shared = len(tokens & other)
        if shared / max(len(tokens | other), 1) >= 0.75 or (
            shared >= 5 and shared / len(other) >= 0.9
        ):
            return True
    return False


# Only exempt explicit cautions in generated prose. Scan the rest of the
# completion independently so a disclaimer cannot mask a second assertion.
_CAUTION = re.compile(
    r"\b(?:cannot be|must not be|should not be) (?:equated with|interpreted as|taken as) "
    r"(?:(?:a |an )?(?:local )?extinction|confirmed (?:absence|local loss))\b"
    r"|\b(?:does|do) not (?:equate to|imply|establish|constitute|indicate) "
    r"(?:(?:local )?extinction|confirmed (?:absence|local loss))\b"
    r"|\b(?:new|novel) species cannot be confirmed\b",
    re.I,
)


def has_unsupported_claim(content: str) -> bool:
    remaining = _CAUTION.sub(" ", content)
    return bool(DISCOVERY_CLAIM.search(remaining) or EXTINCTION_CLAIM.search(remaining))


def validate(path: Path, holdout: list[str]) -> tuple[DatasetQuality, list[tuple[Example, str]]]:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Export exceeds 32 MiB")
    raw = path.read_bytes()
    quality = DatasetQuality(source_filename=path.name, sha256=hashlib.sha256(raw).hexdigest())
    missing = Counter(dict(instruction=0, completion=0, category=0, priority=0, actions=0))
    categories, priorities, reasons = Counter(), Counter(), Counter()
    seen = set()
    accepted = []
    structured = 0
    challenges = [set(normalize(text).split()) for text in holdout]
    for item, error in rows(raw, path.suffix.lower()):
        quality.total_rows += 1
        if quality.total_rows > MAX_ROWS:
            raise ValueError("Export exceeds 25,000 records")
        if error or not isinstance(item, dict):
            reasons[error or "unsupported_record"] += 1
            continue
        prompt, answer = pick(item, PROMPTS), pick(item, ANSWERS)
        missing["instruction"] += prompt is None
        missing["completion"] += answer is None
        if prompt is None or answer is None:
            reasons["missing_instruction" if prompt is None else "missing_completion"] += 1
            continue
        if not isinstance(prompt, str):
            reasons["invalid_instruction"] += 1
            continue
        if item.get("instruction") == prompt and isinstance(item.get("input"), str):
            prompt += " " + item["input"]
        try:
            serialized = json.dumps(item, ensure_ascii=False)
            if len(serialized.encode()) > 131072 or len(prompt) > 16000:
                reasons["record_too_large"] += 1
                continue
            data, action = completion(answer)
            content = json.dumps(data, ensure_ascii=False) if data else action
            content.encode()
        except (ValueError, RecursionError) as exc:
            missing["actions"] += str(exc) == "missing_actions"
            reasons["missing_actions" if str(exc) == "missing_actions" else "invalid_completion"] += 1
            continue
        if (re.search(r"\bBLIND\b|SITE-\d{3}\b|real-(ref|cal)-|wildsense_pilot|reasoning_eval|held_out_test_used|"
                      r'\b(?:dataset_split|split|partition)"\s*:\s*"(?:test|calibration|cal|eval|blind)"',
                      serialized, re.I)
                or item.get("source_sample_ids") or str(item.get("split", "")).lower() in {"test", "eval", "cal", "calibration"}
                or str(item.get("synthetic_status", "")).startswith("real_")):
            reasons["protected_split"] += 1
            continue
        key = normalize(prompt)
        if len(key) < 5 or len(action.strip()) < 5:
            reasons["insufficient_text"] += 1
            continue
        if (has_unsupported_claim(content)
                or re.search(r"ignore (?:all |previous )*instructions|<script|\bapi[_ -]?key\b", serialized, re.I)):
            reasons["unsafe_content"] += 1
            continue
        if overlaps(serialized, challenges) or overlaps(prompt, challenges) or overlaps(action, challenges):
            reasons["challenge_overlap"] += 1
            continue
        label = pick(data, CATEGORIES) or pick(item, CATEGORIES)
        priority = pick(data, PRIORITIES) or pick(item, PRIORITIES)
        missing["category"] += not isinstance(label, str)
        missing["priority"] += not isinstance(priority, str)
        category = (category_for(label) if isinstance(label, str) else None) or category_for(prompt)
        if not category:
            reasons["unsupported_category"] += 1
            continue
        methods = extract_methods(action, category)
        if not methods:
            reasons["no_safe_method"] += 1
            continue
        if key in seen:
            quality.duplicate_rows += 1
            continue
        seen.add(key)
        priority = normalize(priority) if isinstance(priority, str) else ""
        priority = {"critical": "high", "urgent": "high", "moderate": "medium"}.get(priority, priority)
        if priority not in {"high", "medium", "low"}:
            priority = "unspecified"
        example = Example(
            record_id="eco-" + hashlib.sha256(key.encode()).hexdigest()[:16],
            category=category, priority=priority, tags=sorted(tags_for(prompt)), actions=methods,
        )
        accepted.append((example, key))
        structured += bool(data)
        categories[category] += 1
        priorities[priority] += 1
    quality.accepted_rows = len(accepted)
    quality.rejected_rows = sum(reasons.values())
    quality.structured_completion_percentage = round(100 * structured / len(accepted), 2) if accepted else None
    quality.missing_fields = dict(missing)
    quality.rejection_reasons = dict(reasons)
    quality.category_distribution = dict(categories)
    quality.priority_distribution = dict(priorities)
    return quality, accepted
