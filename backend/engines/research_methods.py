"""Controlled investigation vocabulary shared by import, retrieval and guidance."""

import re
from typing import get_args

from backend.schemas.research import Category

# Only the authored methods below can cross the synthetic-to-observation boundary.
METHODS = {
    "sensor": (r"sensor|battery|calibrat|repair|equipment|maintenan|hardware|uptime|device|firmware",
               "Check device power, clocks, firmware and uptime logs before interpreting gaps."),
    "effort": (r"effort|standardiz|standardis|coverage|replicate|survey intensity|sampling rate",
               "Compare equal operational hours and replicate visits across survey periods."),
    "habitat": (r"habitat|vegetation|canopy|disturbance|land use",
                "Compare habitat notes and canopy condition with a matched reference site."),
    "field": (r"field|ground.truth|site visit|resurvey|revisit|transect|survey",
              "Verify on a repeat survey under comparable conditions within the approved field plan."),
    "bias": (r"bias|detectability|detection probab|sampling|occupancy|control site",
             "Compare raw detections with effort-adjusted occupancy and document changes in detectability."),
    "replicate": (r"repeat|re.record|rerecord|additional|collect|reacquire|resample|more (?:data|record)",
                  "Collect independent repeat observations across times of day with capture metadata."),
    "audio": (r"spectrogram|acoustic|audio|call|sound|vocali",
              "Review the original spectrogram against background-only segments for masking and overlapping calls."),
    "image": (r"image|camera|visual|frame|photo|video",
              "Inspect adjacent full-resolution frames for occlusion, motion blur and repeated individuals."),
    "sync": (r"synchron|time.?stamp|align|cross.check|pair|multimodal|both modal",
             "Align clocks and confirm the same place and time before combining audio and imagery."),
    "expert": (r"expert|specialist|taxonom|human|manual|peer review|ornitholog|biologist",
               "Request independent expert review of the original evidence before reporting."),
    "reference": (r"reference|catalog|library|known species|database|voucher|taxonom",
                  "Compare diagnostic traits with curated regional references and check coverage gaps."),
    "quality": (r"noise|quality|interference|background|wind|rain|artefact|artifact",
                "Check for environmental interference using a nearby control capture under similar conditions."),
    "uncertainty": (r"uncertain|confidence|interval|bootstrap|variance|sensitivity",
                    "Review uncertainty drivers and compare results across replicate samples."),
    "review": (r"review|inspect|validat|verif|confirm|monitor|investigat|check|assess",
               "Inspect the original record and document the evidence needed for verification."),
}

CATEGORY_PATTERNS = {
    "sensor_failure": r"(sensor|camera|recorder|microphone|battery|device).{0,24}(fail|fault|offline|outage|malfunction|dead)|zero effort|equipment failure|failed sensor",
    "conflict": r"conflict|contradict|disagree|inconsistent (modal|audio)|mismatch",
    "low_effort": r"(low|reduced|poor|sparse|declining|insufficient|uneven|limited) (monitoring |survey |sampling )?(effort|coverage|visits)|effort drop",
    "sampling_bias": r"bias|misleading|false trend|richness|firmware|detectability",
    "potential_local_loss": r"(potential|likely|genuine|suspected|possible|true) (local )?(species )?(loss|decline|disappear)|local (species )?loss",
    "apparent_loss": r"disappear|apparent (species )?(loss|decline)|non.?detection|no longer detected|absence",
    "habitat_disturbance": r"habitat|disturban|canopy|fragmentation|logging",
    "verification": r"field verif|site priorit|audit budget|resource unit",
    "missing_modality": r"missing (modal|audio|image|visual|camera)|audio only|image only|no (visual|audio|image)|single modality",
    "low_quality": r"low quality|poor quality|blur|obscur|occlu|degraded|clipp|low snr|silent|low confidence",
    "environmental_noise": r"noise|rain|wind|machinery|interference|artefact|artifact|false positive|false trigger|blank frame",
    "potentially_unfamiliar_biology": r"unfamiliar|unknown|novel|unidentified|out of (distribution|reference)|unrecognized",
    "known_species": r"\bknown\b|recognized species|high confidence|species detection|identified species",
    "uncertainty": r"uncertainty|entropy|confidence interval",
    "occupancy": r"occupancy|presence probability",
    "ambiguous": r"ambiguous|inconclusive|uncertain|weak evidence",
}

# Methods must also be appropriate for the live category and available modalities.
ALLOWED = {
    "sensor_failure": "sensor effort field",
    "low_effort": "effort sensor bias field",
    "sampling_bias": "bias effort sensor uncertainty",
    "potential_local_loss": "field habitat effort bias expert uncertainty",
    "apparent_loss": "effort field sensor bias",
    "habitat_disturbance": "habitat field bias effort",
    "verification": "field effort bias uncertainty expert",
    "occupancy": "uncertainty bias effort field",
    "uncertainty": "uncertainty effort field expert bias",
    "known_species": "reference expert image audio quality",
    "potentially_unfamiliar_biology": "expert reference replicate quality audio image sync",
    "conflict": "sync expert replicate image audio reference quality",
    "environmental_noise": "quality replicate audio image sensor",
    "missing_modality": "replicate sync image audio expert",
    "low_quality": "quality replicate image audio sensor",
    "ambiguous": "quality replicate expert image audio reference",
}

DISCOVERY_CLAIM = re.compile(r"(?:discover\w*|confirm\w*|definit\w*|declare\w*|is a).{0,24}(?:new|novel) species|(?:new|novel) species.{0,20}(?:found|discover|confirm|proven)", re.I)
EXTINCTION_CLAIM = re.compile(r"\bextinct(?:ion)?\b|permanently (?:gone|absent)|confirmed (?:absence|local loss)", re.I)


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def category_for(text: str) -> Category | None:
    token = normalize(text)
    if token.replace(" ", "_") in get_args(Category):
        return token.replace(" ", "_")
    return next((key for key, pattern in CATEGORY_PATTERNS.items() if re.search(pattern, token)), None)


def tags_for(text: str) -> set[str]:
    value = normalize(text)
    return {tag for tag, pattern in {
        "audio": r"audio|acoustic|microphone|recording|vocal|song|spectrogram|call",
        "image": r"image|camera|photo|frame|visual|video",
        "noise": r"noise|rain|wind|interference|machinery",
        "effort": r"effort|coverage|visits",
        "sensor": r"sensor|device|firmware|outage|battery",
        "habitat": r"habitat|canopy|disturbance",
    }.items() if re.search(pattern, value)}


def extract_methods(text: str, category: Category) -> list[str]:
    safe = " ".join(
        sentence for sentence in re.split(r"[.!?\n;]", text)
        if not re.search(r"\b(?:never|avoid|not|don't|without|skip)\b", sentence, re.I)
    )
    return [key for key in (*ALLOWED[category].split(), "review")
            if re.search(METHODS[key][0], safe, re.I)]
