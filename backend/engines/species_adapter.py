"""Replaceable species classification adapter interface.

YOLO11 pretrained on COCO detects coarse categories (e.g., 'bird', 'cat', 'dog',
'elephant', 'bear') and cannot reliably classify fine-grained wildlife species.
Keep species identification isolated behind this adapter contract so a dedicated
wildlife classifier (e.g., BioCLIP or a fine-tuned model) can be plugged in later.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class SpeciesPrediction:
    """Result returned by a downstream species classification adapter."""

    species: str
    confidence: float
    adapter_name: str
    metadata: dict[str, Any] = field(default_factory=dict)


class SpeciesClassifierAdapter(ABC):
    """Abstract adapter for fine-grained wildlife species classification."""

    @property
    @abstractmethod
    def adapter_name(self) -> str:
        """Human-readable identifier for this species classifier adapter."""

    @abstractmethod
    def classify(
        self,
        crop_bgr: np.ndarray,
        coarse_label: str,
        context: dict[str, Any] | None = None,
    ) -> SpeciesPrediction | None:
        """Classify a cropped detection into a fine-grained species, or return None."""


class NoOpSpeciesClassifier(SpeciesClassifierAdapter):
    """Default adapter that preserves coarse detector labels without guessing species."""

    @property
    def adapter_name(self) -> str:
        return "none (coarse detector classes only)"

    def classify(
        self,
        crop_bgr: np.ndarray,
        coarse_label: str,
        context: dict[str, Any] | None = None,
    ) -> SpeciesPrediction | None:
        return None
