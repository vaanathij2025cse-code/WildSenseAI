"""Custom domain exceptions for WildSense AI."""

from __future__ import annotations


class WildSenseError(Exception):
    """Base exception for all WildSense AI domain errors."""


class InvalidMediaError(WildSenseError):
    """Raised when an uploaded or local image/video is unsupported or unreadable."""


class ModelNotFoundError(WildSenseError):
    """Raised when required local model weights are missing."""


class UnsupportedDeviceError(WildSenseError):
    """Raised when a requested inference device (e.g. CUDA) is unavailable."""


class InferenceError(WildSenseError):
    """Raised when model loading or inference fails unexpectedly."""
