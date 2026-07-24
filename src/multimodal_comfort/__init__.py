"""Reusable components for privacy-conscious multimodal comfort analysis."""

from .evaluation import comfort_label
from .features import extract_window_features

__all__ = ["comfort_label", "extract_window_features"]
__version__ = "0.1.0"

