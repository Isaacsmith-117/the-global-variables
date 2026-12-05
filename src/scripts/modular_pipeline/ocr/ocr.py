"""Public OCR interface used by the modular pipeline."""

from .reader import SelectiveBottleOCR
from .values import NUMERIC, parse_value, plausible_value

BottleOCR = SelectiveBottleOCR

__all__ = ["BottleOCR", "NUMERIC", "parse_value", "plausible_value"]
