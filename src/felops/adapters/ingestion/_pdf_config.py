"""Dependency-free configuration dataclasses for PDF parsing."""

from __future__ import annotations

import math
from dataclasses import dataclass

from felops.adapters.ingestion._pdf_layout import PdfClassifierThresholds


@dataclass(frozen=True, slots=True)
class PdfParserConfig:
    """Configuration bounds and thresholds for ``LightweightPdfParser``."""

    max_pages: int = 50
    max_extracted_chars: int = 2_000_000
    render_dpi: int = 150
    min_digital_chars: int = 40
    arabic_char_ratio: float = 0.10
    arabic_min_chars: int = 15
    garbled_char_ratio: float = 0.15
    scan_image_area_ratio: float = 0.85
    scan_max_chars: int = 80
    min_image_px: int = 64
    min_image_area_ratio: float = 0.01
    max_images_per_page: int = 5
    max_images_per_doc: int = 20

    def __post_init__(self) -> None:
        if self.max_pages <= 0 or self.max_extracted_chars <= 0:
            raise ValueError("max_pages and max_extracted_chars must be positive")
        if self.render_dpi < 72 or self.render_dpi > 300:
            raise ValueError("render_dpi must be between 72 and 300")
        if self.min_digital_chars < 0:
            raise ValueError("min_digital_chars must be non-negative")
        if not math.isfinite(self.arabic_char_ratio) or not (0.0 < self.arabic_char_ratio <= 1.0):
            raise ValueError("arabic_char_ratio must be in (0.0, 1.0]")
        if self.arabic_min_chars < 1:
            raise ValueError("arabic_min_chars must be at least 1")
        if not math.isfinite(self.garbled_char_ratio) or not (0.0 < self.garbled_char_ratio <= 1.0):
            raise ValueError("garbled_char_ratio must be in (0.0, 1.0]")
        if not math.isfinite(self.scan_image_area_ratio) or not (
            0.0 < self.scan_image_area_ratio <= 1.0
        ):
            raise ValueError("scan_image_area_ratio must be in (0.0, 1.0]")
        if self.scan_max_chars < self.min_digital_chars:
            raise ValueError("scan_max_chars must be >= min_digital_chars")
        if self.min_image_px < 1:
            raise ValueError("min_image_px must be at least 1")
        if not math.isfinite(self.min_image_area_ratio) or not (
            0.0 <= self.min_image_area_ratio <= 1.0
        ):
            raise ValueError("min_image_area_ratio must be in [0.0, 1.0]")
        if self.max_images_per_page < 0 or self.max_images_per_doc < 0:
            raise ValueError("image caps must be non-negative")

    def to_classifier_thresholds(self) -> PdfClassifierThresholds:
        return PdfClassifierThresholds(
            min_digital_chars=self.min_digital_chars,
            arabic_char_ratio=self.arabic_char_ratio,
            arabic_min_chars=self.arabic_min_chars,
            garbled_char_ratio=self.garbled_char_ratio,
            scan_image_area_ratio=self.scan_image_area_ratio,
            scan_max_chars=self.scan_max_chars,
        )
