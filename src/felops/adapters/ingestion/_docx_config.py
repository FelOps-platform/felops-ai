"""Dependency-free configuration dataclass for DOCX parsing."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DocxParserConfig:
    """Configuration bounds for ``LightweightDocxParser``."""

    max_extracted_chars: int = 2_000_000
    max_uncompressed_bytes: int = 100 * 1024 * 1024
    max_zip_entries: int = 2000
    max_compression_ratio: float = 100.0
    min_text_chars: int = 40
    min_image_px: int = 64
    max_image_px: int = 2048
    max_image_pixels: int = 50_000_000
    max_images_per_doc: int = 20

    def __post_init__(self) -> None:
        if self.max_extracted_chars <= 0:
            raise ValueError("max_extracted_chars must be positive")
        if self.max_uncompressed_bytes <= 0 or self.max_zip_entries <= 0:
            raise ValueError("max_uncompressed_bytes and max_zip_entries must be positive")
        if not math.isfinite(self.max_compression_ratio) or self.max_compression_ratio <= 1.0:
            raise ValueError("max_compression_ratio must be a finite number > 1.0")
        if self.min_text_chars < 0:
            raise ValueError("min_text_chars must be non-negative")
        if self.min_image_px < 1:
            raise ValueError("min_image_px must be at least 1")
        if self.max_image_px < 64:
            raise ValueError("max_image_px must be at least 64")
        if self.max_image_px < self.min_image_px:
            raise ValueError("max_image_px must be greater than or equal to min_image_px")
        if self.max_image_pixels <= 0:
            raise ValueError("max_image_pixels must be positive")
        if self.max_images_per_doc < 0:
            raise ValueError("max_images_per_doc must be non-negative")
