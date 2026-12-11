"""Dependency-free configuration dataclass for web URL HTML parsing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class UrlParserConfig:
    """Configuration bounds and extraction options for ``TrafilaturaUrlParser``.

    Note: when ``include_links`` or ``include_images`` is enabled, relative URLs
    resolve against the sanitized submitted ``source.ref`` rather than a final
    post-redirect URL because ``SourceFetcher`` returns fetched bytes only.
    """

    max_extracted_chars: int = 2_000_000
    max_html_elements: int = 200_000
    include_tables: bool = True
    include_links: bool = False
    include_images: bool = False
    include_comments: bool = False
    favor_recall: bool = False
    favor_precision: bool = False
    prepend_title: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.max_extracted_chars, bool) or self.max_extracted_chars <= 0:
            raise ValueError("max_extracted_chars must be a positive integer")
        if isinstance(self.max_html_elements, bool) or self.max_html_elements <= 0:
            raise ValueError("max_html_elements must be a positive integer")
        if self.favor_recall and self.favor_precision:
            raise ValueError("favor_recall and favor_precision cannot both be True")
