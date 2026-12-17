"""Load and validate the fixture corpus and Q&A seed for retrieval evals.

The loader mirrors ``IngestionPipeline``: files are decoded strictly as UTF-8
and passed through ``normalize_and_validate_text`` so parsed section offsets
line up byte-for-byte with the chunks produced during ingestion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.retrieval.schema import (
    CorpusDocument,
    CorpusLocale,
    EvalQueryCase,
    SectionSpan,
)
from felops.domain.ingestion import IngestionError
from felops.services.ingestion.text import decode_utf8_strict, normalize_and_validate_text

_FIXTURES_ROOT = Path(__file__).resolve().parents[2] / "fixtures"
_LOCALES: tuple[CorpusLocale, ...] = ("en", "ar")
_PATH_FIELDS: dict[CorpusLocale, str] = {"en": "en_path", "ar": "ar_path"}
_TITLE_FIELDS: dict[CorpusLocale, str] = {"en": "title_en", "ar": "title_ar"}


class DatasetValidationError(ValueError):
    """Raised when the fixture dataset is missing, malformed, or inconsistent."""


def _resolve_root(fixtures_root: Path | None) -> Path:
    return Path(fixtures_root) if fixtures_root is not None else _FIXTURES_ROOT


def parse_sections(normalized_text: str) -> tuple[SectionSpan, ...]:
    """Return ordered ``## `` section spans for normalized document text."""
    starts: list[tuple[str, int, int]] = []
    position = 0
    for line in normalized_text.splitlines(keepends=True):
        if line.startswith("## "):
            starts.append((line[3:].strip(), position, position + len(line)))
        position += len(line)

    sections: list[SectionSpan] = []
    for index, (heading, heading_start, body_start) in enumerate(starts):
        end = starts[index + 1][1] if index + 1 < len(starts) else len(normalized_text)
        sections.append(
            SectionSpan(
                heading=heading,
                heading_start=heading_start,
                body_start=body_start,
                end=end,
            )
        )
    return tuple(sections)


def _read_json(path: Path, *, kind: str) -> Any:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise DatasetValidationError(f"{kind} not found: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise DatasetValidationError(f"cannot read {kind} at {path}: {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"invalid JSON in {kind} at {path}: {exc}") from exc


def _ensure_unique_headings(
    sections: tuple[SectionSpan, ...], *, doc_id: str, locale: CorpusLocale
) -> None:
    seen: set[str] = set()
    for span in sections:
        key = " ".join(span.heading.split()).casefold()
        if key in seen:
            raise DatasetValidationError(
                f"{doc_id}: duplicate {locale} section heading {span.heading!r}"
            )
        seen.add(key)


def _load_document(
    root: Path,
    *,
    entry: dict[str, Any],
    locale: CorpusLocale,
) -> CorpusDocument:
    doc_id = entry.get("doc_id")
    relative_path = entry.get(_PATH_FIELDS[locale])
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise DatasetValidationError(f"{doc_id}: missing {_PATH_FIELDS[locale]}")
    path = root / relative_path
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise DatasetValidationError(f"{doc_id}: missing {locale} document at {path}") from exc
    except OSError as exc:
        raise DatasetValidationError(
            f"{doc_id}: cannot read {locale} document at {path}: {exc}"
        ) from exc
    try:
        text = normalize_and_validate_text(decode_utf8_strict(raw))
    except IngestionError as exc:
        raise DatasetValidationError(
            f"{doc_id}: invalid {locale} document at {path}: {exc}"
        ) from exc

    try:
        sections = parse_sections(text)
    except ValueError as exc:
        raise DatasetValidationError(f"{doc_id}: invalid {locale} headings: {exc}") from exc
    _ensure_unique_headings(sections, doc_id=doc_id, locale=locale)

    title = entry.get(_TITLE_FIELDS[locale])
    return CorpusDocument(
        doc_id=doc_id,
        locale=locale,
        title=title if isinstance(title, str) and title.strip() else doc_id,
        path=relative_path,
        text=text,
        sections=sections,
    )


def load_corpus(
    fixtures_root: Path | None = None,
) -> dict[CorpusLocale, dict[str, CorpusDocument]]:
    """Load the manifest-scoped ``.txt`` corpus for both locales."""
    root = _resolve_root(fixtures_root)
    manifest = _read_json(root / "kb" / "manifest.json", kind="manifest")
    documents = manifest.get("documents") if isinstance(manifest, dict) else None
    if not isinstance(documents, list) or not documents:
        raise DatasetValidationError("manifest documents must be a non-empty list")

    corpus: dict[CorpusLocale, dict[str, CorpusDocument]] = {"en": {}, "ar": {}}
    seen: set[str] = set()
    for entry in documents:
        if not isinstance(entry, dict):
            raise DatasetValidationError("manifest document entries must be objects")
        doc_id = entry.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise DatasetValidationError("manifest document is missing or has a blank doc_id")
        if doc_id in seen:
            raise DatasetValidationError(f"duplicate doc_id in manifest: {doc_id}")
        seen.add(doc_id)

        loaded = {
            locale: _load_document(root, entry=entry, locale=locale) for locale in _LOCALES
        }
        en_sections = loaded["en"].sections
        ar_sections = loaded["ar"].sections
        if not en_sections or len(en_sections) != len(ar_sections):
            raise DatasetValidationError(
                f"{doc_id}: expected mirrored non-empty headings, got "
                f"{len(en_sections)} en and {len(ar_sections)} ar"
            )
        for locale in _LOCALES:
            corpus[locale][doc_id] = loaded[locale]

    return corpus


def _read_qa_rows(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise DatasetValidationError(f"qa seed not found: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise DatasetValidationError(f"cannot read qa seed at {path}: {exc}") from exc

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"invalid QA JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise DatasetValidationError(f"QA line {line_number} must be an object")
        rows.append(row)
    if not rows:
        raise DatasetValidationError(f"qa seed is empty: {path}")
    return rows


def _gold_section(
    row: dict[str, Any],
    corpus: dict[CorpusLocale, dict[str, CorpusDocument]],
) -> tuple[str, int, str, str, SectionSpan]:
    qa_id = row["id"]
    doc_id = row.get("doc_id")
    section = row.get("section")
    if not isinstance(doc_id, str) or doc_id not in corpus["en"]:
        raise DatasetValidationError(f"{qa_id}: unknown doc_id {doc_id!r}")
    if not isinstance(section, str) or not section.strip():
        raise DatasetValidationError(f"{qa_id}: section must be a non-blank string")

    en_doc = corpus["en"][doc_id]
    ar_doc = corpus["ar"][doc_id]
    try:
        index = next(i for i, span in enumerate(en_doc.sections) if span.heading == section)
    except StopIteration as exc:
        raise DatasetValidationError(
            f"{qa_id}: section {section!r} not found in {doc_id}"
        ) from exc

    ar_span = ar_doc.sections[index]
    return doc_id, index, section, ar_span.heading, ar_span


def _question_texts(row: dict[str, Any]) -> tuple[str, str]:
    qa_id = row["id"]
    question = row.get("question")
    if not isinstance(question, dict):
        raise DatasetValidationError(f"{qa_id}: question must be an object")
    english = question.get("en")
    arabic = question.get("ar")
    for label, value in (("question.en", english), ("question.ar", arabic)):
        if not isinstance(value, str) or not value.strip():
            raise DatasetValidationError(f"{qa_id}: {label} must not be blank")
    return english, arabic


def _variant_texts(row: dict[str, Any]) -> list[str]:
    variants = row.get("ar_variants")
    if variants is None:
        return []
    qa_id = row["id"]
    if not isinstance(variants, list):
        raise DatasetValidationError(f"{qa_id}: ar_variants must be a list")
    for variant in variants:
        if not isinstance(variant, str) or not variant.strip():
            raise DatasetValidationError(f"{qa_id}: ar_variants entries must not be blank")
    return variants


def _make_case(
    *,
    case_id: str,
    qa_id: str,
    slice_name: str,
    corpus: CorpusLocale,
    query_language: str,
    query_text: str,
    doc_id: str,
    section_en: str,
    section_heading: str,
    section_index: int,
    span: SectionSpan,
) -> EvalQueryCase:
    return EvalQueryCase(
        case_id=case_id,
        qa_id=qa_id,
        slice_name=slice_name,
        corpus=corpus,
        query_language=query_language,
        query_text=query_text,
        gold_doc_id=doc_id,
        gold_section_en=section_en,
        gold_section_heading=section_heading,
        gold_section_index=section_index,
        gold_section_span=span,
    )


def load_eval_cases(
    fixtures_root: Path | None = None,
) -> tuple[dict[CorpusLocale, dict[str, CorpusDocument]], list[EvalQueryCase]]:
    """Load the corpus and expand the Q&A seed into deterministic eval cases."""
    root = _resolve_root(fixtures_root)
    corpus = load_corpus(root)
    rows = _read_qa_rows(root / "qa" / "qa_seed.jsonl")

    cases: list[EvalQueryCase] = []
    seen_ids: set[str] = set()
    for row in rows:
        qa_id = row.get("id")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise DatasetValidationError("QA id must be a non-blank string")
        if qa_id in seen_ids:
            raise DatasetValidationError(f"duplicate QA id: {qa_id}")
        seen_ids.add(qa_id)

        doc_id, index, section_en, ar_heading, ar_span = _gold_section(row, corpus)
        en_span = corpus["en"][doc_id].sections[index]
        english, arabic = _question_texts(row)
        variants = _variant_texts(row)

        cases.append(
            _make_case(
                case_id=f"{qa_id}::en_on_en",
                qa_id=qa_id,
                slice_name="en_on_en",
                corpus="en",
                query_language="en",
                query_text=english,
                doc_id=doc_id,
                section_en=section_en,
                section_heading=en_span.heading,
                section_index=index,
                span=en_span,
            )
        )
        cases.append(
            _make_case(
                case_id=f"{qa_id}::ar_on_en",
                qa_id=qa_id,
                slice_name="ar_on_en",
                corpus="en",
                query_language="ar",
                query_text=arabic,
                doc_id=doc_id,
                section_en=section_en,
                section_heading=en_span.heading,
                section_index=index,
                span=en_span,
            )
        )
        for variant_index, variant in enumerate(variants, start=1):
            cases.append(
                _make_case(
                    case_id=f"{qa_id}#var-{variant_index}::ar_variants_on_en",
                    qa_id=qa_id,
                    slice_name="ar_variants_on_en",
                    corpus="en",
                    query_language="ar_variants",
                    query_text=variant,
                    doc_id=doc_id,
                    section_en=section_en,
                    section_heading=en_span.heading,
                    section_index=index,
                    span=en_span,
                )
            )
        cases.append(
            _make_case(
                case_id=f"{qa_id}::ar_on_ar",
                qa_id=qa_id,
                slice_name="ar_on_ar",
                corpus="ar",
                query_language="ar",
                query_text=arabic,
                doc_id=doc_id,
                section_en=section_en,
                section_heading=ar_heading,
                section_index=index,
                span=ar_span,
            )
        )
        cases.append(
            _make_case(
                case_id=f"{qa_id}::en_on_ar",
                qa_id=qa_id,
                slice_name="en_on_ar",
                corpus="ar",
                query_language="en",
                query_text=english,
                doc_id=doc_id,
                section_en=section_en,
                section_heading=ar_heading,
                section_index=index,
                span=ar_span,
            )
        )
        for variant_index, variant in enumerate(variants, start=1):
            cases.append(
                _make_case(
                    case_id=f"{qa_id}#var-{variant_index}::ar_variants_on_ar",
                    qa_id=qa_id,
                    slice_name="ar_variants_on_ar",
                    corpus="ar",
                    query_language="ar_variants",
                    query_text=variant,
                    doc_id=doc_id,
                    section_en=section_en,
                    section_heading=ar_heading,
                    section_index=index,
                    span=ar_span,
                )
            )

    return corpus, cases
