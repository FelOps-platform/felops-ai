"""Offline dataset-loading tests for the retrieval eval seed (Task 2.9)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from evals.retrieval.dataset import (
    DatasetValidationError,
    load_corpus,
    load_eval_cases,
    parse_sections,
)

EN_TEXT = "# Title\n\n## Alpha\n\nEnglish body.\n"
AR_TEXT = "# عنوان\n\n## ألفا\n\nنص عربي.\n"
EN_PATH = "kb/en/doc-a.txt"
AR_PATH = "kb/ar/doc-a.ar.txt"


def _manifest_entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "doc_id": "doc-a",
        "title_en": "Doc A",
        "title_ar": "مستند أ",
        "en_path": EN_PATH,
        "ar_path": AR_PATH,
    }
    entry.update(overrides)
    return entry


def _qa_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "qa-001",
        "doc_id": "doc-a",
        "section": "Alpha",
        "question": {"en": "Question?", "ar": "سؤال؟"},
        "answer": {"en": "Answer.", "ar": "جواب."},
    }
    row.update(overrides)
    return row


def _write_fixtures(
    tmp_path: Path,
    *,
    en_text: str = EN_TEXT,
    ar_text: str = AR_TEXT,
    documents: list[dict[str, Any]] | None = None,
    rows: list[dict[str, Any]] | None = None,
    write_qa: bool = True,
) -> Path:
    root = tmp_path / "fixtures"
    (root / "kb" / "en").mkdir(parents=True)
    (root / "kb" / "ar").mkdir(parents=True)
    (root / "qa").mkdir(parents=True)
    (root / "kb" / "en" / "doc-a.txt").write_text(en_text, encoding="utf-8")
    (root / "kb" / "ar" / "doc-a.ar.txt").write_text(ar_text, encoding="utf-8")
    manifest = {"documents": documents if documents is not None else [_manifest_entry()]}
    (root / "kb" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if write_qa:
        qa_rows = rows if rows is not None else [_qa_row()]
        payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in qa_rows)
        (root / "qa" / "qa_seed.jsonl").write_text(payload + "\n", encoding="utf-8")
    return root


def test_parse_sections_returns_ordered_spans() -> None:
    text = "# Title\n\n## One\n\nbody one\n\n## Two\n\nbody two\n"
    sections = parse_sections(text)

    assert [section.heading for section in sections] == ["One", "Two"]
    first, second = sections
    assert first.heading_start == text.index("## One")
    assert first.body_start == first.heading_start + len("## One\n")
    assert first.end == second.heading_start
    assert second.end == len(text)


def test_loads_real_fixture_corpus_and_cases() -> None:
    corpus, cases = load_eval_cases()

    assert {locale: len(docs) for locale, docs in corpus.items()} == {"en": 5, "ar": 5}
    assert len(cases) == 104
    assert Counter(case.slice_name for case in cases) == {
        "en_on_en": 20,
        "ar_on_en": 20,
        "ar_variants_on_en": 12,
        "ar_on_ar": 20,
        "en_on_ar": 20,
        "ar_variants_on_ar": 12,
    }
    assert len({case.case_id for case in cases}) == 104


def test_real_fixture_en_ar_headings_align_by_position() -> None:
    corpus, cases = load_eval_cases()

    for doc_id, en_doc in corpus["en"].items():
        ar_doc = corpus["ar"][doc_id]
        assert len(en_doc.sections) == len(ar_doc.sections) > 0

    for case in cases:
        doc = corpus[case.corpus][case.gold_doc_id]
        section = doc.sections[case.gold_section_index]
        assert case.gold_section_heading == section.heading
        assert case.gold_section_span == section


def test_qa_019_ar_resolves_mirrored_section() -> None:
    corpus, cases = load_eval_cases()
    case = next(
        item
        for item in cases
        if item.qa_id == "qa-019" and item.slice_name == "ar_on_ar"
    )

    ar_doc = corpus["ar"]["orders-support"]
    assert case.gold_section_en == "Promo codes and gift cards"
    assert case.gold_section_heading == "أكواد الخصم وبطاقات الهدايا"
    assert case.gold_section_span == ar_doc.sections[2]


def test_load_corpus_missing_manifest(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path)
    (root / "kb" / "manifest.json").unlink()

    with pytest.raises(DatasetValidationError, match="manifest"):
        load_corpus(root)


def test_load_corpus_missing_kb_file(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path)
    (root / "kb" / "en" / "doc-a.txt").unlink()

    with pytest.raises(DatasetValidationError, match="missing en document"):
        load_corpus(root)


def test_load_corpus_rejects_duplicate_doc_id(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, documents=[_manifest_entry(), _manifest_entry()])

    with pytest.raises(DatasetValidationError, match="duplicate doc_id"):
        load_corpus(root)


@pytest.mark.parametrize(
    "manifest_payload",
    [
        pytest.param([], id="root-is-list"),
        pytest.param({}, id="documents-missing"),
        pytest.param({"documents": []}, id="documents-empty"),
        pytest.param({"documents": {}}, id="documents-not-list"),
        pytest.param({"documents": "doc-a"}, id="documents-string"),
    ],
)
def test_load_corpus_rejects_invalid_documents_manifest(
    tmp_path: Path, manifest_payload: Any
) -> None:
    root = _write_fixtures(tmp_path)
    (root / "kb" / "manifest.json").write_text(
        json.dumps(manifest_payload), encoding="utf-8"
    )

    with pytest.raises(DatasetValidationError, match="non-empty list"):
        load_corpus(root)


def test_load_corpus_rejects_non_dict_manifest_entry(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, documents=["doc-a"])

    with pytest.raises(DatasetValidationError, match="entries must be objects"):
        load_corpus(root)


def test_load_corpus_rejects_blank_doc_id(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, documents=[_manifest_entry(doc_id="   ")])

    with pytest.raises(DatasetValidationError, match="blank doc_id"):
        load_corpus(root)


@pytest.mark.parametrize("missing_field", ["en_path", "ar_path"])
def test_load_corpus_rejects_missing_path_field(
    tmp_path: Path, missing_field: str
) -> None:
    entry = _manifest_entry()
    del entry[missing_field]
    root = _write_fixtures(tmp_path, documents=[entry])

    with pytest.raises(DatasetValidationError, match=f"missing {missing_field}"):
        load_corpus(root)


def test_load_corpus_rejects_invalid_utf8_document(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path)
    (root / "kb" / "en" / "doc-a.txt").write_bytes(b"\xff\xfe")

    with pytest.raises(DatasetValidationError, match="invalid en document"):
        load_corpus(root)


def test_load_corpus_rejects_heading_count_mismatch(tmp_path: Path) -> None:
    ar_text = "# عنوان\n\n## ألفا\n\nنص.\n\n## ثانية\n\nنص آخر.\n"
    root = _write_fixtures(tmp_path, ar_text=ar_text)

    with pytest.raises(DatasetValidationError, match="mirrored"):
        load_corpus(root)


def test_load_eval_cases_missing_qa_seed(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, write_qa=False)

    with pytest.raises(DatasetValidationError, match="qa seed not found"):
        load_eval_cases(root)


def test_load_eval_cases_rejects_duplicate_qa_id(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, rows=[_qa_row(), _qa_row()])

    with pytest.raises(DatasetValidationError, match="duplicate QA id"):
        load_eval_cases(root)


def test_load_eval_cases_rejects_unknown_doc_id(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, rows=[_qa_row(doc_id="missing-doc")])

    with pytest.raises(DatasetValidationError, match="unknown doc_id"):
        load_eval_cases(root)


def test_load_eval_cases_rejects_unknown_section(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, rows=[_qa_row(section="Missing Section")])

    with pytest.raises(DatasetValidationError, match="not found"):
        load_eval_cases(root)


def test_load_eval_cases_rejects_blank_question(tmp_path: Path) -> None:
    root = _write_fixtures(
        tmp_path, rows=[_qa_row(question={"en": "   ", "ar": "سؤال؟"})]
    )

    with pytest.raises(DatasetValidationError, match="question.en"):
        load_eval_cases(root)


def test_load_eval_cases_rejects_blank_variant(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, rows=[_qa_row(ar_variants=["  "])])

    with pytest.raises(DatasetValidationError, match="ar_variants"):
        load_eval_cases(root)


def test_load_corpus_rejects_duplicate_section_heading(tmp_path: Path) -> None:
    en_text = "# Title\n\n## Alpha\n\nfirst\n\n## Alpha\n\nsecond\n"
    root = _write_fixtures(tmp_path, en_text=en_text)

    with pytest.raises(DatasetValidationError, match="duplicate en section heading"):
        load_corpus(root)


def test_load_corpus_wraps_invalid_utf8_manifest(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path)
    (root / "kb" / "manifest.json").write_bytes(b"\xff\xfe")

    with pytest.raises(DatasetValidationError, match="cannot read manifest"):
        load_corpus(root)


def test_load_corpus_wraps_unreadable_document(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path)
    path = root / "kb" / "en" / "doc-a.txt"
    path.unlink()
    path.mkdir()

    with pytest.raises(DatasetValidationError, match="cannot read en document"):
        load_corpus(root)


def test_load_eval_cases_wraps_invalid_utf8_qa_seed(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path)
    (root / "qa" / "qa_seed.jsonl").write_bytes(b"\xff\xfe")

    with pytest.raises(DatasetValidationError, match="cannot read qa seed"):
        load_eval_cases(root)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("", id="empty"),
        pytest.param("   \n\n", id="whitespace-only"),
    ],
)
def test_load_eval_cases_rejects_empty_qa_seed(tmp_path: Path, payload: str) -> None:
    root = _write_fixtures(tmp_path)
    (root / "qa" / "qa_seed.jsonl").write_text(payload, encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="qa seed is empty"):
        load_eval_cases(root)


def test_load_eval_cases_rejects_malformed_qa_json(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path)
    (root / "qa" / "qa_seed.jsonl").write_text("{not json}\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="invalid QA JSON on line 1"):
        load_eval_cases(root)


def test_load_eval_cases_rejects_non_dict_qa_line(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path)
    (root / "qa" / "qa_seed.jsonl").write_text("[]\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="QA line 1 must be an object"):
        load_eval_cases(root)


def test_load_eval_cases_rejects_non_list_ar_variants(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, rows=[_qa_row(ar_variants="variant")])

    with pytest.raises(DatasetValidationError, match="ar_variants must be a list"):
        load_eval_cases(root)


def test_load_eval_cases_rejects_non_string_ar_variant(tmp_path: Path) -> None:
    root = _write_fixtures(tmp_path, rows=[_qa_row(ar_variants=[123])])

    with pytest.raises(DatasetValidationError, match="ar_variants entries"):
        load_eval_cases(root)
