"""Unit tests for the heading-aware, context-enriched Markdown chunker."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.retrieval.dataset import parse_sections
from felops.adapters.ingestion import HEADING_CHUNKER_VERSION, HeadingAwareChunker
from felops.domain.ingestion import ChunkingConfig, IngestionSource, SourceType
from felops.ports.ingestion import Chunker
from felops.services.ingestion.text import decode_utf8_strict, normalize_and_validate_text


def _source(
    *,
    workspace_id: str = "ws-1",
    agent_id: str = "agent-1",
    source_id: str = "src-1",
    name: str = "shipping-delivery.ar.txt",
) -> IngestionSource:
    return IngestionSource(
        workspace_id=workspace_id,
        agent_id=agent_id,
        source_id=source_id,
        type=SourceType.TXT,
        name=name,
        ref="kb/shipping-delivery.txt",
    )


def test_satisfies_protocol_version_and_index_identity() -> None:
    chunker = HeadingAwareChunker()
    assert isinstance(chunker, Chunker)
    assert HEADING_CHUNKER_VERSION == "heading-v1"
    assert chunker.version == "heading-v1"
    assert chunker.index_identity == "heading-v1:size=1000:overlap=100:ctx=1"

    custom = HeadingAwareChunker(
        ChunkingConfig(chunk_size=500, chunk_overlap=50),
        include_heading_context=False,
    )
    assert custom.index_identity == "heading-v1:size=500:overlap=50:ctx=0"


@pytest.mark.parametrize("text", ["", "   ", "\t\n\r\n  "])
def test_empty_or_whitespace_returns_empty_list(text: str) -> None:
    assert HeadingAwareChunker().chunk(text, source=_source(), content_hash="h") == []


def test_atx_heading_levels_leading_spaces_closing_hashes_and_non_headings() -> None:
    text = (
        "# Level 1\nBody 1.\n\n"
        "   ##   Fees   ##  \nBody 2.\n\n"
        "### C# ##\nBody 3.\n\n"
        "#### Level 4\nBody 4.\n\n"
        "##### Level 5\nBody 5.\n\n"
        "###### Level 6\nBody 6.\n\n"
        "## Real Section\n"
        "    # Four spaces is code not heading\n"
        "\t# Tab is code not heading\n"
        "####### Seven hashes is not heading\n"
        "## ###\n"
        "Order #1042 confirmed.\n"
        "Setext Title\n"
        "===\n"
        "Divider\n"
        "---\n"
    )
    chunks = HeadingAwareChunker().chunk(text, source=_source(), content_hash="h")
    assert [c.heading for c in chunks] == [
        "Level 1",
        "Fees",
        "C#",
        "Level 4",
        "Level 5",
        "Level 6",
        "Real Section",
    ]
    assert chunks[1].heading_path == ("Level 1", "Fees")
    assert chunks[2].heading_path == ("Level 1", "Fees", "C#")
    assert chunks[5].heading_path == (
        "Level 1",
        "Fees",
        "C#",
        "Level 4",
        "Level 5",
        "Level 6",
    )
    assert "Order #1042 confirmed." in chunks[6].text
    assert "Four spaces is code not heading" in chunks[6].text
    assert "Setext Title" in chunks[6].text
    assert "## ###" in chunks[6].text


def test_fenced_code_blocks_ignore_hash_lines_including_unclosed_and_tilde() -> None:
    text = (
        "# Setup\n\n"
        "```bash\n"
        "# Not a heading\n"
        "## Still inside backtick fence\n"
        "```\n\n"
        "~~~python\n"
        "# Inside tilde fence\n"
        "```\n"
        "# Still inside tilde fence because fence char is tilde\n"
        "~~~~\n\n"
        "````markdown\n"
        "```\n"
        "# Inside 4-backtick fence\n"
        "````\n\n"
        "```foo`bar\n"
        "## Real Heading After Inline Backtick\n\n"
        "Real body.\n\n"
        "```python\n"
        "# Inside unclosed fence\n"
        "x = 1\n"
    )
    chunks = HeadingAwareChunker().chunk(text, source=_source(), content_hash="h")
    assert [c.heading for c in chunks] == [
        "Setup",
        "Real Heading After Inline Backtick",
    ]
    assert "# Not a heading" in chunks[0].text
    assert "# Inside tilde fence" in chunks[0].text
    assert "# Inside 4-backtick fence" in chunks[0].text
    assert "# Inside unclosed fence" in chunks[1].text


def test_heading_stack_transitions_skipped_levels_and_multiple_h1s() -> None:
    text = (
        "# First Doc\n"
        "Intro.\n\n"
        "### Deep Jump\n"
        "Deep body.\n\n"
        "## Sibling Under First\n"
        "Sibling body.\n\n"
        "# Second Doc\n"
        "Second body.\n"
    )
    chunks = HeadingAwareChunker().chunk(text, source=_source(), content_hash="h")
    assert [c.heading_path for c in chunks] == [
        ("First Doc",),
        ("First Doc", "Deep Jump"),
        ("First Doc", "Sibling Under First"),
        ("Second Doc",),
    ]
    assert chunks[1].text == "# First Doc\n### Deep Jump\n\nDeep body."
    assert chunks[2].text == "# First Doc\n## Sibling Under First\n\nSibling body."
    assert chunks[3].text == "# Second Doc\n\nSecond body."


def test_no_heading_duplication_and_exact_prefix_on_split_subchunks() -> None:
    p1 = "First paragraph sentence one. " * 4
    p2 = "Second paragraph sentence two. " * 4
    text = f"# Policy\n## Details\n\n{p1.strip()}\n\n{p2.strip()}"
    chunker = HeadingAwareChunker(ChunkingConfig(chunk_size=140, chunk_overlap=20))
    chunks = chunker.chunk(text, source=_source(), content_hash="h")

    assert len(chunks) >= 2
    expected_prefix = "# Policy\n## Details\n\n"
    for chunk in chunks:
        assert chunk.text.startswith(expected_prefix)
        body_part = chunk.text[len(expected_prefix) :]
        assert "# Policy" not in body_part
        assert "## Details" not in body_part
        assert chunk.heading == "Details"
        assert chunk.heading_path == ("Policy", "Details")
        assert len(chunk.text) <= 140


def test_empty_parent_suppressed_and_heading_only_fallback() -> None:
    text = "# Shipping\n## Fees\n\nStandard delivery is AED 25."
    chunks = HeadingAwareChunker().chunk(text, source=_source(), content_hash="h")
    assert len(chunks) == 1
    assert chunks[0].heading == "Fees"
    assert chunks[0].heading_path == ("Shipping", "Fees")
    assert chunks[0].text == "# Shipping\n## Fees\n\nStandard delivery is AED 25."

    # Heading-only documents must never return []
    single_heading = HeadingAwareChunker().chunk("# Only Title", source=_source(), content_hash="h")
    assert len(single_heading) == 1
    assert single_heading[0].text == "# Only Title"
    assert single_heading[0].heading == "Only Title"
    assert single_heading[0].heading_path == ("Only Title",)
    assert (single_heading[0].char_start, single_heading[0].char_end) == (0, len("# Only Title"))

    nested_headings_only = HeadingAwareChunker().chunk(
        "# Parent\n## Child", source=_source(), content_hash="h"
    )
    assert len(nested_headings_only) == 1
    assert nested_headings_only[0].heading == "Child"
    assert nested_headings_only[0].heading_path == ("Parent", "Child")
    assert nested_headings_only[0].text == "# Parent\n## Child"


def test_preamble_and_headingless_never_inject_source_name() -> None:
    src = _source(name="secret-filename.ar.txt")
    headingless = "First plain paragraph.\n\nSecond plain paragraph."
    chunks = HeadingAwareChunker().chunk(headingless, source=src, content_hash="h")
    assert len(chunks) == 1
    assert chunks[0].heading is None
    assert chunks[0].heading_path == ()
    assert chunks[0].text == headingless
    assert src.name not in chunks[0].text

    with_preamble = "Preamble paragraph before heading.\n\n# Main\n\nMain body."
    mixed = HeadingAwareChunker().chunk(with_preamble, source=src, content_hash="h")
    assert len(mixed) == 2
    assert mixed[0].heading is None
    assert mixed[0].heading_path == ()
    assert mixed[0].text == "Preamble paragraph before heading."
    assert src.name not in mixed[0].text
    assert mixed[1].heading == "Main"
    assert mixed[1].heading_path == ("Main",)


def test_include_heading_context_false_omits_prefix_but_keeps_metadata() -> None:
    text = "# Policy\n## Fees\n\nAED 25 flat rate."
    chunker = HeadingAwareChunker(include_heading_context=False)
    chunks = chunker.chunk(text, source=_source(), content_hash="h")
    assert len(chunks) == 1
    assert chunks[0].text == "AED 25 flat rate."
    assert chunks[0].heading == "Fees"
    assert chunks[0].heading_path == ("Policy", "Fees")


@pytest.mark.parametrize(
    "fixture_glob",
    ["fixtures/kb/en/*.txt", "fixtures/kb/ar/*.ar.txt"],
)
def test_real_kb_fixtures_parity_and_arabic_fidelity(fixture_glob: str) -> None:
    paths = sorted(Path(".").glob(fixture_glob))
    assert paths
    chunker = HeadingAwareChunker()

    for path in paths:
        normalized = normalize_and_validate_text(decode_utf8_strict(path.read_bytes()))
        sections = parse_sections(normalized)
        assert sections

        # Extract expected H1 document title
        first_line = normalized.splitlines()[0]
        assert first_line.startswith("# ")
        doc_title = first_line[2:].strip()

        src = _source(source_id=path.stem, name=path.name)
        chunks = chunker.chunk(normalized, source=src, content_hash="fixture-hash")
        assert chunks

        section_headings = [s.heading for s in sections]
        chunk_h2_headings = [c.heading for c in chunks if len(c.heading_path) == 2]
        for expected in section_headings:
            assert expected in chunk_h2_headings

        for chunk in chunks:
            assert 0 <= chunk.char_start < chunk.char_end <= len(normalized)
            assert src.name not in chunk.text
            assert chunk.heading_path[0] == doc_title
            if len(chunk.heading_path) == 2:
                assert chunk.heading_path == (doc_title, chunk.heading)
                expected_prefix = f"# {doc_title}\n## {chunk.heading}\n\n"
                assert chunk.text.startswith(expected_prefix)
                body = chunk.text[len(expected_prefix) :]
                assert f"# {doc_title}" not in body
                assert f"## {chunk.heading}" not in body
            else:
                assert chunk.heading_path == (doc_title,)

            # Lossless preservation of original source substring (including Arabic diacritics)
            raw_slice = normalized[chunk.char_start : chunk.char_end]
            assert raw_slice in chunk.text


def test_oversized_gfm_table_splits_on_rows_with_repeated_header() -> None:
    table = (
        "| Tier | Fee | Notes |\n"
        "| --- | --- | --- |\n"
        "| Standard | AED 25 | Free over AED 250 |\n"
        "| Express | AED 40 | Next business day |\n"
        "| Remote | AED 65 | Extra surcharge applies |\n"
        "| GCC | AED 90 | Customs clearance adds days |"
    )
    text = f"# Shipping\n## Rates\n\n{table}"
    chunker = HeadingAwareChunker(ChunkingConfig(chunk_size=190, chunk_overlap=25))
    chunks = chunker.chunk(text, source=_source(), content_hash="h")

    assert len(chunks) >= 2
    header_lines = "| Tier | Fee | Notes |\n| --- | --- | --- |"
    for idx, chunk in enumerate(chunks):
        assert len(chunk.text) <= 190
        assert chunk.text.startswith("# Shipping\n## Rates\n\n")
        body = chunk.text.split("\n\n", 1)[1]
        assert body.startswith(header_lines), f"Chunk {idx} missing repeated table header: {body!r}"
        assert 0 <= chunk.char_start < chunk.char_end <= len(text)
    # Every data row appears across the chunks without broken overlap fragments
    joined = "\n".join(c.text for c in chunks)
    for row in ("Standard", "Express", "Remote", "GCC"):
        assert row in joined


def test_fenced_code_and_image_caption_blocks_stay_intact_when_fitting() -> None:
    code_block = "```json\n{\n  \"status\": \"ok\",\n  \"code\": 200\n}\n```"
    image_block = (
        "![Image p1_img1](local://ws-1/src-1/p1_img1.png)\n"
        "> Image description: Delivery zone map for UAE.\n"
        "> Covers all seven emirates."
    )
    text = f"# Guide\n\nIntro sentence.\n\n{code_block}\n\n{image_block}\n\nClosing sentence."
    chunker = HeadingAwareChunker(ChunkingConfig(chunk_size=180, chunk_overlap=15))
    chunks = chunker.chunk(text, source=_source(), content_hash="h")

    assert any(code_block in c.text for c in chunks)
    assert any(image_block in c.text for c in chunks)
    assert all(len(c.text) <= 180 for c in chunks)


@pytest.mark.parametrize(
    ("block", "forbidden_fragment"),
    [
        ("```json\n{\n  \"ok\": true\n}\n```", "```"),
        ("| A | B |\n| --- | --- |\n| 1 | two |", "| 1 | two |"),
        ("![x](i)\n> caption tail", "> caption tail"),
    ],
)
def test_structural_block_overlap_does_not_leak_into_following_prose(
    block: str, forbidden_fragment: str
) -> None:
    prose = (
        "Following prose should start cleanly after the structural block. "
        "Additional words make this paragraph exceed the chunk budget."
    )
    text = f"{block}\n\n{prose}"
    chunks = HeadingAwareChunker(
        ChunkingConfig(chunk_size=60, chunk_overlap=15), include_heading_context=False
    ).chunk(text, source=_source(), content_hash="h")

    assert len(chunks) >= 2
    assert block in chunks[0].text
    prose_chunks = chunks[1:]
    assert prose_chunks[0].text.startswith("Following prose")
    assert all(forbidden_fragment not in chunk.text for chunk in prose_chunks)
    assert all(len(chunk.text) <= 60 for chunk in chunks)
    assert all(0 <= chunk.char_start < chunk.char_end <= len(text) for chunk in chunks)


@pytest.mark.parametrize(
    ("block", "forbidden_fragment"),
    [
        ("```python\nprint(123456)\n```", "```"),
        ("| A | B |\n|---|---|\n|1|two|", "|1|two|"),
    ],
)
def test_compound_structural_and_short_text_overlap_starts_after_structure(
    block: str, forbidden_fragment: str
) -> None:
    text = f"{block}\n\nShort.\n\nNext paragraph that is long enough to force a second chunk here."
    chunks = HeadingAwareChunker(
        ChunkingConfig(chunk_size=50, chunk_overlap=25), include_heading_context=False
    ).chunk(text, source=_source(), content_hash="h")

    assert len(chunks) >= 2
    assert "Short." in chunks[0].text
    assert chunks[1].text.startswith("Short.")
    assert all(forbidden_fragment not in chunk.text for chunk in chunks[1:])
    assert all(len(chunk.text) <= 50 for chunk in chunks)
    assert all(0 <= chunk.char_start < chunk.char_end <= len(text) for chunk in chunks)


def test_image_caption_overlap_does_not_start_mid_word() -> None:
    text = "Intro text sentence.\n\n![x](i)\n> cap"
    chunks = HeadingAwareChunker(
        ChunkingConfig(chunk_size=30, chunk_overlap=6), include_heading_context=False
    ).chunk(text, source=_source(), content_hash="h")

    assert all("tence.\n\n![x](i)\n> cap" not in chunk.text for chunk in chunks)
    assert [chunk.text for chunk in chunks] == ["Intro text sentence.", "![x](i)\n> cap"]


def test_oversized_block_splits_by_lines_en_ar_sentences_words_and_chars() -> None:
    # English + Arabic sentence boundaries (.!? and ؟؛) without destroying decimals
    en_ar = (
        "Order total is AED 25.50 today. Have you checked tracking؟ "
        "Please wait؛ carrier updates take time! Next question?"
    )
    text = f"# FAQ\n\n{en_ar}"
    chunker = HeadingAwareChunker(ChunkingConfig(chunk_size=75, chunk_overlap=10))
    chunks = chunker.chunk(text, source=_source(), content_hash="h")
    assert len(chunks) >= 2
    assert all(len(c.text) <= 75 for c in chunks)
    assert any("AED 25.50 today." in c.text for c in chunks)
    assert any("تحديث" not in c.text and "tracking؟" in c.text for c in chunks)

    # Unspaced long token forces hard character splitting without infinite loop
    long_doc = f"# Code\n\n{'X' * 120}"
    hard_chunks = HeadingAwareChunker(ChunkingConfig(chunk_size=40, chunk_overlap=8)).chunk(
        long_doc, source=_source(), content_hash="h"
    )
    assert len(hard_chunks) >= 3
    assert all(len(c.text) <= 40 for c in hard_chunks)
    assert all(0 <= c.char_start < c.char_end <= len(long_doc) for c in hard_chunks)


def test_within_section_overlap_only_and_never_crosses_headings() -> None:
    body_a = "Alpha one two three four five six seven eight nine ten eleven twelve."
    body_b = "Beta short text."
    text = f"# Section A\n\n{body_a}\n\n# Section B\n\n{body_b}"
    chunker = HeadingAwareChunker(ChunkingConfig(chunk_size=60, chunk_overlap=15))
    chunks = chunker.chunk(text, source=_source(), content_hash="h")

    sec_a_chunks = [c for c in chunks if c.heading == "Section A"]
    sec_b_chunks = [c for c in chunks if c.heading == "Section B"]
    assert len(sec_a_chunks) >= 2
    assert len(sec_b_chunks) == 1

    # Sub-chunks within Section A overlap
    body_0 = sec_a_chunks[0].text.split("\n\n", 1)[1]
    body_1 = sec_a_chunks[1].text.split("\n\n", 1)[1]
    overlap_words = set(body_0.split()) & set(body_1.split())
    assert overlap_words

    # Section B never contains text from Section A
    assert "Alpha" not in sec_b_chunks[0].text
    assert "twelve" not in sec_b_chunks[0].text


def test_prefix_budget_capping_drops_ancestors_then_truncates_leaf_preserving_metadata() -> None:
    text = (
        "# Very Long Ancestor Policy Document Title\n"
        "## Very Long Child Section Heading Name For Testing\n\n"
        "Body content that must still have room inside the chunk."
    )
    # 1) Drops ancestor H1 when H1+H2 exceeds chunk_size // 2, keeps full metadata
    chunker_drop = HeadingAwareChunker(ChunkingConfig(chunk_size=120, chunk_overlap=10))
    dropped = chunker_drop.chunk(text, source=_source(), content_hash="h")
    assert dropped
    assert dropped[0].heading == "Very Long Child Section Heading Name For Testing"
    assert dropped[0].heading_path == (
        "Very Long Ancestor Policy Document Title",
        "Very Long Child Section Heading Name For Testing",
    )
    assert "# Very Long Ancestor" not in dropped[0].text
    assert dropped[0].text.startswith("## Very Long Child Section Heading Name For Testing\n\n")
    assert all(len(c.text) <= 120 for c in dropped)

    # 2) Truncates leaf with "..." when even single leaf exceeds chunk_size // 2
    chunker_trunc = HeadingAwareChunker(ChunkingConfig(chunk_size=60, chunk_overlap=5))
    truncated = chunker_trunc.chunk(text, source=_source(), content_hash="h")
    assert truncated
    assert truncated[0].heading == "Very Long Child Section Heading Name For Testing"
    assert truncated[0].heading_path == (
        "Very Long Ancestor Policy Document Title",
        "Very Long Child Section Heading Name For Testing",
    )
    prefix_line = truncated[0].text.split("\n\n", 1)[0]
    assert prefix_line.startswith("## ")
    assert prefix_line.endswith("...")
    assert len(prefix_line) + 2 <= 30
    assert all(len(c.text) <= 60 for c in truncated)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (1, 0),
        (2, 1),
        (5, 4),
        (10, 9),
        (16, 15),
    ],
)
def test_adversarial_tiny_chunk_size_and_high_overlap_make_strict_progress(
    chunk_size: int, chunk_overlap: int
) -> None:
    text = "# Long Heading Title\n## Subheading\n\nFirst line here.\nSecond line here!"
    chunker = HeadingAwareChunker(
        ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    )
    chunks = chunker.chunk(text, source=_source(), content_hash="h")
    assert chunks
    for idx, chunk in enumerate(chunks):
        assert len(chunk.text) <= chunk_size
        assert 0 <= chunk.char_start < chunk.char_end <= len(text)
        assert chunk.chunk_index == idx
        assert chunk.total_chunks == len(chunks)
        if idx > 0:
            assert (chunk.char_start, chunk.char_end) > (
                chunks[idx - 1].char_start,
                chunks[idx - 1].char_end,
            )


def test_chunk_ids_are_deterministic_and_isolated_by_scope_and_config() -> None:
    text = "# Policy\n## Fees\n\nStandard delivery is AED 25."
    base_chunker = HeadingAwareChunker()
    base = base_chunker.chunk(text, source=_source(), content_hash="hash-1")
    again = base_chunker.chunk(text, source=_source(), content_hash="hash-1")
    assert [c.id for c in base] == [c.id for c in again]
    assert all(c.id.startswith("chk_") and len(c.id) == 36 for c in base)

    variants = [
        HeadingAwareChunker().chunk(
            text, source=_source(workspace_id="ws-2"), content_hash="hash-1"
        ),
        HeadingAwareChunker().chunk(
            text, source=_source(agent_id="agent-2"), content_hash="hash-1"
        ),
        HeadingAwareChunker().chunk(
            text, source=_source(source_id="src-2"), content_hash="hash-1"
        ),
        HeadingAwareChunker().chunk(
            text, source=_source(), content_hash="hash-2"
        ),
        HeadingAwareChunker(ChunkingConfig(chunk_size=500, chunk_overlap=100)).chunk(
            text, source=_source(), content_hash="hash-1"
        ),
        HeadingAwareChunker(include_heading_context=False).chunk(
            text, source=_source(), content_hash="hash-1"
        ),
        HeadingAwareChunker().chunk(
            "# Other\n## Fees\n\nStandard delivery is AED 25.",
            source=_source(),
            content_hash="hash-1",
        ),
    ]
    base_ids = {c.id for c in base}
    for other in variants:
        assert base_ids.isdisjoint(c.id for c in other)


def test_oversized_table_fallbacks_when_header_large_or_row_exceeds_budget() -> None:
    # Header exceeds body_budget // 2 -> continuation chunks emit rows without broken loop
    wide_table = (
        "| Column Header One | Column Header Two |\n"
        "| ----------------- | ----------------- |\n"
        "| alpha             | beta              |\n"
        "| gamma             | delta             |"
    )
    chunks = HeadingAwareChunker(ChunkingConfig(chunk_size=130, chunk_overlap=10)).chunk(
        wide_table, source=_source(), content_hash="h"
    )
    assert len(chunks) >= 2
    assert all(len(c.text) <= 130 for c in chunks)
    assert "alpha" in chunks[0].text
    assert "gamma" in "\n".join(c.text for c in chunks)
    # Continuation chunk did NOT repeat the 83-char header since 83 > 130 // 2
    assert "Column Header One" not in chunks[1].text

    # Single row exceeds body_budget -> falls back to line/word/char splitting safely
    giant_row_table = (
        "| A | B |\n"
        "| - | - |\n"
        f"| {'word ' * 25}| ok |"
    )
    row_chunks = HeadingAwareChunker(ChunkingConfig(chunk_size=70, chunk_overlap=10)).chunk(
        giant_row_table, source=_source(), content_hash="h"
    )
    assert len(row_chunks) >= 2
    assert all(len(c.text) <= 70 for c in row_chunks)


@pytest.mark.parametrize("chunk_size", [40, 32])
def test_oversized_table_row_slices_all_repeat_headers_within_budget(chunk_size: int) -> None:
    table = "|A|B|\n|---|---|\n|1|abcdefghijklmnopqrstuvwxyzabcdef|"
    chunks = HeadingAwareChunker(
        ChunkingConfig(chunk_size=chunk_size, chunk_overlap=6), include_heading_context=False
    ).chunk(table, source=_source(), content_hash="h")

    header = "|A|B|\n|---|---|\n"
    assert len(chunks) == (2 if chunk_size == 40 else 3)
    assert all(chunk.text.startswith(header) for chunk in chunks)
    assert all(len(chunk.text) <= chunk_size for chunk in chunks)
    assert all(0 <= chunk.char_start < chunk.char_end <= len(table) for chunk in chunks)
    assert all(chunk.text != header.rstrip() for chunk in chunks)


def test_oversized_first_table_row_keeps_repeated_header_before_later_rows() -> None:
    table = (
        "|A|B|\n|---|---|\n"
        "|1|abcdefghijklmnopqrstuvwxyzabcdef|\n"
        "|2|later row|"
    )
    chunks = HeadingAwareChunker(
        ChunkingConfig(chunk_size=40, chunk_overlap=6), include_heading_context=False
    ).chunk(table, source=_source(), content_hash="h")

    header = "|A|B|\n|---|---|\n"
    assert all(chunk.text.startswith(header) for chunk in chunks)
    assert all(len(chunk.text) <= 40 for chunk in chunks)
    assert any("|2|later row|" in chunk.text for chunk in chunks)
    assert all(chunk.text[len(header) :].strip() for chunk in chunks)
    assert all(0 <= chunk.char_start < chunk.char_end <= len(table) for chunk in chunks)


@pytest.mark.parametrize("chunk_size", [1, 5, 10, 20])
def test_tiny_oversized_table_fallback_makes_bounded_forward_progress(chunk_size: int) -> None:
    table = "|A|B|\n|---|---|\n|1|abcdefghijklmnopqrstuvwxyzabcdef|"
    chunks = HeadingAwareChunker(
        ChunkingConfig(chunk_size=chunk_size, chunk_overlap=min(6, chunk_size - 1)),
        include_heading_context=False,
    ).chunk(table, source=_source(), content_hash="h")

    assert chunks
    for idx, chunk in enumerate(chunks):
        assert len(chunk.text) <= chunk_size
        assert 0 <= chunk.char_start < chunk.char_end <= len(table)
        if idx:
            assert (chunk.char_start, chunk.char_end) > (
                chunks[idx - 1].char_start,
                chunks[idx - 1].char_end,
            )


def test_oversized_code_image_and_heading_only_split_within_budget() -> None:
    long_code = "```python\n" + "\n".join(f"line_{i} = {i}" for i in range(25)) + "\n```"
    code_chunks = HeadingAwareChunker(ChunkingConfig(chunk_size=120, chunk_overlap=15)).chunk(
        f"# Code\n\n{long_code}", source=_source(), content_hash="h"
    )
    assert len(code_chunks) >= 2
    assert all(len(c.text) <= 120 for c in code_chunks)

    long_img = (
        "![Image p1_img1](local://ws/src/p1_img1.png)\n"
        + "\n".join(f"> Description sentence number {i} with detail." for i in range(6))
    )
    img_chunks = HeadingAwareChunker(ChunkingConfig(chunk_size=130, chunk_overlap=15)).chunk(
        f"# Visual\n\n{long_img}", source=_source(), content_hash="h"
    )
    assert len(img_chunks) >= 2
    assert all(len(c.text) <= 130 for c in img_chunks)

    long_heading = "# " + "Policy " * 15
    heading_chunks = HeadingAwareChunker(ChunkingConfig(chunk_size=45, chunk_overlap=5)).chunk(
        long_heading.strip(), source=_source(), content_hash="h"
    )
    assert len(heading_chunks) >= 2
    assert all(len(c.text) <= 45 for c in heading_chunks)
    assert all(c.heading == " ".join(["Policy"] * 15) for c in heading_chunks)
