# Feature brief: Context-enriched heading-aware chunking (Task 3.12)

- **Status:** In Review ([#169](https://github.com/FelOps-platform/felops-ai/pull/169)) — offline, live TEI/Qdrant/Postgres, and fresh-eyes review verified; Phase 1 findings fixed, Phase 2 baseline refresh pending
- **Created:** 2026-12-17 · **Updated:** 2026-12-18 · **Plan:** [plan.md](plan.md) · **Issue:** [#43](https://github.com/FelOps-platform/felops-ai/issues/43)

## Context & goal

Before Task 3.12, the ingestion pipeline splits every normalized source with `FixedSizeChunker(1000, 100)`, cutting mid-section and mid-paragraph without recording heading metadata. Long documents lose their section hierarchy in downstream chunks, and compact multilingual policies straddle multiple sections inside a single chunk, capping section-level retrieval accuracy (`Recall@1` `0.812` overall and `0.708` on `ar_variants` in `retrieval_dense_v0.json`).

Task 3.12 introduces a structure- and heading-aware chunker (`HeadingAwareChunker`, `heading-v1`) as the default ingestion chunker behind the `Chunker` port. Each chunk stays within one section boundary, carries both its leaf heading (`heading`) and full ancestor hierarchy (`heading_path`) in metadata, and prepends its active Markdown heading lines directly to the chunk text without duplicating heading lines inside the body. This improves semantic embedding quality for dense retrieval and gives the LLM reasoner clear section context on every retrieved chunk, while keeping `FixedSizeChunker` selectable by config.

- **Product constraints:**
  - **Context-enriched chunk text without body duplication:** Every chunk under one or more headings prepends the active ancestor-to-leaf Markdown heading lines (e.g., `# Shipping & Delivery Policy\n## Delivery areas and times\n\n<body>`), while raw heading lines are stripped from the body itself so headings appear once at the top of each chunk and repeat consistently on every split sub-chunk of a long section.
  - **Document headings only:** Raw source names or filenames (e.g., `shipping-delivery.ar.txt`) are never injected into chunk text. Documents or preambles with no headings carry no heading prefix and omit heading metadata.
  - **Bilingual EN & AR fidelity:** Heading extraction, prefix formatting, and splitting work losslessly across English (LTR) and Arabic (RTL) Unicode text without altering diacritics or letter forms (Arabic normalization belongs to Task 4.9).
  - **No shared wire-contract changes:** `message.final` citations (`{chunk_id, source_id, source_name}`), HTTP endpoints, and `docs/new_version/ai-service-contract.md` remain unchanged.
  - **Safe upgrade & dedupe invalidation:** Switching from `fixed-v0` to `heading-v1` (or changing chunking settings) changes the indexing fingerprint so re-submitted sources re-index cleanly instead of reusing stale fixed-size vectors.

## Non-goals

- **Arabic text normalization (diacritics, alef/yā variants):** Owned by Task 4.9.
- **Per-source-type chunking strategies:** Owned by Task 8.3; Task 3.12 applies one uniform Markdown heading-aware chunker across all five source types (`text`, `txt`, `pdf`, `docx`, `url`), leveraging the Markdown already emitted by the PDF, DOCX, and URL parsers.
- **Hybrid BM25 / sparse vectors and reranking:** Owned by Tasks 5.1 and 8.1.
- **Changing `message.final` citation payload shape or Backend contracts:** Out of scope.
- **Cross-heading chunk merging or LLM-generated contextual summaries:** Chunks never merge across different headings, and enrichment uses deterministic document headings with zero LLM calls.

## User flows

1. **Ingest a structured document (TXT/TEXT/PDF/DOCX/URL):** The Backend submits a source; the pipeline fetches and normalizes Markdown, `HeadingAwareChunker` splits by heading sections, prepends active `#`–`######` heading context to each chunk (stripping raw headings from the body), records `heading` and `heading_path` in Qdrant payload, and embeds the context-enriched chunk text.
2. **Retrieve and answer a customer question:** `DenseRetriever` searches Qdrant scoped to `(workspace_id, agent_id)` and returns `RetrievedChunk` entries carrying the context-enriched `content` plus `heading` and `heading_path` in `metadata`, giving both vector similarity and the reasoner unambiguous section context.
3. **Switch chunker or parameters by config:** Operators can select `ingestion.chunking.strategy` (`heading` or `fixed`) and tune `chunk_size`, `chunk_overlap`, and `include_heading_context` via YAML or `INGESTION__CHUNKING__*` environment overrides; re-ingesting an existing source automatically invalidates Task 3.11's index fingerprint and replaces its vectors.
4. **Evaluate retrieval quality:** Developers run `python -m evals.retrieval --compare evals/baselines/retrieval_dense_v0.json` against live TEI and Qdrant. The CLI resolves its chunker from `Settings.ingestion.chunking` (`--chunker heading|fixed` overrides only the strategy), and `EvalProvenance` records `include_heading_context` plus `chunker_identity` so chunking settings are auditable in the committed `retrieval_heading_v1.json` baseline.

## Acceptance criteria

- [x] **AC-1 (Heading-aware sectioning & hierarchy):** `HeadingAwareChunker` parses CommonMark ATX headings (`#` through `######`, up to 3 leading spaces, stripping optional closing `#` sequences, ignoring `#` inside fenced code blocks and `#1042`-style non-headings), tracks the nested heading stack, never merges across heading boundaries, suppresses empty parent-heading chunks while carrying parent headings into child sections, and handles heading-only documents without failing as empty.
- [x] **AC-2 (Context-enriched chunk text without body duplication):** When `include_heading_context` is enabled (default), each chunk under active headings prepends the active Markdown heading lines separated by a blank line (`# Title\n## Section\n\n<body>`) and strips the raw heading lines from `<body>` itself, repeating the exact same prefix on every sub-chunk of a split section. Documents and preambles without headings receive no prefix and never inject `source.name`.
- [x] **AC-3 (Structure-aware oversized section splitting & bounds):** Sections exceeding `chunk_size` (including the heading prefix budget) split within the section only, keeping fenced code blocks, GFM pipe tables (splitting oversized tables on row boundaries with repeated headers), and image-caption blocks intact where possible, falling back through paragraphs, lines, sentences (EN + AR), words, and characters. Overlap applies only within the same section, prefix length is capped so body text always has guaranteed room, and strict forward progress is guaranteed for every valid `ChunkingConfig`.
- [x] **AC-4 (Metadata end-to-end & workspace-scoped deterministic IDs):** `TextChunk` exposes `heading` (leaf heading, plain text) and `heading_path` (ancestor-to-leaf tuple), `IngestionPipeline` stores both in Qdrant payloads (omitting them when absent/empty), `DenseRetriever` forwards both in `RetrievedChunk.metadata`, `(char_start, char_end)` stay valid normalized-source spans, and chunk IDs are deterministic and isolated by `(workspace_id, agent_id, source_id, content_hash, chunker_identity)`.
- [x] **AC-5 (Config-driven selection & fingerprint invalidation):** `Settings.ingestion.chunking` and `config/default.yaml` default to `strategy: heading` (`chunk_size: 1000`, `chunk_overlap: 100`, `include_heading_context: true`) while keeping `strategy: fixed` selectable. `Container` wires the configured chunker, and switching strategy or chunking parameters changes `index_fingerprint` so Task 3.11 dedupe re-indexes instead of serving stale vectors.
- [x] **AC-6 (Retrieval eval harness & live baseline):** `evals/retrieval` resolves its chunker from `Settings.ingestion.chunking` (defaulting to `HeadingAwareChunker` `heading-v1`, with `--chunker heading|fixed` overriding only the strategy), preserves `evals/baselines/retrieval_dense_v0.json` untouched, records `include_heading_context` and `chunker_identity` in `EvalProvenance`, compares live `BAAI/bge-m3` + Qdrant results against `v0`, and commits a validated `evals/baselines/retrieval_heading_v1.json` captured on a clean tree.
- [x] **AC-7 (Verification & living docs):** Unit tests (chunker, domain, pipeline, retriever, settings, container, evals), parser-to-chunker integration tests (PDF, DOCX, URL, Qdrant), live TEI + Qdrant eval/ingestion runs, `ruff`, `lint-imports`, Compose config check, `check-agent-workflow.sh`, living-doc updates (`docs/project-context.md`, Design §8.5, `evals/README.md`), and a fresh-eyes review all pass.

## References

- [Execution Plan — Task 3.12](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [AI System Design & Architecture §4, §5 & §8.5](../../new_version/ai_system_design_and_architecture.md)
- [Task 2.9 retrieval eval plan](../2.9-retrieval-eval-seed/plan.md) and [evals/README.md](../../../evals/README.md)
- [Task 3.11 ingestion status & fingerprint plan](../3.11-ingestion-status/plan.md)
- [Issue #43](https://github.com/FelOps-platform/felops-ai/issues/43)

## Open decisions

None.
