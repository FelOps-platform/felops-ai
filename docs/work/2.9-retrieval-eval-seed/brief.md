# Feature brief: Retrieval eval seed (Task 2.9)

- **Status:** Done ([#160](https://github.com/FelOps-platform/felops-ai/pull/160))
- **Created:** 2026-12-11 · **Plan:** [plan.md](plan.md) · **Issue:** [#31](https://github.com/FelOps-platform/felops-ai/issues/31)

## Context & goal

Today the dense retrieval stack (`IngestionPipeline` → `FixedSizeChunker` → `TeiEmbeddingModel` / `QdrantVectorStore` → `DenseRetriever`) has offline lexical recall smoke coverage on 5 English Q&A items (Task `1.4`), but no measured semantic baseline against real `BAAI/bge-m3` embeddings on the full 20-item bilingual seed set (`fixtures/qa/qa_seed.jsonl` paired with the 5 EN + 5 AR `.txt` docs in `fixtures/kb/manifest.json`, created in Task `0.10`).

Businesses on FelOps typically maintain their knowledge base in a single language (English or Arabic) while customers ask questions in either language (including noisy Arabic with diacritics or letter variants). Task `2.9` adds the retrieval evaluation seed harness under `evals/`, evaluates all English, canonical Arabic, and noisy Arabic variant queries separately against an English-only workspace namespace and an Arabic-only workspace namespace, and commits the live `BAAI/bge-m3` + Qdrant baseline report so Tasks `3.12` (heading-aware chunking), `4.9` (Arabic normalization), `5.1` (hybrid BM25 + RRF), `8.1` (reranker), and `8.4` (full retrieval suite) can measure gains and detect regressions apples-to-apples.

- **Product constraints:**
  - **Separate language-corpus evaluation:** Evaluate both English and Arabic queries (plus `ar_variants`) once on an English-only workspace namespace (5 EN docs) and once on an Arabic-only workspace namespace (5 AR docs), reflecting single-language tenant KBs serving bilingual users.
  - **Honest P2 production pipeline baseline:** Run through the real `IngestionPipeline`, default `FixedSizeChunker(chunk_size=1000, chunk_overlap=100)`, `DenseRetriever`, `TeiEmbeddingModel` (`BAAI/bge-m3`), and `QdrantVectorStore` with no eval-only chunking or query preprocessing shortcuts.
  - **Zero impact on runtime data or CI speed:** Live runs isolate all vectors in a uniquely named temporary Qdrant collection deleted on exit (never touching `felops_knowledge` or other collections), and CI remains offline and deterministic.

## Non-goals

- **LLM generation and answer-quality scoring:** Ragas groundedness, faithfulness, and answer accuracy belong to Task `8.4` (`answer` fields in `qa_seed.jsonl` are not scored here).
- **Extended eval metrics and Langfuse sync:** nDCG, tool-call/trajectory evals, and Langfuse dataset management belong to Tasks `8.4`, `8.5`, `8.6`, and `8.11`.
- **Blocking PR CI on live TEI/Qdrant retrieval scores:** CI does not run TEI or Qdrant in P2; live regression gates in CI belong to Task `8.7`.
- **Retrieval or ingestion algorithm changes:** Heading-aware chunking, Arabic normalization, hybrid BM25 + RRF, and reranking belong to Tasks `3.12`, `4.9`, `5.1`, and `8.1`.
- **Non-manifest parser fixtures and dataset expansion:** Evaluating `.pdf`/`.docx`/`.html` samples or expanding beyond the 20 Q&A seed belongs to Task `8.11`.

## User flows

1. **Capture the live retrieval baseline:** An engineer starts the local stack (`make up`), runs `uv run python -m evals.retrieval --save-baseline evals/baselines/retrieval_dense_v0.json`, reviews the printed summary table of doc-level and section-level `Recall@{1,3,5}` and `MRR` across all corpus/query slices, and commits the versioned JSON baseline artifact.
2. **Compare a candidate change against the saved baseline:** After a chunking, normalization, or retrieval change (`3.12`, `4.9`, `5.1`, `8.1`), an engineer runs `uv run python -m evals.retrieval --compare evals/baselines/retrieval_dense_v0.json` to inspect per-slice deltas and flag regressions beyond the configured tolerance.
3. **Verify harness integrity offline in CI:** Running `uv run pytest -m "not live"` validates dataset/manifest integrity, metric math, section-overlap matching, dual-namespace isolation, `compare()`, committed baseline schema validity, and an offline smoke run without TEI, Qdrant, or network access.

## Acceptance criteria

- [x] **AC-1 (Seed dataset & corpus integrity):** Loading `fixtures/kb/manifest.json` and `fixtures/qa/qa_seed.jsonl` ingests only the 5 EN + 5 AR manifest `.txt` docs (excluding non-manifest parser samples), validates 1:1 positional parity of `## ` headings between each EN and AR pair, resolves every Q&A row's `doc_id` and mirrored EN/AR gold section spans, and fails fast with a descriptive error on any missing file, unmatched heading, duplicate ID, or blank query.
- [x] **AC-2 (Dual-namespace ingestion & isolation):** The harness ingests the 5 EN docs into an English-only workspace namespace and the 5 AR docs into an Arabic-only workspace namespace through the production `IngestionPipeline` and default `FixedSizeChunker(1000, 100)` (requiring every source to finish `READY`), executes queries through `RetrievalStrategy.retrieve` (`DenseRetriever`), and asserts zero cross-namespace leakage (every returned chunk's `source_id` and `chunk_id` belong exclusively to the queried corpus namespace).
- [x] **AC-3 (Document-level & section-level Recall@k and MRR across all slices):** For configurable `ks` (default `(1, 3, 5)`), the harness computes exact document-level (`source_id == gold_doc_id`) and section-level (`chunk.metadata["heading"]` match when present for Task `3.12+`, falling back to normalized character-span match against the gold section body with `body_coverage >= 0.50` or `chunk_purity >= 0.50` so small overlap tails do not false-match) `Recall@1`, `Recall@3`, `Recall@5`, and `MRR@max(k)` across all 6 atomic slices (`en_on_en` [20], `ar_on_en` [20], `ar_on_ar` [20], `en_on_ar` [20], `ar_variants_on_ar` [12], `ar_variants_on_en` [12]) and 6 roll-ups (`same_language` [40], `cross_lingual` [40], `corpus_en` [40], `corpus_ar` [40], `overall` [80 canonical], and `ar_variants` [24 kept separate from canonical `overall`]).
- [x] **AC-4 (Live CLI, safe collection cleanup & committed BGE-M3 baseline):** Running `uv run python -m evals.retrieval` against live TEI (`BAAI/bge-m3`) and Qdrant (`EMBEDDING__URL` + `VECTOR__URL`) uses a uniquely named ephemeral collection (`felops_eval_<hex>`), always deletes only that collection in cleanup without touching `felops_knowledge` or other collections, fails fast with an actionable error when TEI or Qdrant is unset/unreachable (never silently substituting fake embeddings), writes a UTF-8 JSON report with full provenance (`schema_version`, `suite`, `generated_at`, `git_sha`, `embedding_model_id`, `embedding_dim`, `vector_store_mode`, `retriever`, `chunker`, `chunk_size`, `chunk_overlap`, `corpus_stats`, `ks`, `slices`, and per-query top-k results), and saves/commits the real live baseline at `evals/baselines/retrieval_dense_v0.json`.
- [x] **AC-5 (Baseline comparison & regression flagging):** `compare(baseline, candidate, tolerance=0.0)` and CLI `--compare <path>` compute signed per-slice deltas (`candidate - baseline`) for doc-level and section-level `Recall@k` and `MRR`, warn on mismatched `ks` or dataset counts, flag regressions exceeding `tolerance`, and exit non-zero when `--fail-on-regression` is set and any regression is detected.
- [x] **AC-6 (Offline CI coverage, live test hook & layer boundaries):** `uv run pytest -m "not live"` covers dataset validation, metric formulas, section-matching edge cases, dual-namespace isolation, `compare()`, CLI error/cleanup paths, offline end-to-end smoke execution (in-memory `QdrantVectorStore` + deterministic embeddings), and schema/provenance validation of the committed `evals/baselines/retrieval_dense_v0.json`; an opt-in live test (`tests/integration/test_retrieval_eval_live.py`) skips cleanly when `EMBEDDING__URL`/`VECTOR__URL` are unset; all eval code lives under top-level `evals/` with zero new runtime dependencies, untouched `uv.lock`, and intact `import-linter` contracts.

## References

- [Execution Plan — Task 2.9](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [AI System Design & Architecture §3, §4 & §5](../../new_version/ai_system_design_and_architecture.md)
- [Fixtures conventions (Task 0.10)](../../../fixtures/README.md)
- [Offline recall check (Task 1.4)](../../../tests/unit/services/retrieval/test_recall.py)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)

## Open decisions

None.
