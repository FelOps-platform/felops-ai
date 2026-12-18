# Retrieval eval harness (Task 2.9)

Offline-friendly harness that measures the dense retrieval stack
(`IngestionPipeline` → configured `Chunker` (default `HeadingAwareChunker(1000, 100)`,
`heading-v1`) → `BGE-M3` embeddings → Qdrant → `DenseRetriever`) on the
bilingual 20-question seed (`fixtures/qa/qa_seed.jsonl`) and the 5 EN + 5 AR
documents in `fixtures/kb/manifest.json`. It produces `Recall@{1,3,5}` and
`MRR` at both the document and section level, and compares a run against a
saved baseline.

The CLI and `run_live_eval` resolve the chunker from
`Settings.ingestion.chunking` (`strategy`, `chunk_size`, `chunk_overlap`, and
`include_heading_context`), so `INGESTION__CHUNKING__*` overrides match
production. `--chunker heading|fixed` overrides only the strategy while keeping
the configured size, overlap, and context flag. `EvalProvenance` records
`include_heading_context` and `chunker_identity` so reports make those settings
auditable; the pure `run_retrieval_eval(...)` helper still defaults to
`HeadingAwareChunker()` when no `chunker` is injected.

## Dual-namespace layout

The five English documents are ingested into workspace `eval-seed-en` and the
five Arabic documents into `eval-seed-ar` (prefix configurable through
`RetrievalEvalConfig.workspace_prefix`). Both namespaces live in one ephemeral
Qdrant collection, but every query is scoped to exactly one workspace. This
models customers asking in either language and keeps the two corpora strictly
isolated: the runner fails with `RuntimeError` if a retrieved chunk's
`source_id` or `chunk_id` does not belong to the queried namespace.

Document-level relevance is `chunk.source_id == gold_doc_id`. Section-level
relevance first honours `chunk.metadata["heading"]` (for the heading-aware
chunker in Task 3.12) and otherwise matches the chunk's exact character span
against the gold section body: a chunk is a hit when it covers at least 50% of
the section body **or** is at least 50% inside it. The threshold is
`RetrievalEvalConfig.section_overlap_threshold` (default `0.50`).

## Slices

Six atomic slices:

| Slice | Corpus | Query language | Queries |
| --- | --- | --- | --- |
| `en_on_en` | EN | English | 20 |
| `ar_on_en` | EN | canonical Arabic | 20 |
| `ar_variants_on_en` | EN | noisy Arabic variants | 12 |
| `ar_on_ar` | AR | canonical Arabic | 20 |
| `en_on_ar` | AR | English | 20 |
| `ar_variants_on_ar` | AR | noisy Arabic variants | 12 |

Six roll-ups: `same_language` (EN↔EN + AR↔AR, 40), `cross_lingual`
(AR→EN + EN→AR, 40), `corpus_en` (40), `corpus_ar` (40), `overall` (canonical
80, excluding variants), and `ar_variants` (24, kept separate so noisy Arabic
normalisation work in Task 4.9 has an exact pre-change baseline).

## Commands

```sh
make up   # start TEI (BGE-M3, port 8081) and Qdrant (port 6333)

# Run and print the summary table
EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 \
  uv run python -m evals.retrieval

# Capture the committed P2 fixed-v0 baseline (live Qdrant only)
EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 \
  uv run python -m evals.retrieval --chunker fixed \
  --save-baseline evals/baselines/retrieval_dense_v0.json

# Capture the committed Task 3.12 heading-v1 baseline (live Qdrant only)
EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 \
  uv run python -m evals.retrieval \
  --compare evals/baselines/retrieval_dense_v0.json \
  --save-baseline evals/baselines/retrieval_heading_v1.json

# Compare a candidate run against the heading-v1 baseline and gate on regressions
EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 \
  uv run python -m evals.retrieval \
  --compare evals/baselines/retrieval_heading_v1.json --fail-on-regression
```

The first live run may wait for the ~2.27 GB BGE-M3 weights to download into
TEI; `GET /health` reports readiness.

Every live run confirms its `felops_eval_<hex>` collection is exclusively owned
before use, then deletes only that collection in `finally:`; `felops_knowledge`
and any other collection are never touched. `--in-memory-qdrant` runs against an
in-process Qdrant instead and cannot be combined with `--save-baseline`. It
skips only the Qdrant probe: the TEI `/health` probe still runs, respecting
`Settings.embedding.timeout`.

Useful flags: `--k 1 3 5`, `--chunker heading|fixed`, `--output PATH`,
`--compare PATH`, `--tolerance FLOAT`, `--fail-on-regression`, `--json`.

The committed `evals/baselines/retrieval_dense_v0.json` is the P2 `fixed-v0`
baseline captured with `FixedSizeChunker(1000, 100)`, and
`evals/baselines/retrieval_heading_v1.json` is the Task 3.12 `heading-v1`
baseline captured with `HeadingAwareChunker(1000, 100)` against live TEI
(`BAAI/bge-m3`) and Qdrant on a clean committed tree.

## Python API and custom adapters

`evals.run_suite(name, cfg)` and `evals.compare(baseline, candidate)` expose the
harness as a library, and `run_retrieval_eval(...)` accepts a `chunker`, a
`retriever_factory`, and a `vector_store_mode` label so downstream tasks can
swap those seams without touching the runner. When injecting a custom vector
store, note that `QdrantVectorStore` creates its collection lazily inside
`upsert()`; there is no public `ensure_collection` method to call beforehand.

## Tests

Offline, deterministic coverage runs in CI:

```sh
uv run pytest -m "not live" tests/unit/evals
uv run pytest -m "not live"
```

It covers dataset/manifest validation, metric math, dual-namespace isolation,
an end-to-end in-memory `QdrantVectorStore` run with deterministic Unicode
embeddings, `compare()` deltas/warnings/regressions, and CLI fail-fast and
collection-cleanup paths.

The live test is opt-in and skips unless both URLs are set:

```sh
EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 \
  uv run pytest tests/integration/test_retrieval_eval_live.py
```

`tests/integration/test_retrieval_eval_live.py` gates itself with
`pytest.mark.skipif` on `EMBEDDING__URL` and `VECTOR__URL`, matching
`test_tei_embedding_live.py` and `test_qdrant_vector_store_live.py`. It is not
marked `@pytest.mark.live`, so the default offline suite skips it cleanly when
the live stack is absent.

## Downstream upgrade seams

- **3.12** — heading-aware chunking ([PR #169](https://github.com/FelOps-platform/felops-ai/pull/169),
  in review): `HeadingAwareChunker` (`heading-v1`) is selected from
  `Settings.ingestion.chunking` (`--chunker fixed` keeps `FixedSizeChunker`
  selectable while preserving configured bounds), `IngestionPipeline` +
  `DenseRetriever` forward `heading` and `heading_path` end to end,
  `EvalProvenance` records `include_heading_context` and `chunker_identity`,
  `evals/retrieval/metrics.py` honours `chunk.metadata["heading"]`, and
  `evals/baselines/retrieval_heading_v1.json` records the live `BAAI/bge-m3`
  + Qdrant baseline.
- **4.9** — Arabic normalization: compare against the `ar_variants` roll-up, and
  normalize heading text before comparison alongside query and document text.
- **5.1** — hybrid BM25 + RRF: pass a different `retriever_factory`.
- **8.1** — reranker: same seam, compare with `--fail-on-regression`.
- **8.4 / 8.7** — full eval suites and the CI regression gate build on
  `run_suite`, `compare`, and the committed baseline.
