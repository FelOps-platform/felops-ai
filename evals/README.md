# Retrieval eval harness (Task 2.9)

Offline-friendly harness that measures the dense retrieval stack
(`IngestionPipeline` → `FixedSizeChunker(1000, 100)` → `BGE-M3` embeddings →
Qdrant → `DenseRetriever`) on the bilingual 20-question seed
(`fixtures/qa/qa_seed.jsonl`) and the 5 EN + 5 AR documents in
`fixtures/kb/manifest.json`. It produces `Recall@{1,3,5}` and `MRR` at both the
document and section level, and compares a run against a saved baseline.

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

# Capture the committed baseline (live Qdrant only)
EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 \
  uv run python -m evals.retrieval \
  --save-baseline evals/baselines/retrieval_dense_v0.json

# Compare a candidate run against the baseline and gate on regressions
EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 \
  uv run python -m evals.retrieval \
  --compare evals/baselines/retrieval_dense_v0.json --fail-on-regression
```

The first live run may wait for the ~2.27 GB BGE-M3 weights to download into
TEI; `GET /health` reports readiness.

Every live run uses a unique `felops_eval_<hex>` collection and deletes only
that collection in `finally:`; `felops_knowledge` and any other collection are
never touched. `--in-memory-qdrant` runs against an in-process Qdrant instead
and cannot be combined with `--save-baseline`.

Useful flags: `--k 1 3 5`, `--output PATH`, `--compare PATH`, `--tolerance
FLOAT`, `--fail-on-regression`, `--json`.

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

## Downstream upgrade seams

- **3.12** — heading-aware chunking: reports section hits from
  `chunk.metadata["heading"]` without changing the harness.
- **4.9** — Arabic normalization: compare against the `ar_variants` roll-up.
- **5.1** — hybrid BM25 + RRF: pass a different `retriever_factory`.
- **8.1** — reranker: same seam, compare with `--fail-on-regression`.
- **8.4 / 8.7** — full eval suites and the CI regression gate build on
  `run_suite`, `compare`, and the committed baseline.
