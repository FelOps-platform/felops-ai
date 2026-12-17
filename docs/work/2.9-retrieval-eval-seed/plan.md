# Implementation plan: Retrieval eval seed (Task 2.9)

- **Status:** Done ([#160](https://github.com/FelOps-platform/felops-ai/pull/160))
- **Created:** 2026-12-11 · **Task:** 2.9 · **Brief:** [brief.md](brief.md) · **Issue:** [#31](https://github.com/FelOps-platform/felops-ai/issues/31)

## 1. Goal & key decisions

Build the retrieval evaluation seed harness under `evals/`, evaluate all 20 English, 20 canonical Arabic, and 12 noisy `ar_variants` queries separately against English-only and Arabic-only workspace namespaces through the production `IngestionPipeline`, `FixedSizeChunker(1000, 100)`, and `DenseRetriever` stack, and commit the live `BAAI/bge-m3` + Qdrant baseline report (`evals/baselines/retrieval_dense_v0.json`) with a `compare()` helper for downstream upgrades.

- **Owning docs:** [Design §3, §4 & §5](../../new_version/ai_system_design_and_architecture.md), [Execution Plan Task 2.9](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Fixtures README](../../../fixtures/README.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md).
- **Code blueprints:** `tests/unit/services/retrieval/test_recall.py` & `helpers.py` (Task `1.4` offline Q&A recall pattern), `tests/integration/test_ingestion_qdrant.py` (temp Qdrant collection lifecycle and `TestIngestionFullLive` health probe/skip pattern), `src/felops/services/retrieval/dense.py` and `src/felops/services/ingestion/pipeline.py` (production ports & services evaluated).
- **External assumptions:** Capturing the committed live baseline (`evals/baselines/retrieval_dense_v0.json`) in Slice 3 requires running `make up` (TEI serving `BAAI/bge-m3` on `EMBEDDING__URL` and Qdrant on `VECTOR__URL`) on a Docker-capable machine; CI and headless environments run the offline test suite only.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Package location | Top-level `evals/` (`evals/retrieval/`, `evals/baselines/`, `evals/README.md`) | Matches `docs/tree.txt`, keeps `src/felops/` and `docker/Dockerfile` eval-free, and preserves `import-linter` contracts untouched; add `"evals"` to `[tool.ruff].src`. |
| Dual-namespace corpus layout | Separate `eval-<run>-en` (5 EN docs, 12 fixed-1000 chunks) and `eval-<run>-ar` (5 AR docs, 9 fixed-1000 chunks) workspace namespaces inside one ephemeral Qdrant collection, both with `source_id = doc_id` | Models single-language tenant KBs serving bilingual EN/AR users, matches `fixtures/README.md`, tests workspace isolation natively, and measures same-language + cross-lingual retrieval cleanly. |
| Production chunker & retriever | Use `IngestionPipeline`, default `FixedSizeChunker(ChunkingConfig(chunk_size=1000, chunk_overlap=100))` (`CHUNKER_VERSION = "fixed-v0"`), and `DenseRetriever` behind `RetrievalStrategy` | Captures an honest P2 baseline matching `app/container.py` so Tasks `3.12` (heading chunking) and `5.1` (hybrid BM25 + RRF) compare apples-to-apples. |
| Section-level relevance matching | Check `chunk.metadata.get("heading")` first (Task `3.12+` forward compatibility); when absent, match `(char_start, char_end)` against the gold section body with `overlap / section_body >= 0.50` or `overlap / chunk_len >= 0.50` | Empirically verified across all 40 EN+AR gold sections (every gold section has a fixed-1000 chunk with `>= 0.68` body coverage while 4%–44% overlap tail fragments such as `qa-019` AR's 10-char overlap are rejected) and stays valid for small future sub-section chunks. |
| Slice taxonomy & denominator | 6 atomic slices (`en_on_en` [20], `ar_on_en` [20], `ar_on_ar` [20], `en_on_ar` [20], `ar_variants_on_ar` [12], `ar_variants_on_en` [12]) plus 6 roll-ups (`same_language` [40], `cross_lingual` [40], `corpus_en` [40], `corpus_ar` [40], `overall` [80 canonical], `ar_variants` [24]) | Separates same-language from cross-lingual so Task `5.1` BM25 cannot silently mask cross-lingual regressions, and keeps noisy `ar_variants` separate from canonical `overall` while giving Task `4.9` an exact pre-normalization baseline. |
| Metric cutoffs & single-pass query | Default `ks = (1, 3, 5)` (configurable), calling `retrieve(..., k=max(ks))` once per query (104 total calls) and scoring `Recall@k` on top-`k` prefixes plus `MRR@max(k)` | Avoids redundant TEI/Qdrant round-trips while keeping `Recall@1`, `Recall@3`, and `MRR` informative on the compact P2 corpus. |
| Ephemeral collection & live guard | Create `felops_eval_<uuid12>` on an owned `AsyncQdrantClient`, delete only that collection in `finally:`, and fail fast if `EMBEDDING__URL`/`VECTOR__URL` are unset or unreachable | Protects `felops_knowledge` from contamination and prevents accidentally committing a fake-embedding baseline. |
| Design §4 facade | Expose `run_suite(name, cfg)` and `compare(baseline, candidate, tolerance=0.0)` in `evals/__init__.py` | Establishes the Design §4 Evaluation Harness seam for Tasks `5.1`, `8.1`, `8.4`, and `8.7` without premature Ragas/Langfuse scaffolding. |
| Dependencies & ADR | Zero new packages (`uv.lock` untouched); no new ADR needed | Design §3/§4/§5 and Execution Plan `2.9` already settle the harness seam. |

## 2. Contracts & pre-deploy prerequisites

No HTTP endpoints, wire payloads, events, or `docs/new_version/ai-service-contract.md` changes are introduced by Task `2.9`.

### Dependencies & pre-deploy

- **New packages:** None (`uv.lock` remains untouched; reuses stdlib plus already-pinned `pydantic`, `httpx`, `qdrant-client`, `pytest`, and `pytest-asyncio`).
- **Tooling config:** Add `"evals"` to `[tool.ruff].src` in `pyproject.toml` so ruff import sorting treats `evals.*` as first-party.
- **Pre-deploy:** None (no `settings.py`, `config/default.yaml`, `.env.example`, Compose, Postgres, or Backend changes).

## 3. Technical design & invariants

### Package layout & layer isolation

- **Module structure:** Top-level `evals/` (`evals/__init__.py`, `evals/retrieval/{__init__.py, schema.py, dataset.py, metrics.py, runner.py, compare.py, cli.py, __main__.py}`, `evals/baselines/retrieval_dense_v0.json`, `evals/README.md`).
- **Import boundaries:** `evals/` imports only public `felops` ports, domain, services, adapters, and settings; it never imports from `tests/`, is excluded from `docker/Dockerfile`, and leaves all `import-linter` contracts in `pyproject.toml` intact.

### Dataset loading & section span alignment (`evals/retrieval/dataset.py`)

- **Manifest-scoped loading:** Read `fixtures/kb/manifest.json` (`documents[]`) and load only the 5 EN + 5 AR `.txt` files, excluding non-manifest PDF, DOCX, and HTML parser fixtures.
- **Offset-exact normalization:** Decode strict UTF-8 and normalize via `felops.services.ingestion.text.normalize_and_validate_text` so character offsets match `IngestionPipeline` byte-for-byte.
- **Mirrored heading alignment:** Parse ATX `## ` headings into ordered `SectionSpan(heading, heading_start, body_start, end)` entries per document and assert `len(en_sections) == len(ar_sections)` (1:1 positional parity per `fixtures/README.md`).
- **Q&A validation & case expansion:** Load `fixtures/qa/qa_seed.jsonl`; validate unique non-blank `id`, valid `doc_id`, `section` present in EN headings (resolving the mirrored AR heading by exact index), non-blank `question.en`/`question.ar`, and non-blank `ar_variants` strings; expand into 104 deterministic `EvalQueryCase` items across both corpora (`en_on_en` [20], `ar_on_en` [20], `ar_variants_on_en` [12], `ar_on_ar` [20], `en_on_ar` [20], `ar_variants_on_ar` [12]) with stable variant IDs (`{qa_id}#var-{idx}`).

### Scoring, section matching & metrics (`evals/retrieval/metrics.py`)

- **Document match:** `chunk.source_id == case.gold_doc_id` (within the queried single-language namespace, `source_id` uniquely identifies `(doc_id, corpus)`).
- **Section match:** Require document match first; if `chunk.metadata.get("heading")` is a non-blank string (Task `3.12+`), compare whitespace-normalized heading equality against the gold section heading for the queried corpus (`en` heading for `corpus="en"`, positional `ar` heading for `corpus="ar"`); otherwise look up `(char_start, char_end)` via a deterministic `chunk_id -> (char_start, char_end)` span index built from the exact `chunker.chunk(...)` output during ingestion (with `normalized_doc.find(chunk.content)` fallback for custom chunkers), compute character overlap against `[section.body_start, section.end)`, and count a hit iff `section_body_len > 0` and `(overlap / section_body_len >= threshold or overlap / chunk_len >= threshold)` (default `threshold = 0.50`).
- **Metric computation & slices:** Score per-query `Recall@k` (`1.0` if any hit in `ranked[:k]` matches, else `0.0`) and `Reciprocal Rank` (`1.0 / rank` for the 1-based rank of the first match in `ranked[:max(ks)]`, else `0.0`), aggregate arithmetic means per slice (`0.0` if empty) alongside `query_count` and `zero_hit_count` for both `doc` and `section` across all 6 atomic slices and 6 roll-ups (`same_language`, `cross_lingual`, `corpus_en`, `corpus_ar`, `overall`, `ar_variants`), keeping full float precision in JSON and rounding only in formatted CLI tables.

### Dual-namespace runner, comparison & live CLI (`schema.py`, `runner.py`, `compare.py`, `cli.py`)

- **Dual-namespace execution & isolation (`runner.py`):** `run_retrieval_eval(embedding_model, vector_store, *, chunker=None, retriever_factory=None, config=None, vector_store_mode=None) -> EvalReport` ingests the 5 EN docs under `workspace_id=f"{prefix}-en"` and the 5 AR docs under `workspace_id=f"{prefix}-ar"` (`agent_id="customer_support"`, `source_id=doc.doc_id`, `SourceType.TEXT`) via `IngestionPipeline`, asserts every source completes with `IngestionStatus.READY`, queries each corpus via `RetrievalStrategy.retrieve(Query(text=..., agent_id=agent_id, k=max_k), WorkspaceContext(workspace_id=corpus_ws))`, and asserts every returned chunk's `source_id` and `chunk_id` belong strictly to the queried corpus (zero cross-namespace leakage).
- **Report schema & facade (`schema.py`, `evals/__init__.py`):** `EvalReport` (Pydantic v2 `BaseModel`, written via `json.dumps(..., indent=2, ensure_ascii=False)`) records `schema_version` (`1`), `suite` (`"retrieval"`), `generated_at` (UTC ISO-8601), the full 40-character `git_sha` plus a `git_dirty` flag, provenance (`embedding_model_id`, `embedding_dim`, `vector_store_mode`, `retriever`, `chunker`, `chunk_size`, `chunk_overlap`, `ks`, `section_overlap_threshold`, `corpus_stats`), `slices`, and `queries` (per-query top-k `source_id`, `chunk_id`, `score`, `doc_hit`, `section_hit`, `doc_first_rank`, `section_first_rank`); `evals/__init__.py` exposes `run_suite(name, cfg)` and `compare(...)`.
- **Baseline comparison (`compare.py`):** `compare(baseline: EvalReport, candidate: EvalReport, *, tolerance: float = 0.0, slices: Sequence[str] | None = None) -> ComparisonReport` computes signed `candidate - baseline` deltas per slice for doc and section `Recall@k` (on intersecting `ks`) and `MRR`, surfaces compatibility warnings (mismatched `ks`, dataset item counts, or overlap thresholds), flags regressions exceeding `tolerance`, and formats a compact diff table.
- **Live CLI & safe cleanup (`cli.py`, `__main__.py`):** Reads `Settings()` (`EMBEDDING__URL`, `VECTOR__URL`, `embedding.*`, `vector.*`) without printing secrets, probes TEI `GET /health` using `Settings.embedding.timeout` and Qdrant `collection_exists("__felops_eval_health__")` before running; `--in-memory-qdrant` skips only the Qdrant probe while still probing TEI, fails fast with an actionable `make up` error when unset/unreachable, validates upfront that `--compare` and the candidate report share both `ks` values and at least one slice, confirms the ephemeral `felops_eval_{uuid4().hex[:12]}` collection is exclusively owned before use, deletes only that collection in `finally:` while closing both clients, rejects `--save-baseline` combined with `--in-memory-qdrant`, and supports `--k`, `--save-baseline`, `--output`, `--compare`, `--tolerance`, `--fail-on-regression`, `--in-memory-qdrant`, and `--json`.

## 4. Delivery roadmap

### Slice 1 — Eval schema, dataset loader & metric engine (`ahmedhasan/task-2.9/create-retrieval-eval-seed-recall-on-20-qa`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-1`, `AC-3 (partial)`, `AC-6 (partial)`
- **Scope:** Add `"evals"` to `[tool.ruff].src` in `pyproject.toml`; implement `evals/retrieval/schema.py`, `evals/retrieval/dataset.py`, and `evals/retrieval/metrics.py` (manifest + `qa_seed.jsonl` loading with EN/AR heading parity validation, exact doc & section `Recall@k` / `MRR@max(k)`, heading-metadata + span-overlap section matching, 6 atomic slices + 6 roll-ups).
- **Exports / reuses:** `EvalReport`, dataset loader, and metric engine reused by Slices 2 and 3.
- **Areas:** `pyproject.toml`, `evals/retrieval/`, `tests/unit/evals/`.
- **Verification:** Offline unit tests covering real fixture dataset loading, error paths (missing file, heading mismatch, duplicate ID, blank query), exact `Recall@k`/`MRR` math, boundary overlap exclusion (`qa-019` AR 10-char fragment) vs. valid hits, and heading-metadata precedence for Task `3.12`; `uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`.
- **Session notes:** Implemented Slice 1 via `opencode/deepseek-v4.1-flash-free` (`task_2fc58d848263`); verified `uv run ruff check .` clean, `uv run lint-imports` (6 kept, 0 broken), `uv run pytest -m "not live" tests/unit/evals` (25 passed), and `uv run pytest -m "not live"` (1880 passed, 33 skipped, 16 deselected). Minor Ruff isort (`known-first-party = ["evals"]`) and `ks` pre-coercion `bool` validator polish folded into Slice 2.

### Slice 2 — Dual-namespace runner, comparison helper, CLI & offline/live test suite (`ahmedhasan/task-2.9/create-retrieval-eval-seed-recall-on-20-qa`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-2`, `AC-3`, `AC-4 (partial)`, `AC-5`, `AC-6 (partial)`
- **Scope:** Implement `evals/retrieval/runner.py`, `evals/retrieval/compare.py`, `evals/retrieval/cli.py`, `evals/retrieval/__main__.py`, and `evals/__init__.py` (`run_suite`, `compare`); add offline unit tests for dual-namespace ingestion & isolation, deterministic end-to-end metrics on in-memory `QdrantVectorStore`, `compare()` deltas/warnings/regression exit codes, and CLI fail-fast + temp-collection cleanup on error; add opt-in live test `tests/integration/test_retrieval_eval_live.py` (skipped when `EMBEDDING__URL`/`VECTOR__URL` unset); write `evals/README.md`.
- **Exports / reuses:** `run_suite`, `run_retrieval_eval`, `compare`, and CLI entrypoint used in Slice 3 and downstream Tasks `3.12`, `4.9`, `5.1`, `8.1`, `8.4`, `8.7`.
- **Areas:** `evals/`, `tests/unit/evals/`, `tests/integration/test_retrieval_eval_live.py`.
- **Verification:** Offline unit tests plus `uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`, Docker Compose config check, and `bash bin/check-agent-workflow.sh`.
- **Session notes:** Implemented via `opencode/deepseek-v4.1-flash-free` (`task_406a25ca1e3b`, plus fresh-eyes review follow-ups `task_0af74dab9b2d` and `task_a182bd061657`) and approved by fresh-eyes `reviewer` subagent. Verified `uv run ruff check .` clean, `uv run lint-imports` (6 kept, 0 broken), `uv run pytest -m "not live" tests/unit/evals` (93 passed), `uv run pytest -m "not live"` (1948 passed, 34 skipped, 16 deselected), Compose config check, and `bash bin/check-agent-workflow.sh`.

### Slice 3 — Capture live BGE-M3 + Qdrant baseline, baseline validation test & living docs (`ahmedhasan/task-2.9/create-retrieval-eval-seed-recall-on-20-qa`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-4`, `AC-6`
- **Scope:** Start local stack (`make up`), run `EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 uv run python -m evals.retrieval --save-baseline evals/baselines/retrieval_dense_v0.json` to capture and commit the real `BAAI/bge-m3` + Qdrant baseline; add an offline unit test validating `evals/baselines/retrieval_dense_v0.json` against `EvalReport` (confirming `embedding_model_id == "BAAI/bge-m3"`, `vector_store_mode == "qdrant"`, exact slice query counts `20/20/20/20/12/12` and `40/40/40/40/80/24`, and `[0.0, 1.0]` metric bounds); run `tests/integration/test_retrieval_eval_live.py` against `make up`; update `docs/project-context.md`, `docs/tree.txt`, and Task `2.9` brief/plan status.
- **Areas:** `evals/baselines/retrieval_dense_v0.json`, `tests/unit/evals/`, `docs/project-context.md`, `docs/tree.txt`, `docs/work/2.9-retrieval-eval-seed/`.
- **Verification:** Live CLI run and live integration test pass against `make up` with zero orphaned `felops_eval_*` collections; full offline checks (`uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`, Compose config check, `bash bin/check-agent-workflow.sh`) pass; fresh-eyes review via `reviewer` subagent.
- **Session notes:** Captured the live `BAAI/bge-m3` + Qdrant baseline at `evals/baselines/retrieval_dense_v0.json` (doc `Recall@1`/`MRR`: `overall` `0.938`/`0.969`, `same_language` `0.925`/`0.963`, `cross_lingual` `0.950`/`0.975`, `ar_variants` `0.917`/`0.948`; `Recall@5` is `1.000` in every slice) and added `tests/unit/evals/test_baseline.py` covering provenance, corpus and slice counts, exact slice key and query aggregation consistency, metric bounds, recall monotonicity, and raw UTF-8 Arabic. The opt-in live integration test passed (1 passed) against TEI and Qdrant, leaving zero orphaned `felops_eval_*` collections (pre-existing non-eval collections untouched). Fresh-eyes Slice 3 review findings were resolved and offline checks passed (`uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`, Compose config check, `bash bin/check-agent-workflow.sh`). PR #160 review hardening then added missing-slice regression gating, `mrr_k`-aligned MRR comparison, `Settings.embedding.timeout` in the TEI probe, exclusive Qdrant collection reservation, and expanded dataset/baseline integrity checks; the baseline was refreshed on clean commit `f290d25aae1ba327633515825d8cb0bc4b38c3be` (`git_dirty=false`) with strict git SHA reachability validation in `tests/unit/evals/test_baseline.py` and full post-fix live E2E re-verification passing.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Compact P2 corpus headroom (`Recall@5` on 9 AR / 12 EN fixed-1000 chunks):** Report `Recall@1`, `Recall@3`, `Recall@5`, and `MRR` at both doc and section levels across same-language and cross-lingual slices; `Recall@1`, `Recall@3`, and section-level `MRR` provide strong signal now, while Tasks `3.12` (48 heading chunks) and `8.11` (100 Q&A) widen headroom later.
  - **Cross-lingual regressions masked by same-language gains (e.g., Task `5.1` BM25):** Separate `same_language` (`en_on_en`, `ar_on_ar`) and `cross_lingual` (`ar_on_en`, `en_on_ar`) slices in every report and comparison so trade-offs surface immediately.
  - **Orphaned temporary Qdrant collections on abrupt kill:** Always wrap live runs in `try ... finally` deleting only `felops_eval_<hex>`, and prefix ephemeral collections with `felops_eval_` so any crash remnant is clearly distinguishable from `felops_knowledge`.
  - **Accidental commit of fake-embedding or in-memory baseline:** Provenance fields + `--save-baseline` live-Qdrant guard + offline unit test asserting `embedding_model_id == "BAAI/bge-m3"` and `vector_store_mode == "qdrant"` on `evals/baselines/retrieval_dense_v0.json`.
  - **First-run TEI warmup latency (~2.27 GB BGE-M3 weights download):** Document `make up` TEI health readiness in `evals/README.md` and respect `Settings.embedding.timeout` and `batch_size`.
- **Deploy order:** Standard deploy (no pre-deploy steps; `evals/` is outside `docker/Dockerfile`).
- **Rollback:** Clean `git revert` (zero runtime API, DB, or `uv.lock` impact).
