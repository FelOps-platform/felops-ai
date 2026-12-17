# Implementation plan: Context-enriched heading-aware chunking (Task 3.12)

- **Status:** Done (offline, live TEI/Qdrant/Postgres, and fresh-eye review verified)
- **Created:** 2026-12-17 · **Task:** 3.12 · **Brief:** [brief.md](brief.md) · **Issue:** [#43](https://github.com/FelOps-platform/felops-ai/issues/43)

## 1. Goal & key decisions

Implement `HeadingAwareChunker` (`heading-v1`) behind the `Chunker` port so every chunk respects Markdown heading boundaries, prepends its active Markdown heading hierarchy to `chunk.text` (without duplicating heading lines in the body), records leaf `heading` and full `heading_path` in Qdrant/retrieval metadata, becomes the configurable default in `Settings`/`Container`, and updates the retrieval eval harness with a live `retrieval_heading_v1.json` baseline compared against `retrieval_dense_v0.json`.

- **Owning docs:** [Execution Plan Task 3.12](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §4, §5 & §8.5](../../new_version/ai_system_design_and_architecture.md), [Task 2.9 plan](../2.9-retrieval-eval-seed/plan.md), [Task 3.11 plan](../3.11-ingestion-status/plan.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md).
- **Code blueprints:** `src/felops/adapters/ingestion/chunker.py` (`FixedSizeChunker` and `index_identity`), `src/felops/adapters/ingestion/url_parser.py` (code-fence-aware ATX heading scan), `src/felops/services/ingestion/pipeline.py` (`_chunk_payload`), `src/felops/services/ingestion/fingerprint.py`, `src/felops/services/retrieval/dense.py` (`_CITATION_METADATA_FIELDS`), `evals/retrieval/{runner.py,cli.py}`.
- **External assumptions:** Capturing `evals/baselines/retrieval_heading_v1.json` in Slice 4 requires a Docker-capable machine running `make up` (live TEI `BAAI/bge-m3` on `EMBEDDING__URL` and live Qdrant on `VECTOR__URL`); offline CI runs unit and in-memory Qdrant tests only.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Context-enriched text format | Prepend active ancestor-to-leaf Markdown lines (`# Title\n## Section\n\n<body>`) and strip raw heading lines from `<body>` itself | Matches native Markdown emitted by PDF/DOCX/URL parsers and EN/AR fixtures, avoids Arabic RTL BiDi separator glitches (`>`), prevents heading duplication on chunk 1, and repeats identical context on split sub-chunks. |
| Leaf vs. full heading metadata | Keep `TextChunk.heading` as leaf plain text (no `#` prefix) and add `TextChunk.heading_path: tuple[str, ...] = ()` | Matches `evals/retrieval/metrics.py` (`chunk.metadata["heading"] == gold_section_heading`) out of the box while preserving the full hierarchy for downstream filtering and inspection. |
| Source name fallback | Never inject `source.name` into chunk text; headingless docs and preambles get no prefix and omit `heading`/`heading_path` | Avoids polluting embeddings (especially Arabic docs) with raw filenames like `shipping-delivery.ar.txt`; `source_name` is already stored in metadata and formatted by the reasoner. |
| Heading syntax scope | CommonMark ATX headings (`#{1,6}[ \t]+...`, up to 3 leading spaces, closing `#` stripped), ignoring fenced code blocks (` ``` ` / `~~~`); no Setext (`---`/`===`) | Covers every parser (`PDF`, `DOCX`, `URL`) and KB fixture while avoiding false positives on plain-text dashed dividers (`---`) or `#1042` order numbers. |
| Section isolation & empty parents | Never merge across different headings; do not emit empty parent-heading chunks (carry them on the stack); fallback to heading chunks only if the entire doc has zero body text | Guarantees an unambiguous single `heading` per chunk, keeps section-level retrieval pure, and avoids `EMPTY_CONTENT` on heading-only inputs. |
| Prefix budgeting & overlap safety | Count prefix toward `chunk_size` with a 50% cap (`max_prefix_chars = chunk_size // 2`, dropping outermost ancestors then truncating leaf text if needed); clamp within-section overlap to `min(chunk_overlap, body_budget // 2)` | Keeps embedded chunks bounded by `chunk_size` and guarantees strict forward progress with zero infinite loops even for adversarial headings or small `chunk_size`. |
| Source character offsets | `(char_start, char_end)` point to the normalized-source body slice (or heading span for heading-only fallback) | Satisfies `0 <= char_start < char_end <= len(normalized_text)` and preserves accurate span-overlap scoring in `evals/retrieval/metrics.py` even when `chunk.text` carries a prepended ancestor prefix. |
| Chunker selection & dedupe | Add `ingestion.chunking` settings (`strategy: heading \| fixed`, `chunk_size`, `chunk_overlap`, `include_heading_context`) defaulting to `heading`; expose `index_identity` on `HeadingAwareChunker` and bump `INGESTION_INDEX_VERSION` to `"heading-v1"` | Follows `AGENTS.md` config-driven port selection, makes rollback a config flip, and invalidates Task 3.11 dedupe fingerprints cleanly across upgrades. |
| Eval harness & baselines | Switch `evals/retrieval` default to `HeadingAwareChunker` (`heading-v1`), add `--chunker heading\|fixed`, keep `retrieval_dense_v0.json` intact, compare live vs. `v0`, and commit `retrieval_heading_v1.json` | Keeps eval default aligned with production `container.py` while preserving the `v0` baseline for apples-to-apples comparisons. |

## 2. Contracts & pre-deploy prerequisites

No HTTP endpoints, wire payloads, SSE/webhook events, Postgres tables, or `docs/new_version/ai-service-contract.md` contracts change. `message.final` citations keep `{chunk_id, source_id, source_name}`.

### Dependencies & pre-deploy

- **New packages:** None (`uv.lock` untouched; pure Python stdlib + Pydantic).
- **Settings:** Add `ingestion.chunking` (`strategy: heading`, `chunk_size: 1000`, `chunk_overlap: 100`, `include_heading_context: true`) to `config/default.yaml` and `src/felops/app/settings.py` (overridable via `INGESTION__CHUNKING__*`).
- **Pre-deploy:** None. Existing sources in Postgres/Qdrant continue serving until re-submitted or re-ingested; re-submission automatically detects the new `index_fingerprint` and replaces prior `fixed-v0` vectors.

## 3. Technical design & invariants

### Domain, payload & retrieval metadata

- **`TextChunk` (`src/felops/domain/ingestion.py`):** Add `heading_path: tuple[str, ...] = ()` alongside existing `heading: str | None = None`; validate that every entry in `heading_path` is a non-blank string while preserving full backward compatibility with callers that pass `heading` without `heading_path`.
- **Qdrant payload (`src/felops/services/ingestion/pipeline.py`):** Extend `_chunk_payload` to write `payload["heading_path"] = list(chunk.heading_path)` when non-empty and omit the key when empty (mirroring `payload["heading"]`).
- **Retriever citations (`src/felops/services/retrieval/dense.py`):** Add `"heading_path"` to `_CITATION_METADATA_FIELDS` so `RetrievedChunk.metadata` exposes `source_name`, `chunk_index`, `total_chunks`, `heading`, and `heading_path` whenever present.
- **Reasoner & Planner (`orchestrator/nodes/reasoner.py`, `services/planner.py`):** No code change needed; both consume `chunk.content`, which now begins directly with the Markdown heading context without repeating it in the `[idx]` wrapper line.

### Heading parsing & context-enriched splitting (`src/felops/adapters/ingestion/heading_chunker.py`)

- **ATX heading parser:** Scan lines tracking exact `(line_start, line_end)` offsets and CommonMark fenced code blocks (` ``` ` / `~~~`, matching fence char and length >= opener; no backticks in backtick info strings). Match `^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*$`, strip trailing `[ \t]+#+[ \t]*$`, normalize internal whitespace, and ignore lines that become blank or are indented by 4+ spaces or `\t`.
- **Section builder:** Maintain a stack of `(level, text)` popping `entry.level >= level` before pushing. Capture body text strictly between heading lines (never including raw heading lines inside the body) with exact source `(body_start, body_end)` offsets after trimming leading/trailing blank lines. Drop empty parent sections while preserving their headings on the stack; if the entire normalized document has zero body sections, fall back to emitting heading-only chunks so valid non-blank inputs never become `EMPTY_CONTENT`.
- **Prefix rendering & budget guard:** For non-empty `heading_stack` and `include_heading_context=True`, format `"\n".join(f"{'#' * lvl} {txt}" for lvl, txt in active_headings)`. Enforce `len(prefix) + 2 <= max_prefix_chars` (`max_prefix_chars = config.chunk_size // 2`): drop outermost ancestors first, then truncate the leaf heading line with `"..."` if needed (keeping full untruncated `heading` and `heading_path` in metadata), and omit the prefix only when `max_prefix_chars` is too small for a single truncated heading line. Set `body_budget = config.chunk_size - (len(prefix) + 2 if prefix else 0)`.
- **Within-section structure-aware splitter:** Parse each section body into atomic blocks with exact normalized-source offsets: fenced code blocks, GFM pipe tables (header + delimiter + pipe rows), image-caption blocks (`![...](...)` followed by `> ...` lines), and paragraph/list blocks. Pack contiguous blocks up to `body_budget` using the exact source slice. When one block exceeds `body_budget`:
  - **GFM table:** Split on row boundaries and repeat the 2-line table header on continuation chunks when it fits in `body_budget // 2` (skipping text overlap on table continuations to preserve Markdown table syntax).
  - **Other blocks:** Recursively split by line breaks (`\n`), sentence boundaries (English `.!?` and Arabic `؟؛` followed by whitespace), whitespace/word boundaries, and hard character bounds as final fallback.
- **Within-section overlap:** Compute `effective_overlap = min(config.chunk_overlap, max(0, body_budget // 2))` so every step advances strictly forward. Apply overlap only between consecutive sub-chunks of the same section (never across headings), snapping the overlap start to a line or whitespace boundary when available and keeping `len(chunk.text) <= config.chunk_size`.
- **Deterministic IDs & version:** Define `HEADING_CHUNKER_VERSION = "heading-v1"`, expose `version = HEADING_CHUNKER_VERSION` and `index_identity = f"heading-v1:size={chunk_size}:overlap={chunk_overlap}:ctx={int(include_heading_context)}"`. Hash `(workspace_id, agent_id, source_id, content_hash, index_identity, idx, char_start, char_end, heading_path_key)` into `chk_<32-hex>`.

### Configuration, container wiring & fingerprinting

- **Settings (`src/felops/app/settings.py`, `config/default.yaml`):** Add `IngestionChunkingSettings` under `IngestionSettings` with `strategy: Literal["heading", "fixed"] = "heading"`, `chunk_size: int = 1000`, `chunk_overlap: int = 100`, `include_heading_context: bool = True`, boolean rejection on ints, `chunk_overlap < chunk_size` validation, and `to_chunking_config()`.
- **Container (`src/felops/app/container.py`):** Add `_resolve_chunker(settings, chunker=None)` selecting `HeadingAwareChunker` or `FixedSizeChunker` from `settings.ingestion.chunking`, add optional `chunker: Chunker | None = None` to `init_container(...)`, and keep `HeadingAwareChunker` eagerly exported from `adapters/ingestion/__init__.py` (stdlib-only, zero vendor import-linter impact).
- **Fingerprint (`src/felops/services/ingestion/fingerprint.py`, `services/ingestion/__init__.py`):** Bump `INGESTION_INDEX_VERSION = "heading-v1"`, `DEFAULT_CHUNKER_IDENTITY = "heading-v1:size=1000:overlap=100:ctx=1"`, and `CHUNKER_VERSION = "heading-v1"` while keeping `FixedSizeChunker`'s own `CHUNKER_VERSION = "fixed-v0"` intact in `adapters/ingestion/chunker.py`.

### Retrieval eval harness (`evals/retrieval/`)

- **Runner (`evals/retrieval/runner.py`):** Switch default `active_chunker` to `HeadingAwareChunker()`, and update `_chunker_name` to return `"heading-v1"` for `HeadingAwareChunker` (or `chunker.version` when set) and `"fixed-v0"` for `FixedSizeChunker`. Keep `SCHEMA_VERSION = 1` so `compare()` compares `heading-v1` directly against `retrieval_dense_v0.json`.
- **CLI (`evals/retrieval/cli.py`):** Add `--chunker` (`choices=("heading", "fixed")`, `default="heading"`) and pass the resolved chunker to `run_live_eval(...)`.
- **Baselines (`evals/baselines/`):** Keep `retrieval_dense_v0.json` untouched; capture `retrieval_heading_v1.json` on a clean committed tree (`git_dirty=False`, reachable `git_sha`) against live `BAAI/bge-m3` + Qdrant.

## 4. Delivery roadmap

### Slice 1 — Domain `heading_path` & `HeadingAwareChunker` adapter (`ahmedhasan/task-3.12/heading-aware-chunking`)

- [x] **Done (`81a4619`)** · **Depends on:** None · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4 (partial)`
- **Scope:** Add validated `heading_path` to `TextChunk`; implement `HeadingAwareChunker` (`heading-v1`) and export it from `adapters/ingestion/__init__.py`; add thorough unit tests covering ATX parsing, code fences, `#1042` non-headings, hierarchy stack, empty parents, heading-only docs, no body duplication, EN/AR fixtures, GFM table/code/image/list/sentence splitting, within-section overlap, prefix budget capping, headingless fallback without `source.name`, and workspace-scoped deterministic chunk IDs.
- **Exports / reuses:** `HeadingAwareChunker`, `HEADING_CHUNKER_VERSION`, and `TextChunk.heading_path` consumed by Slices 2 and 3.
- **Areas:** `src/felops/domain/ingestion.py`, `src/felops/adapters/ingestion/heading_chunker.py`, `src/felops/adapters/ingestion/__init__.py`, `tests/unit/domain/test_ingestion.py`, `tests/unit/services/test_ingestion_text_and_chunking.py` (or dedicated `tests/unit/adapters/test_heading_chunker.py`).
- **Verification:** Targeted unit tests pass (`pytest` on domain and chunker suites); `uv run ruff check .` and `uv run lint-imports` pass.
- **Session notes:** `tests/unit/adapters/test_heading_chunker.py` + `tests/unit/domain/test_ingestion.py` → `94 passed` offline.

### Slice 2 — Pipeline payload, Retriever metadata, Fingerprint, Settings & Container (`ahmedhasan/task-3.12/heading-aware-chunking`)

- [x] **Done (`81a4619`)** · **Depends on:** Slice 1 · **Satisfies:** `AC-4`, `AC-5`
- **Scope:** Forward `heading_path` through `IngestionPipeline._chunk_payload` and `DenseRetriever._CITATION_METADATA_FIELDS`; bump `INGESTION_INDEX_VERSION` / `DEFAULT_CHUNKER_IDENTITY` / `CHUNKER_VERSION`; add `IngestionChunkingSettings` in `settings.py` and `config/default.yaml`; wire `_resolve_chunker` in `container.py`; add unit and integration tests for end-to-end heading metadata across PDF/DOCX/URL/TXT/TEXT, config-driven `heading` vs. `fixed` selection, and fingerprint dedupe invalidation across chunker upgrades.
- **Areas:** `src/felops/services/ingestion/pipeline.py`, `src/felops/services/ingestion/fingerprint.py`, `src/felops/services/ingestion/__init__.py`, `src/felops/services/retrieval/dense.py`, `src/felops/app/settings.py`, `src/felops/app/container.py`, `config/default.yaml`, `tests/unit/services/`, `tests/unit/api/test_container.py`, `tests/integration/test_{pdf,docx,url}_ingestion.py`, `tests/integration/test_ingestion_qdrant.py`.
- **Verification:** Offline unit + integration tests pass, including PDF/DOCX/URL heading propagation and dedupe fingerprint invalidation; `uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`.
- **Session notes:** pipeline/settings/container/retriever offline units → `350 passed`; PDF/DOCX/URL/Qdrant offline integration → `29 passed, 2 skipped`.

### Slice 3 — Retrieval eval harness switch & `--chunker` CLI (`ahmedhasan/task-3.12/heading-aware-chunking`)

- [x] **Done (`81a4619`)** · **Depends on:** Slice 2 · **Satisfies:** `AC-6 (partial)`
- **Scope:** Switch `evals/retrieval/runner.py` default to `HeadingAwareChunker()`, add `--chunker heading|fixed` to `evals/retrieval/cli.py`, update `tests/unit/evals/{test_runner.py,test_cli.py}` (keeping explicit `FixedSizeChunker` coverage), update `tests/integration/test_retrieval_eval_live.py`, update `tests/integration/test_knowledge_sources_live.py` (update chunker-override test that previously patched `container_module.FixedSizeChunker`), and update `evals/README.md`.
- **Areas:** `evals/retrieval/runner.py`, `evals/retrieval/cli.py`, `evals/README.md`, `tests/unit/evals/`, `tests/integration/test_retrieval_eval_live.py`, `tests/integration/test_knowledge_sources_live.py`.
- **Verification:** Offline eval tests (`uv run pytest -m "not live" tests/unit/evals`) and full offline CI checks pass.
- **Session notes:** offline eval suite → `152 passed`; default heading run observes `27` EN / `27` AR chunks with populated headings, explicit `fixed` run still observes `12` EN / `9` AR chunks.

### Slice 4 — Live TEI + Qdrant eval comparison, `retrieval_heading_v1.json` baseline, docs & fresh review (`ahmedhasan/task-3.12/heading-aware-chunking`)

- [x] **Done** · **Depends on:** Slice 3 · **Satisfies:** `AC-6`, `AC-7`
- **Scope:** Commit Slices 1–3 cleanly, start `make up` (live TEI BGE-M3 + Qdrant), run `python -m evals.retrieval --compare evals/baselines/retrieval_dense_v0.json --save-baseline evals/baselines/retrieval_heading_v1.json`, verify zero unexpected regressions and strong section-level metrics, add `retrieval_heading_v1.json` validation to `tests/unit/evals/test_baseline.py` (keeping `v0` tests intact), run live `test_retrieval_eval_live.py` and `test_knowledge_sources_live.py`, update `docs/project-context.md`, Design §8.5, and Task 3.12 brief/plan status, and arrange fresh-eyes `reviewer` sign-off.
- **Areas:** `evals/baselines/retrieval_heading_v1.json`, `tests/unit/evals/test_baseline.py`, `docs/project-context.md`, `docs/new_version/ai_system_design_and_architecture.md`, `docs/work/3.12-heading-aware-chunking/`.
- **Verification:** Live CLI comparison + live integration tests pass with zero orphaned `felops_eval_*` collections; all CI gates (`uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`, Compose config check, `bash bin/check-agent-workflow.sh`) and fresh-eyes review pass.
- **Session notes:** Committed Slices 1–3 cleanly at `81a4619`. Pre-existing containers occupied host ports `5432`/`6333`, so Slice 4 ran against live `felops-tei-cpu-1` (`BAAI/bge-m3` on `:8081`) plus isolated `qdrant/qdrant:v1.18.0` (`:16333`) and `postgres:16` (`:15432`) containers. Live eval captured `evals/baselines/retrieval_heading_v1.json` (`git_dirty=false`, `git_sha=81a4619394db1a53fd2108248a7034e799312a18`, `27` EN / `27` AR chunks): `overall` doc `Recall@1`/`MRR` improved `0.938->0.988` (`+0.050`) / `0.969->0.994` (`+0.025`), section `Recall@1`/`MRR` improved `0.812->0.887` (`+0.075`) / `0.904->0.936` (`+0.032`); `same_language` section `Recall@1` `0.800->0.900` (`+0.100`); `cross_lingual` doc `Recall@1` `0.950->1.000` (`+0.050`), section `Recall@1` `0.825->0.875` (`+0.050`); `ar_variants` section `Recall@1` `0.708->0.750` (`+0.042`); `Recall@5` `1.000` across all 12 slices (the `-0.012` `overall` section `Recall@3` delta `1.000->0.988` reflects splitting 9 AR multi-section blobs into 27 section-pure chunks). Extended `test_baseline.py` (`48 passed`), live suites (`10 passed` in `26.89s`), zero orphaned Qdrant collections, ephemeral containers cleaned up.

### Verification record (17 December 2026)

- **Offline checks:** `uv run ruff check .`, `uv run lint-imports` (`7` contracts kept across `182` files), `uv run pytest -m "not live"` (`2641 passed, 34 skipped, 49 deselected`), `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet`, and `bash bin/check-agent-workflow.sh` all passed.
- **Live TEI, Qdrant & Postgres:** `python -m evals.retrieval --compare evals/baselines/retrieval_dense_v0.json --save-baseline evals/baselines/retrieval_heading_v1.json` captured `evals/baselines/retrieval_heading_v1.json`; `tests/unit/evals/test_baseline.py` (`48 passed`); `tests/integration/test_retrieval_eval_live.py`, `tests/integration/test_ingestion_qdrant.py`, and `tests/integration/test_knowledge_sources_live.py` (`10 passed` in `26.89s`) against live TEI (`BAAI/bge-m3`), live Qdrant `v1.18.0`, and live Postgres 16.
- **Fresh-eyes review:** Independent Gemini 4 Hydrogen reviewer (`ctx_504b21e412cb`, `.agents/roles/reviewer.md`) passed Slices 1–3 with `0` findings and completed a Slice 4 delta review.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Oversized heading prefix or overlap infinite loop:** Cap rendered prefix at `chunk_size // 2` (dropping outermost ancestors then truncating leaf text) and clamp within-section overlap to `min(chunk_overlap, body_budget // 2)`; add adversarial unit tests with tiny `chunk_size` and huge headings.
  - **Heading false positives in code or body text:** Enforce CommonMark ATX syntax (`#{1,6}` + whitespace, <= 3 leading spaces), track fenced code blocks (` ``` ` / `~~~`), and omit Setext parsing so `#1042` order numbers and `---` dividers are never misread as headings.
  - **Doc-level vs. section-level retrieval shift on compact fixtures:** Moving from 12 EN / 9 AR huge fixed chunks to ~27 EN / ~27 AR focused heading chunks changes top-1 competition; compare all 12 slices live against `retrieval_dense_v0.json` before finalizing Slice 4 and investigate any regression.
  - **Stale `git_dirty` or unreachable SHA in `retrieval_heading_v1.json`:** Capture the committed baseline only on a clean committed tree after Slices 1–3 are committed so `test_baseline.py` passes deterministically in CI.
  - **Live test monkeypatch drift (`test_knowledge_sources_live.py`):** Update the chunker-config invalidation test that previously monkeypatched `container_module.FixedSizeChunker` so it overrides `INGESTION__CHUNKING__*` or the resolved chunker factory cleanly.
- **Deploy order:** Standard deploy (no pre-deploy schema, Compose, or Backend steps). Existing indexed sources re-index on next submit/retry via automatic `index_fingerprint` invalidation.
- **Rollback:** Instant config rollback via `INGESTION__CHUNKING__STRATEGY=fixed` (or clean `git revert`). Re-submitting sources after rollback re-indexes them under `fixed-v0`.
