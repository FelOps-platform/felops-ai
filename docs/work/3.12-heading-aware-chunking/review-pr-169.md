# Code Review & Live Validation Report: PR #169 (Task 3.12 — Heading-Aware Chunking)

- **PR:** [#169](https://github.com/FelOps-platform/felops-ai/pull/169) (`feat(ingestion): add context-enriched heading-aware chunking (task 3.12)`)
- **Task & Issue:** Execution Plan Phase 3, Task `3.12` · GitHub Issue [#43](https://github.com/FelOps-platform/felops-ai/issues/43)
- **Branch & Commit:** `ahmedhasan/task-3.12/heading-aware-chunking` (`c97811b` merged with `origin/dev`) → base `dev`
- **Brief & Plan:** [brief.md](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/brief.md) · [plan.md](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/plan.md)
- **Review Status:** `Resolved & Approved for Merge (run_5152dcf87529)`
- **Review Date:** 2026-12-18

---

## 1. Executive Summary & Review Verdict

**Verdict: Changes Requested (do not merge to `dev` until the Major items are fixed).**

PR #169 delivers a clean, well-structured implementation of `HeadingAwareChunker` (`heading-v1`) that works end-to-end in live runs with real embeddings (`BAAI/bge-m3`), Qdrant, Postgres 16, `mock-backend`, and DeepSeek Flash (`deepseek/deepseek-flash`). Across the 80 canonical evaluation queries, heading-aware chunking raises overall document `Recall@1` from `0.938` to `0.988` (`+0.050`), section `Recall@1` from `0.812` to `0.887` (`+0.075`), and section `MRR` from `0.904` to `0.936` (`+0.032`). All offline CI checks (`ruff`, `lint-imports` 7/7 contracts across 183 files, Docker Compose config, agent harness check, and 2,738 offline tests) and live pytest suites (`10/10` live integration, `13/13` live LiteLLM) passed.

However, **3 Major issues**, **5 Minor / SDD issues**, and **1 Informational design trade-off** were found across code edge-case audits, SDD/eval checks, and live Qdrant payload validation:

| ID | Severity | Area | Short Summary |
| --- | --- | --- | --- |
| [F-1](#f-1-major--cross-block-overlap-leaks-broken-code-fences-headerless-table-rows-and-image-captions-into-prose) | **Major** | `HeadingAwareChunker` | Overlap across `code`/`table`/`image` → `text` drags closing `` ``` `` fences, headerless table rows, and partial image captions into the next text chunk (confirmed live in Qdrant). |
| [F-2](#f-2-major--oversized-gfm-table-fallback-drops-repeated-column-headers) | **Major** | `HeadingAwareChunker` | When a table's first row (or an oversized row) exceeds `body_budget`, `_split_table` falls back to raw text splitting and drops repeated column headers even when headers fit. |
| [F-3](#f-3-major--eval-cli-and-runner-ignore-production-chunking-settings) | **Major** | Eval Harness | `evals/retrieval/cli.py` and `runner.py` hardcode `HeadingAwareChunker()` / `FixedSizeChunker()` defaults and ignore `Settings.ingestion.chunking`. |
| [F-4](#f-4-minor--sdd-docs-mark-task-312-done-prematurely-and-carry-stale-verification-counts) | **Minor (SDD)** | SDD Living Docs | `project-context.md`, `brief.md`, `plan.md`, and `evals/README.md` mark Task 3.12 `Done` before merge, omit PR `#169`, have stale test counts (`2641` vs `2738`), and skip `ar_variants` sub-slice details. |
| [F-5](#f-5-minor--sdd-design-85-claims-unimplemented-arabic-normalization-and-bm25) | **Minor (SDD)** | Design §8.5 | `ai_system_design_and_architecture.md#L579` still states Arabic normalization happens before BM25, even though Tasks `4.9` and `5.1` are not built yet. |
| [F-6](#f-6-minor--overlap-snapping-can-start-mid-word-before-an-image-caption-block) | **Minor** | `HeadingAwareChunker` | `_snap_overlap_start` falls back to a raw character offset inside a word (`tence.`) when no whitespace appears before the chunk end. |
| [F-7](#f-7-minor--textchunk-allows-contradictory-heading-metadata-and-retriever-skips-payload-checks) | **Minor** | Domain / Retriever | `TextChunk` lets `heading` disagree with `heading_path[-1]`, and `DenseRetriever._to_chunk` forwards malformed Qdrant `heading`/`heading_path` types untouched. |
| [F-8](#f-8-minor--eval-provenance-misses-context-flag-and-baseline-tests-skip-chunker-parity) | **Minor (Tests)** | Eval Schema & Tests | `EvalProvenance` omits `include_heading_context`/`chunker_identity`; `test_baseline.py` checks heading non-blankness instead of fixture parity; `test_knowledge_sources_live.py` hardcodes `== 4`. |
| [F-9](#f-9-informational--expected-retrieval-rank-trade-offs-and-dropped-trailing-empty-headings) | **Info** | Retrieval & Sectioning | Explains the exact `-0.012` overall section `Recall@3` shift (`qa-006::ar_on_ar`, rank `2 -> 4`, `Recall@5 = 1.000`), `ar_variants` shifts, and intentional dropping of trailing empty headings in mixed docs. |

---

## 2. SDD Action Log & Orchestration Audit Trail

This review followed the repository's Spec-Driven Development (SDD) workflow and Orca orchestration loop (`run_1b00b7325d6c`) across all three providers (`codex`, `opencode`, `antigravity`), with every sub-agent deliverable independently reviewed by the coordinator and iterated where needed.

### Chronological Action Log

| Timestamp (2026-12-18) | Step / Action | Actor | Status | Evidence / Outcome |
| --- | --- | --- | --- | --- |
| 21:11 | Inspected git state, PR #169 (`33` files), Issue `#43`, SDD docs, Docker images & `felops_teidata` volume | Coordinator | Done | Branch `c97811b`; cached `BAAI/bge-m3` volume present |
| 21:15 | Initialized live SDD log `review-pr-169.md` and launched 3 parallel Orca workers under `run_1b00b7325d6c` | Coordinator | Done | `codex` (`ctx_71480877a14b`), `opencode` (`ctx_ef46f022f3b2`), `antigravity` (`ctx_e6db3d892bb6`) |
| 21:25 | Received `antigravity` Round 1 live report (`msg_e652af7e45c5`); reviewed against all 4 live scenarios | Coordinator | Reviewed | Found 4 untested live cases (`ctx=0`, headingless/heading-only HTTP, PDF/HTML chat, `table -> text` overlap) |
| 21:27 | Sent targeted Round 2 follow-up (`followup-agy.md`) to reopened `antigravity` dispatch `ctx_4a16bd61303a` | Coordinator | Done | `task_887fbd0bc5b2` / `ctx_4a16bd61303a` |
| 21:30 | Reviewed and accepted `antigravity` Round 2 report (`msg_9241654cbd76`); all 4 checks passed and proved live `code/table -> text` leakage | Coordinator | **Accepted** | Live stack, DeepSeek Flash, and Qdrant verified cleanly |
| 21:34 | Reviewed and accepted `opencode` audit (`msg_e2776e19863a`); verified CI gates, `qa-006::ar_on_ar` root cause, CLI/Settings decoupling, SDD-1..4, T-1..6 | Coordinator | **Accepted** | `2738` offline tests & `7/7` contracts passed; empirical decoupling proven |
| 21:34 | Reviewed and accepted `codex` code/edge-case audit (`msg_9ad0e654ab5c`); verified all Python probes and exact `file:line` citations | Coordinator | **Accepted** | Verdict `changes-requested` (2 Major, 2 Minor) |
| 21:36 | Cross-checked cited source lines (`cli.py`, `runner.py`, `schema.py`, `dense.py`, `domain/ingestion.py`, `pipeline.py`, `test_baseline.py`, `test_knowledge_sources_live.py`) and computed `ar_variants` baseline shifts; stopped Compose containers cleanly without `-v` | Coordinator | Done | Zero false positives; `felops_teidata` preserved |
| 21:40 | Finalized `review-pr-169.md` and ran `bash bin/check-agent-workflow.sh` + `git status -sb` | Coordinator | Done | PR source files untouched; harness check passed |

### Sub-Agent Orchestration Summary

| Worker (`--agent`) | Task / Dispatch IDs | Rounds | Review Outcome | Key Contributions |
| --- | --- | --- | --- | --- |
| `codex` (`codex/gpt-6-luna`) | `task_b53558c2d3dd` / `ctx_71480877a14b` | 1 | **Accepted** | Proved cross-block overlap bug (`code`/`table`/`image` → `text`), oversized table headerless fallback, mid-word snap, `TextChunk` mismatch, plus 20+ confirmed invariants (ATX rules, fences, tiny `chunk_size` 1–30, isolation). |
| `opencode` (`opencode`) | `task_2060b2bc49f6` / `ctx_ef46f022f3b2` | 1 | **Accepted** | Ran all offline CI gates (`2738` tests green), pinpointed `qa-006::ar_on_ar` as the `-0.012` root cause, proved eval CLI/Settings decoupling empirically, and audited SDD docs + test quality. |
| `antigravity` (`gemini-4-hydrogen-xhigh`) | Round 1: `task_dd4f2de28b16` / `ctx_e6db3d892bb6`<br>Round 2: `task_887fbd0bc5b2` / `ctx_4a16bd61303a` | 2 (iterated) | **Accepted** | Validated live stack with cached `felops_teidata`, live eval, 5-format + headingless/heading-only HTTP ingestion, real Qdrant payloads, 3 live DeepSeek Flash Q&As, dedupe + config flips (`fixed`, `400`, `ctx=0`), live `code/table -> text` overlap bugs, and `23/23` live pytest tests. |

---

## 3. Acceptance Criteria Scorecard (AC-1 through AC-7)

Measured against [brief.md](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/brief.md#L34-L43):

| Criterion | Status | Summary of Proof & Gaps |
| --- | --- | --- |
| **AC-1** (Heading-aware sectioning & hierarchy) | **Pass** | CommonMark ATX headings (`#`–`######`, 0–3 spaces, closing `#` stripped), `#1042`/fence handling, stack tracking, empty parent carry-over, and heading-only fallback all passed both unit probes and live HTTP ingestion. |
| **AC-2** (Context-enriched chunk text without body duplication) | **Pass** | Verified in live Qdrant payloads across TXT (EN & AR), PDF, DOCX, and URL: active `# Title\n## Section\n\n<body>` prepends cleanly without repeating headings in the body; `include_heading_context=false` drops prefixes while keeping metadata; headingless docs never inject `source.name`. |
| **AC-3** (Structure-aware oversized section splitting & bounds) | **Partial** | Bounds (`len <= chunk_size`), strict progress down to `chunk_size=1`, and normal GFM table header repetition work well. **Fails on two edge cases:** [F-1](#f-1-major--cross-block-overlap-leaks-broken-code-fences-headerless-table-rows-and-image-captions-into-prose) (`code`/`table`/`image` → `text` overlap leaks broken fragments) and [F-2](#f-2-major--oversized-gfm-table-fallback-drops-repeated-column-headers) (oversized table fallback drops headers). |
| **AC-4** (Metadata end-to-end & workspace-scoped deterministic IDs) | **Pass (minor hardening)** | `heading` and `heading_path` propagate from `TextChunk` → `_chunk_payload` → Qdrant → `DenseRetriever`; workspace isolation confirmed live (`0` cross-workspace hits); deterministic `chk_*` IDs verified. Minor invariant gap in [F-7](#f-7-minor--textchunk-allows-contradictory-heading-metadata-and-retriever-skips-payload-checks). |
| **AC-5** (Config-driven selection & fingerprint invalidation) | **Pass (production)** | `Settings.ingestion.chunking`, `Container._resolve_chunker`, and `index_fingerprint` invalidation verified both offline and live across `heading (1000/100, ctx=1)` → `fixed` → `heading (400/100)` → `heading (ctx=0)`. |
| **AC-6** (Retrieval eval harness & live baseline) | **Partial** | `retrieval_dense_v0.json` is untouched, `--chunker` works, and live `retrieval_heading_v1.json` results reproduce cleanly. **Gap:** eval CLI/runner ignore `Settings.ingestion.chunking` ([F-3](#f-3-major--eval-cli-and-runner-ignore-production-chunking-settings)) and provenance omits `ctx`/identity ([F-8](#f-8-minor--eval-provenance-misses-context-flag-and-baseline-tests-skip-chunker-parity)). |
| **AC-7** (Verification & living docs) | **Partial** | Offline CI gates and live TEI/Qdrant/Postgres/LLM suites pass, but living docs mark Task 3.12 `Done` prematurely, have stale verification numbers ([F-4](#f-4-minor--sdd-docs-mark-task-312-done-prematurely-and-carry-stale-verification-counts)), and Design §8.5 still describes unbuilt Task 4.9/5.1 behavior ([F-5](#f-5-minor--sdd-design-85-claims-unimplemented-arabic-normalization-and-bm25)). |

---

## 4. Live & Online End-to-End Validation Evidence

All live checks were executed by `antigravity` (`ctx_e6db3d892bb6` + `ctx_4a16bd61303a`) against live Docker services (`postgres:16` with migrations `0001`–`0004`, `qdrant:v1.18.0`, `mock-backend`, and `tei-cpu:cpu-1.10` reusing cached volume `felops_teidata` — ONNX weights loaded in `0.0029s`/`0.0035s` with **zero redownload**) plus live `deepseek/deepseek-flash` via `/media/gamal/D/materials/Ai/NLP/felops/.env` (without exposing secrets). All temporary processes, Postgres test rows, and Qdrant test points were cleaned up afterward.

### 4.1 Scenario 1 — Live Retrieval Eval (`BAAI/bge-m3` + Live Qdrant)

Live `uv run python -m evals.retrieval --chunker heading --compare evals/baselines/retrieval_dense_v0.json` (`34.18s`) vs `--chunker fixed --compare evals/baselines/retrieval_heading_v1.json` (`27.89s`), leaving **zero** `felops_eval_*` collections in Qdrant:

| Slice (`n`) | Doc R@1 (`v0 → v1`) | Doc R@3 (`v0 → v1`) | Doc MRR (`v0 → v1`) | Sec R@1 (`v0 → v1`) | Sec R@3 (`v0 → v1`) | Sec MRR (`v0 → v1`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `en_on_en` (20) | `0.850 → 0.950` | `1.000 → 1.000` | `0.925 → 0.975` | `0.800 → 0.900` | `1.000 → 1.000` | `0.900 → 0.950` |
| `ar_on_en` (20) | `0.950 → 1.000` | `1.000 → 1.000` | `0.975 → 1.000` | `0.850 → 0.900` | `1.000 → 1.000` | `0.925 → 0.942` |
| `ar_on_ar` (20) | `1.000 → 1.000` | `1.000 → 1.000` | `1.000 → 1.000` | `0.800 → 0.900` | **`1.000 → 0.950`** | `0.900 → 0.938` |
| `en_on_ar` (20) | `0.950 → 1.000` | `1.000 → 1.000` | `0.975 → 1.000` | `0.800 → 0.850` | `1.000 → 1.000` | `0.892 → 0.917` |
| `ar_variants_on_ar` (12) | `0.917 → 1.000` | `1.000 → 1.000` | `0.958 → 1.000` | `0.667 → 0.833` | **`1.000 → 0.833`** | `0.833 → 0.871` |
| `ar_variants_on_en` (12) | **`0.917 → 0.833`** | `0.917 → 1.000` | **`0.938 → 0.903`** | **`0.750 → 0.667`** | `0.917 → 1.000` | **`0.854 → 0.806`** |
| `same_language` (40) | `0.925 → 0.975` | `1.000 → 1.000` | `0.963 → 0.988` | `0.800 → 0.900` | `1.000 → 0.975` | `0.900 → 0.944` |
| `cross_lingual` (40) | `0.950 → 1.000` | `1.000 → 1.000` | `0.975 → 1.000` | `0.825 → 0.875` | `1.000 → 1.000` | `0.908 → 0.929` |
| `corpus_en` (40) | `0.900 → 0.975` | `1.000 → 1.000` | `0.950 → 0.988` | `0.825 → 0.900` | `1.000 → 1.000` | `0.912 → 0.946` |
| `corpus_ar` (40) | `0.975 → 1.000` | `1.000 → 1.000` | `0.988 → 1.000` | `0.800 → 0.875` | `1.000 → 0.975` | `0.896 → 0.927` |
| **`overall` (80)** | **`0.938 → 0.988`** | `1.000 → 1.000` | **`0.969 → 0.994`** | **`0.812 → 0.887`** | **`1.000 → 0.988`** | **`0.904 → 0.936`** |
| `ar_variants` (24) | `0.917 → 0.917` | `0.958 → 1.000` | `0.948 → 0.951` | `0.708 → 0.750` | `0.958 → 0.917` | `0.844 → 0.838` |

*(All `Recall@5` scores across every slice are `1.000` in both runs; live metrics matched committed `evals/baselines/retrieval_heading_v1.json`.)*

### 4.2 Scenario 2 — Live Multi-Format HTTP Ingestion, Qdrant Payloads & Isolation

All sources submitted via `POST /workspaces/ws_review_169/knowledge-sources` (`202`) reached `status=ready`:

- **Structured EN/AR/PDF/DOCX/URL fixtures (`20` Qdrant points total):**
  - `1001` `shipping-delivery.txt` (`6` chunks): e.g. `heading="Shipping fees"`, `heading_path=["Shipping & Delivery Policy", "Shipping fees"]`, `text` starts with `# Shipping & Delivery Policy\n## Shipping fees\n\n- Standard delivery is free...` (heading stripped from body).
  - `1002` `shipping-delivery.ar.txt` (`6` chunks): e.g. `heading="رسوم الشحن"`, `heading_path=["سياسة الشحن والتوصيل", "رسوم الشحن"]`, Arabic diacritics preserved untouched.
  - `1003` `sample-policy.pdf` (`2` chunks): e.g. `heading="Delivery Tiers"`, `heading_path=["Dar Nour Shipping Policy", "Delivery Tiers"]` containing GFM table `| Express | 25 SAR |`.
  - `1004` `sample-policy.docx` (`3` chunks): e.g. `heading="Return Steps"`, `heading_path=["Eligibility Rules", "Return Steps"]` with numbered list, GFM table, and image omission blockquote.
  - `1005` `sample-page.html` (`3` chunks): e.g. `heading="Processing Windows"`, `heading_path=["Returns & Refunds Policy", "Processing Windows"]` with GFM table + text.
- **Headingless document (Round 2 `plain-notes.txt`, `source_id=2002`):** reached `ready` (`1` chunk); Qdrant payload had **no** `heading` or `heading_path` keys, **no** `#` prefix, and **no** `plain-notes.txt` injection (`text` verbatim: `'Dar Nour warehouse dispatch cutoff is 14:00 local time.\nStandard delivery applies to orders across the UAE and GCC.'`).
- **Heading-only document (Round 2 `headings-only.md`, `source_id=2003`, input `'# Top Level\n## Empty Child\n### Leaf Only\n'`):** reached `ready` (not `failed`/`empty_content`) with `1` fallback leaf chunk (`heading="Leaf Only"`, `heading_path=["Top Level", "Empty Child", "Leaf Only"]`, `text="# Top Level\n## Empty Child\n### Leaf Only"`).
- **Workspace isolation (`ws_other_169`):** direct Qdrant scroll returned `0` points; `DenseRetriever` returned `0` hits (while `ws_review_169` returned `3` relevant hits).

### 4.3 Scenario 3 — Live End-to-End Chat via DeepSeek Flash (`deepseek/deepseek-flash`)

Three live customer conversations ran through `POST /workspaces/ws_review_169/conversations/{id}/messages` + SSE `/events` (including `Last-Event-ID: 0` replay):

1. **English (`conv_review_en`):** *"What are the shipping fees for orders below AED 250, and how many delivery attempts does the carrier make?"*
   - Retrieved `5` chunks (`#1` `shipping-delivery.txt` `Shipping fees` score `0.6993`; `#3` `Delivery attempts` score `0.5835`).
   - DeepSeek Flash answered accurately (`25 AED`, `15 AED` COD, `40 AED` remote-area, `two attempts on separate business days`) and cited both exact section chunks (`chk_aadd9cbd...`, `chk_deb8abe1...`).
2. **Arabic (`conv_review_ar`):** *"كم رسوم الشحن للطلبات الأقل من 250 درهم؟ وكم محاولة توصيل تقوم بها شركة الشحن؟"*
   - Retrieved `5` chunks (`#1` `shipping-delivery.ar.txt` `رسوم الشحن` score `0.6511`; `#4` `محاولات التوصيل` score `0.5643`).
   - DeepSeek Flash answered accurately in Arabic (`25 د.إ`، `محاولتَي توصيل في يومَي عمل مختلفين`) and cited both Arabic section chunks.
3. **HTML + PDF (`conv_review_html_pdf`, Round 2):** *"What are the return processing windows and fees for Dubai & Sharjah vs other UAE Emirates, and what is the Express delivery tier cost?"*
   - Retrieved `#1` `sample-page.html` `Processing Windows` (`0.7296`) and `#2` `sample-policy.pdf` `Delivery Tiers` (`0.5841`).
   - DeepSeek Flash accurately synthesized both sources (`Dubai & Sharjah: 2 business days, free`; `Other UAE Emirates: 4 business days, 25 AED`; `Express tier: 25 SAR`) and cited both `sample-page.html` and `sample-policy.pdf`.

### 4.4 Scenario 4 — Dedupe, Config Flips, Adversarial Markdown & Live Pytest Suites

- **Dedupe (`source_id=1001`):** re-submitting with identical config returned `ready`, `chunks=6`, identical `index_fingerprint` (`8f719ed9...`), and identical Qdrant point UUIDs.
- **Live Config Flips (`shipping-delivery.txt`):**

| Config State | `index_fingerprint` (prefix) | Chunks | Qdrant `text` & Metadata Behavior |
| --- | --- | ---: | --- |
| `heading`, `1000/100`, `ctx=1` (default) | `8f719ed9...` | 6 | `# Title\n## Section` prefixes + `heading` & `heading_path` present |
| `fixed`, `1000/100` | `84229350...` (invalidated) | 3 | Raw 1000-char slices (`[0:1000]`, `[900:1900]`, `[1800:2159]`), **no** `heading`/`heading_path` |
| `heading`, `400/100`, `ctx=1` | `82dfe260...` (invalidated) | 9 | Split long sections with repeated `# Title\n## Section` prefixes + metadata |
| `heading`, `1000/100`, **`ctx=0`** (Round 2) | `0250aa9e...` (invalidated) | 6 | **No** `#` prefixes in `text`, while **`heading` & `heading_path` metadata stayed intact** |

- **Adversarial Markdown (`ws_review_adv`, `chunk_size=250`, `chunk_overlap=100`):**
  - `31` chunks indexed and retrieved cleanly (`order #1042` rank #1 `0.6710`, `Product-20` rank #1 `0.6362`); GFM table repeated its 2-line header across all `25` row splits; `#1042` and `# comment` inside code were not treated as headings; `# Trailing Empty` emitted no empty chunk.
  - **Live bug confirmation:** both `code -> text` (`chunk 4/31`) and a dedicated `table -> text` test (`chunk 1/3`) leaked trailing structural fragments into the following text chunk (detailed in **F-1** below).
- **Live `pytest` Suites:**
  - `tests/integration/test_retrieval_eval_live.py`, `test_ingestion_qdrant.py`, `test_knowledge_sources_live.py`: **`10 passed` in `36.14s`** (`0` failed, `0` skipped).
  - `tests/unit/adapters/test_litellm_live.py` (using `deepseek/deepseek-flash`): **`13 passed` in `13.90s`** (`0` failed, `0` skipped).

---

## 5. Detailed Findings (Ranked: Major → Minor → Informational)

### F-1 [Major] — Cross-block overlap leaks broken code fences, headerless table rows, and image captions into prose

- **Where:**
  - [heading_chunker.py#L500-L531](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/adapters/ingestion/heading_chunker.py#L500-L531) (`_compute_overlap_start`)
  - [heading_chunker.py#L562-L569](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/adapters/ingestion/heading_chunker.py#L562-L569) and [heading_chunker.py#L585-L597](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/adapters/ingestion/heading_chunker.py#L585-L597) (`_pack_and_split_section`)

- **What is happening (in simple words):**
  When packing blocks inside one section, `_compute_overlap_start` checks the type of the **next** block (`next_block.kind in {"table", "code"}`) so it won't overlap into a table or code block. However, it **forgets to check the previous block** that just ended! So when a code block, table, or image-caption block finishes and the *next* block is a normal paragraph (`"text"`), the chunker rewinds up to `effective_overlap` characters back into the tail of that code block, table, or image caption and glues those leftover lines onto the start of the paragraph chunk.

- **Concrete illustrations (observed live in Qdrant + unit probe):**
  1. **Live Qdrant `code -> text` (`chunk_size=250`, `chunk_overlap=100`):**
     - `chunk 3/31` (`chars=[287:392]`) held the intact code block:
       ````markdown
       # Main Guide
       ## API Reference
       ### Code Example

       ```python
       # comment inside code should NOT split or become a heading
       def get_order():
           return "ok"
       ```
       ````
     - **Actual `chunk 4/31` (`chars=[377:568]`):** starts mid-code-block with an **unmatched closing fence** before the paragraph:
       ````markdown
       # Main Guide
       ## API Reference
       ### Code Example

       return "ok"
       ```

       After the code block comes an immediate paragraph that overlaps with chunk_overlap=100...
       ````
  2. **Live Qdrant `table -> text` (`chunk_size=250`, `chunk_overlap=100`):**
     - `chunk 0/3` (`chars=[26:240]`) held the full 4-row table (`| Tier | Region | Price | Lead Time | ...`).
     - **Actual `chunk 1/3` (`chars=[169:394]`):** drags the last two data rows **without any header or `| --- |` separator**:
       ```markdown
       # Pricing
       ## Tier Table

       | Express | UAE | 40 AED | 1 day |
       | Priority | GCC | 75 AED | 4 days |

       After the pricing table comes an immediate explanatory paragraph...
       ```
  3. **Code probe `image -> text` (`chunk_size=28`, `chunk_overlap=6`):**
     - Input: `"![alt](x.png)\n> caption\n\nNext para"`
     - **Actual chunk 2:** `'aption\n\nNext para'` (half a word + missing image URL and `>` blockquote marker).
  - **Expected:** Chunk 2/4/1 should start cleanly at the beginning of `"After the ..."` / `"Next para"` (unless the *entire* previous structural block fits inside the overlap budget).

- **Why it matters:**
  Stored chunks contain invalid Markdown (unclosed `` ``` `` fences, orphan pipe rows without column headers, broken image captions). That pollutes vector embeddings and feeds confusing partial syntax to the LLM reasoner.

- **How to fix it (in simple words):**
  Pass the previous block's kind (or whether the previous chunk ended inside a `code`, `table`, or `image` block) into `_compute_overlap_start`. If the previous block was `code`, `table`, or `image`, **skip character-level overlap** and start cleanly at `next_block.start` (only carry a previous block if the *entire* block fits, or simply don't overlap across non-prose blocks).

---

### F-2 [Major] — Oversized GFM table fallback drops repeated column headers

- **Where:**
  - [heading_chunker.py#L445-L497](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/adapters/ingestion/heading_chunker.py#L445-L497) (`_split_table`), specifically [L466-L468](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/adapters/ingestion/heading_chunker.py#L466-L468) and [L490-L495](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/adapters/ingestion/heading_chunker.py#L490-L495)

- **What is happening (in simple words):**
  `_split_table` is supposed to repeat the 2-line table header (`| Col A | Col B |\n| --- | --- |`) on continuation chunks whenever the header fits comfortably (`<= body_budget // 2`). However:
  1. If **even the very first data row** doesn't fit together with the header (`first_end_row == 0` at `L466`), `_split_table` immediately gives up and sends the *whole table* to `_split_span` (generic text splitting).
  2. If a **later row** is too long for `avail` (`L490`), it also calls `_split_span` on that single row without prepending the repeated header.
  In both cases, continuation chunks become raw headerless table rows even when the 2-line table header easily fits in `body_budget // 2`.

- **Concrete illustration (reproduced via `HeadingAwareChunker`):**
  - Input: `text = "|A|B|\n|---|---|\n|1|abcdefghijklmnopqrstuvwxyzabcdef|"` (`header_prefix` = 15 chars, data row = 36 chars).
  - With `chunk_size=40` (`body_budget=40`, so `15 <= 40 // 2` — header fits!):
    - **Actual output:**
      - Chunk 0: `'|A|B|\n|---|---|'` (a header-only chunk!)
      - Chunk 1: `'|1|abcdefghijklmnopqrstuvwxyzabcdef|'` (the data row **without** `|A|B|\n|---|---|`, even though `15 + 1 + 36` doesn't fit together so the row needed splitting or header-aware handling — and for multi-row tables where row 1 is slightly long, *all* remaining rows lose their header!).
  - With `chunk_size=32`:
    - **Actual output:** `'|A|B|\n|---|---|'`, `'|1|abcdefghijklmnopqrstuvwxyzabc'`, `'def|'` (row chopped mid-word with no headers on any data chunk).

- **Why it matters:**
  Retrieval returns table rows without column headers (e.g., `| 25 AED | 4 days |` with no idea what column is what), hurting answer accuracy on tables with wide cells.

- **How to fix it (in simple words):**
  Don't jump straight out of `_split_table` to raw `_split_span` for the whole table when `first_end_row == 0` or a row exceeds `avail`. Instead, check `repeat_header` first: if the header fits (`len(header_prefix) <= body_budget // 2`), split the oversized row into slices of size `body_budget - len(header_prefix) - 1` and prepend `header_prefix` to each slice (keeping `char_start`/`char_end` pointing to the original row slice in the source text). Only drop the header if the header itself doesn't fit in `body_budget // 2`. Also avoid emitting an orphan header-only chunk (`|A|B|\n|---|---|`) when the first row itself has to be split with the header!

---

### F-3 [Major] — Eval CLI and runner ignore production chunking settings

- **Where:**
  - [evals/retrieval/cli.py#L116-L136](file:///home/gamal/orca/workspaces/felops/review-pr-169/evals/retrieval/cli.py#L116-L136), [L157-L168](file:///home/gamal/orca/workspaces/felops/review-pr-169/evals/retrieval/cli.py#L157-L168), [L347-L354](file:///home/gamal/orca/workspaces/felops/review-pr-169/evals/retrieval/cli.py#L347-L354)
  - [evals/retrieval/runner.py#L222-L228](file:///home/gamal/orca/workspaces/felops/review-pr-169/evals/retrieval/runner.py#L222-L228)

- **What is happening (in simple words):**
  Production (`Container` via `_resolve_chunker` in `src/felops/app/container.py#L86-L100`) reads `Settings.ingestion.chunking` (`strategy`, `chunk_size`, `chunk_overlap`, `include_heading_context`). By contrast, `evals/retrieval/cli.py` loads `Settings()` for TEI and Qdrant URLs, **ignores `resolved_settings.ingestion.chunking`**, hardcodes `--chunker` default to `"heading"`, and builds `HeadingAwareChunker()` or `FixedSizeChunker()` with hardcoded `1000/100/True` defaults.

- **Concrete illustration (empirically verified with env overrides):**
  ```text
  Env overrides set:
    INGESTION__CHUNKING__STRATEGY=heading
    INGESTION__CHUNKING__CHUNK_SIZE=500
    INGESTION__CHUNKING__CHUNK_OVERLAP=50
    INGESTION__CHUNKING__INCLUDE_HEADING_CONTEXT=false

  Production (_resolve_chunker):
    HeadingAwareChunker -> "heading-v1:size=500:overlap=50:ctx=0"

  Eval CLI (_resolve_eval_chunker):
    HeadingAwareChunker -> "heading-v1:size=1000:overlap=100:ctx=1"  (IGNORES ALL 3!)
  ```
  Even setting `INGESTION__CHUNKING__STRATEGY=fixed` still runs `HeadingAwareChunker()` in `python -m evals.retrieval` because `--chunker` defaults to `"heading"`.

- **Why it matters:**
  Anyone tuning chunk size, overlap, strategy, or context flags via `config/default.yaml` or `INGESTION__CHUNKING__*` and running `python -m evals.retrieval` will silently evaluate the wrong settings instead of what production actually runs. (Note: the committed `retrieval_heading_v1.json` baseline itself is unaffected because its settings match the defaults.)

- **How to fix it (in simple words):**
  Change `--chunker` default to `None` (meaning "use `settings.ingestion.chunking.strategy`"), and resolve the chunker from `resolved_settings.ingestion.chunking` inside `run_live_eval` when `chunker is None` (using the selected `--chunker` strategy override if given, while still taking `chunk_size`, `chunk_overlap`, and `include_heading_context` from `resolved_settings.ingestion.chunking`). Add unit tests verifying `INGESTION__CHUNKING__*` overrides flow through the eval CLI.

---

### F-4 [Minor / SDD] — Living SDD docs mark Task 3.12 `Done` prematurely and carry stale verification counts

- **Where:**
  - [docs/project-context.md#L14](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/project-context.md#L14), [L275-L279](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/project-context.md#L275-L279), [L332](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/project-context.md#L332), [L347](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/project-context.md#L347)
  - [docs/work/3.12-heading-aware-chunking/brief.md#L3](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/brief.md#L3)
  - [docs/work/3.12-heading-aware-chunking/plan.md#L3](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/plan.md#L3), [L99](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/plan.md#L99), [L103](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/plan.md#L103), [L107](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/plan.md#L107)
  - [evals/README.md#L130](file:///home/gamal/orca/workspaces/felops/review-pr-169/evals/README.md#L130)

- **What is happening (in simple words):**
  1. `docs/project-context.md` explicitly states at lines `277–279`: *"Done is a closed issue with a merged PR; In review is an open PR."* Yet line `347` marks Task 3.12 `Done` with PR `–` (missing `[#169]`), and line `332` counts `ten done`, even though PR `#169` and Issue `#43` are still open.
  2. `brief.md#L3`, `plan.md#L3`, `plan.md#L99`, and `evals/README.md#L130` likewise say `Done` / `complete` without referencing `#169` or awaiting merge.
  3. After merging `origin/dev` into this branch (`c97811b`), `plan.md#L107` still lists older counts (`182` files in `lint-imports` and `2641 passed` tests), whereas on current `HEAD` (`c97811b`) the real numbers are `183` files (`928` dependencies) and `2738 passed, 34 skipped, 49 deselected`.
  4. `plan.md#L103` summarizes the `-0.012` `overall` `Recall@3` drop generally, without noting the single `qa-006::ar_on_ar` shift or the two `ar_variants` shifts (`ar_variants_on_en` `docR@1` `0.917 -> 0.833`, `ar_variants_on_ar` `secR@3` `1.000 -> 0.833`).

- **How to fix it (in simple words):**
  Before merging PR `#169`, update `docs/project-context.md` (`In review` + link `[#169]`, `nine done, one in review`, date `18 December 2026` — or flip to `Done [#169]` immediately in the merge commit), update `brief.md` / `plan.md` to cite `#169` and current `HEAD` verification counts (`183` files, `2738 passed`), and note the `qa-006::ar_on_ar` + `ar_variants` context cleanly.

---

### F-5 [Minor / SDD] — Design §8.5 claims unimplemented Arabic normalization and BM25

- **Where:**
  - [docs/new_version/ai_system_design_and_architecture.md#L579](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/new_version/ai_system_design_and_architecture.md#L579)

- **What is happening (in simple words):**
  PR #169 updated line `579` of the architecture doc to describe `HeadingAwareChunker`, but left this sentence inside the paragraph as if it already exists today: *"Arabic text is normalized (diacritics, alef/yā variants) before the BM25 leg."* In reality, Arabic normalization is Task `4.9` and BM25 is Task `5.1` — neither is built yet, and `brief.md#L21-L23` explicitly lists both as non-goals for Task 3.12.

- **How to fix it (in simple words):**
  Rewrite that sentence on line `579` to clearly mark it as upcoming work, e.g.: *"Arabic text normalization (diacritics, alef/yā variants; Task 4.9) and hybrid BM25 retrieval (Task 5.1) are planned next."*

---

### F-6 [Minor] — Overlap snapping can start mid-word before an image-caption block

- **Where:**
  - [heading_chunker.py#L382-L406](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/adapters/ingestion/heading_chunker.py#L382-L406) (`_snap_overlap_start`), specifically line [406](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/adapters/ingestion/heading_chunker.py#L406), called from [L528-L531](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/adapters/ingestion/heading_chunker.py#L528-L531)

- **What is happening (in simple words):**
  When `_snap_overlap_start` looks for a clean newline or space between the overlap target and the end of the previous chunk and finds none (because it landed inside the final word), line `406` falls back to returning `raw_next` directly. That cuts a word in half and sticks the word tail onto the next chunk.

- **Concrete illustration:**
  - Input (`chunk_size=30, chunk_overlap=6`): `"Intro text sentence.\n\n![x](i)\n> cap"`
  - **Actual Chunk 2:** `'tence.\n\n![x](i)\n> cap'` (starts with `'tence.'`, half of `'sentence.'`).
  - **Expected:** `'sentence.\n\n![x](i)\n> cap'` (if it fits) or no prose overlap (`'![x](i)\n> cap'`).

- **How to fix it (in simple words):**
  When `_snap_overlap_start` finds no newline or whitespace boundary after `raw_next` in `_compute_overlap_start`, search slightly backward for the previous whitespace (if `next_block.end - snapped <= body_budget`), or skip the overlap for that transition instead of slicing mid-word.

---

### F-7 [Minor] — `TextChunk` allows contradictory heading metadata and retriever skips payload checks

- **Where:**
  - [src/felops/domain/ingestion.py#L126-L141](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/domain/ingestion.py#L126-L141) (`TextChunk.validate_bounds`)
  - [src/felops/services/ingestion/pipeline.py#L96-L100](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/services/ingestion/pipeline.py#L96-L100) (`_chunk_payload`)
  - [src/felops/services/retrieval/dense.py#L49-L51](file:///home/gamal/orca/workspaces/felops/review-pr-169/src/felops/services/retrieval/dense.py#L49-L51) (`_to_chunk`)

- **What is happening (in simple words):**
  1. `TextChunk` rejects blank items inside `heading_path`, but never checks that `heading` matches `heading_path[-1]` when `heading_path` is non-empty, and also accepts empty string `heading=""`.
  2. `DenseRetriever._to_chunk` copies `heading` and `heading_path` straight out of Qdrant payloads without validating their types (`heading` could be an `int`, or `heading_path` could be a string `"not-a-list"` or contain blanks `["" , 1]` in legacy/corrupted points).

- **Concrete illustration:**
  - `TextChunk(id="i", text="body", chunk_index=0, total_chunks=1, char_start=0, char_end=4, heading="Other", heading_path=("Parent", "Leaf"))` **succeeds**, and `_chunk_payload` writes `'heading': 'Other'` alongside `'heading_path': ['Parent', 'Leaf']`.
  - A Qdrant hit with `payload={"text": "body", "source_id": "s", "heading": 42, "heading_path": "not-a-list"}` produces `RetrievedChunk.metadata == {'heading': 42, 'heading_path': 'not-a-list'}`.

- **How to fix it (in simple words):**
  In `TextChunk.validate_bounds`, require that when `heading_path` is non-empty and `heading` is provided, `heading == heading_path[-1]` (and reject blank `heading`, or strip/reject `""`), while keeping `heading` without `heading_path` valid for older callers. In `DenseRetriever._to_chunk`, normalize/drop malformed `heading` (non-empty `str` only) and `heading_path` (list/tuple of non-blank `str` only) and add a unit test.

---

### F-8 [Minor / Tests & Provenance] — Eval provenance omits `ctx`/identity, baseline tests skip fixture parity, and live test hardcodes `== 4`

- **Where:**
  - [evals/retrieval/schema.py#L186-L199](file:///home/gamal/orca/workspaces/felops/review-pr-169/evals/retrieval/schema.py#L186-L199) (`EvalProvenance`)
  - [tests/unit/evals/test_baseline.py#L169-L187](file:///home/gamal/orca/workspaces/felops/review-pr-169/tests/unit/evals/test_baseline.py#L169-L187) (`test_baseline_hit_headings_match_chunker`)
  - [tests/integration/test_knowledge_sources_live.py#L669](file:///home/gamal/orca/workspaces/felops/review-pr-169/tests/integration/test_knowledge_sources_live.py#L669)

- **What is happening (in simple words):**
  1. `EvalProvenance` records `chunker`, `chunk_size`, and `chunk_overlap`, but not `include_heading_context` or `chunker_identity`. So a `ctx=0` eval report looks identical in provenance metadata to a `ctx=1` report.
  2. `test_baseline_hit_headings_match_chunker` only checks that every `v1` hit `heading` is a non-empty string (`bool(hit.heading.strip())`)—it does not verify those headings or chunk counts actually match running `HeadingAwareChunker` on the `fixtures/` docs.
  3. `test_knowledge_sources_live.py#L669` changed `rechunked["chunks"] > 1` to hardcoded `assert rechunked["chunks"] == 4`, which is brittle if fixture text or minor splitter details change.

- **How to fix it (in simple words):**
  Add optional `include_heading_context: bool | None = None` / `chunker_identity: str | None = None` fields to `EvalProvenance` (optional keeps `v0` JSON loadable under `schema_version=1`); add an offline parity check in `test_baseline.py` that chunks the EN/AR fixtures and checks `chunks_per_doc` + real headings; and relax `== 4` in `test_knowledge_sources_live.py#L669` back to checking `rechunked["chunks"] > 1` (and matching Qdrant point count + different count/fingerprint from the initial run).

---

### F-9 [Informational] — Expected retrieval rank trade-offs (`-0.012` `Recall@3`) & trailing empty headings

1. **Exact root cause of `-0.012` `overall` section `Recall@3` (`1.000 → 0.988`) and `ar_variants` shifts:**
   - Not a scoring or baseline bug (`Recall@5` stays `1.000` on every single slice).
   - Across the 80 canonical queries, **only one query** (`qa-006::ar_on_ar`, *"هل يمكنني إرجاع خزانة تم تجميعها؟"*, gold section `المنتجات غير القابلة للإرجاع` in `returns-refunds`) dropped out of top-3 section recall:
     - Under `fixed-v0`, chunk `0..1000` mashed 4 sections together, so the giant blob ranked **#2** (`0.5403`) and counted as a section hit.
     - Under `heading-v1`, the exact gold section (`chk_3eb1...`, `المنتجات غير القابلة للإرجاع`) ranked **#4** (`0.5438`) behind three other `returns-refunds` chunks (`0.5602`, `0.5521`, `0.5490`)—a tiny `0.0052` score gap behind rank #3, while rank #1 mentioned *"لا تجمّع الأثاث التالف قبل التواصل معنا"*.
   - Separately, in `ar_variants` (not part of `overall`): `qa-005#var-1` (heavily diacritized Arabic, rank `2 -> 4` on AR / `1 -> 3` on EN) and `qa-006#var-1` (rank `2 -> 5` on AR) dipped because raw diacritics without Arabic normalization (Task `4.9`) hurt tiny single-section embeddings, partly offset by `qa-003#var-1` improving (`2 -> 1` AR, `4 -> 3` EN) and `qa-007#var-1` (`2 -> 1`).
2. **Trailing / middle empty leaf headings in mixed documents:**
   - In `# A\nBody\n# B` or `# A\nBody A\n## Empty\n## Live\nBody Live`, `# B` and `## Empty` emit no chunks because fallback heading-only chunks are emitted only when the *entire* document has no body text. This matches the explicit design choice in [plan.md#L22](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/plan.md#L22) and `#L50` (`"do not emit empty parent-heading chunks... fallback to heading chunks only if the entire doc has zero body text"`). No action required unless product wants empty leaf headings indexed.

---

## 6. SDD & Documentation Sync Checklist (Before Merging PR #169)

- [x] Update [docs/project-context.md#L347](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/project-context.md#L347) and `#L332` / `#L14` / `#L275` so Task `3.12` cites `[#169](https://github.com/FelOps-platform/felops-ai/pull/169)` and follows the table's `In review` vs `Done` rule.
- [x] Update [brief.md#L3](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/brief.md#L3), [plan.md#L3](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/work/3.12-heading-aware-chunking/plan.md#L3), `#L99`, `#L103`, `#L107`, and [evals/README.md#L130](file:///home/gamal/orca/workspaces/felops/review-pr-169/evals/README.md#L130) with PR `#169`, accurate post-merge verification counts (`183` files, `2738 passed` → `2768 passed`), and exact `qa-006::ar_on_ar` / `ar_variants` notes (refreshed after fixing `F-1`–`F-8`).
- [x] Update [ai_system_design_and_architecture.md#L579](file:///home/gamal/orca/workspaces/felops/review-pr-169/docs/new_version/ai_system_design_and_architecture.md#L579) so Task `4.9` (Arabic normalization) and Task `5.1` (BM25) are marked as planned rather than active.

---

## 7. Offline CI Gates, Confirmed Invariants & Coverage Gaps

### Observed Offline Checks on `HEAD` (`c97811b`)

| Gate | Command | Observed Result |
| --- | --- | --- |
| Lint | `uv run ruff check .` | `All checks passed!` (exit 0) |
| Layer contracts | `uv run lint-imports` | `Analyzed 183 files, 928 dependencies. Contracts: 7 kept, 0 broken.` (exit 0) |
| Compose config | `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet` | Exit 0 (valid) |
| Agent harness | `bash bin/check-agent-workflow.sh` | `Agent harness: canonical layout, thin adapters, hook wiring and tracked files passed.` (exit 0) |
| Targeted PR suites | `uv run pytest -m "not live"` *(PR-touched unit + integration suites)* | `656 passed, 2 skipped, 2 deselected in 17.07s` |
| Baseline tests | `uv run pytest -m "not live" tests/unit/evals/test_baseline.py -q` | `48 passed in 0.71s` |
| Full offline suite | `uv run pytest -m "not live"` | `2738 passed, 34 skipped, 49 deselected in 48.29s` |
| Git diff whitespace | `git diff origin/dev..HEAD --check` | Exit 0 (clean) |

### Confirmed Invariants (Proved Working)
- **ATX parser & fences:** 0–3 leading spaces parsed; 4 spaces/tab ignored; closing `#` stripped while preserving `C#` / `Title\##` / `Title###`; `#1042`, `#tag`, `> # Foo`, and `---`/`===` ignored; `` ``` `` / `~~~`, longer fences, invalid backtick info strings, unclosed EOF fences, CRLF/lone-CR, and Arabic diacritics all handled accurately.
- **Tiny chunk sizes & progress:** `chunk_size` down to `1, 5, 10, 20, 30` with long headings completed without hangs, kept `len(chunk.text) <= chunk_size`, and kept `0 <= char_start < char_end <= len(text)`.
- **400-case fuzz check (`opencode`):** 400 randomized Markdown docs across sizes `1..300` passed length, span, non-blank, and source containment invariants.
- **Layering & shared contract:** `docs/new_version/ai-service-contract.md`, `mocks/`, `uv.lock`, and `evals/baselines/retrieval_dense_v0.json` all have `0`-byte diffs.

### Remaining Coverage Gaps
- **Scanned / Vision-OCR PDF & DOCX flows:** `INGESTION__VISION__*` was unset in the host `.env`, so live testing covered digital PDF/DOCX/HTML/TXT extraction and the `[Image omitted: vision model not configured]` placeholder, not live Vision-LLM OCR output fed into `HeadingAwareChunker`.
- **Re-running live eval after fixing `F-1`/`F-2`:** If fixes to `F-1`/`F-2` alter any chunk boundaries on fixtures, `evals/baselines/retrieval_heading_v1.json` should be re-captured on the clean fix commit before merging `#169`.

---

## 8. Fix & Resolution Log (`run_5152dcf87529`)

### Phase 1 — Fix Assignments (Disjoint File Ownership)

| Worker (`--agent`) | Findings Assigned | Task / Dispatch IDs | Status | Report Path |
| --- | --- | --- | --- | --- |
| `codex` | `F-1`, `F-2`, `F-6`, `F-7` (chunker overlap, table splitting, domain `TextChunk`, retriever validation + unit tests) | `task_b65f48db5daa` (`ctx_7daf46d2ed3f`) → Round 2: `task_9f4bb30afb96` (`ctx_54641532585f`) | **Reviewed & Accepted** | `scratch/fix-report-codex.md` |
| `opencode` | `F-3`, `F-4`, `F-5`, `F-8` (eval CLI/runner settings wiring, `EvalProvenance`, baseline parity test, live test `== 4` relaxation, SDD living docs + §8.5) | `task_2281800812bd` / `ctx_1b283cc65a4e` | **Reviewed & Accepted** | `scratch/fix-report-opencode.md` |
| `antigravity` (Phase 2) | Live re-validation + baseline refresh (`Checks A–D` + `23/23` live pytest) on Commit `95194c0` | `task_a612f113444a` / `ctx_5b5321939378` | **Reviewed & Accepted** | `/tmp/fix-report-agy-live.md` |
| `antigravity` (Phase 3) | Independent fresh-eyes review of full PR `origin/dev..34ada76` (`AC-1`–`AC-7`, `F-1`–`F-9`, 143 fuzz cases, offline CI gates) | `task_31f9bf927119` / `ctx_882df94e32f9` | **Passed (`verdict: pass`)** | `/tmp/fresh-review-pr-169.md` |

### Fix Action Log

| Timestamp (2026-12-18) | Step / Action | Actor | Status | Evidence / Outcome |
| --- | --- | --- | --- | --- |
| 22:10 | Created Orca fix run `run_5152dcf87529` and dispatched `codex` + `opencode` in parallel on disjoint files | Coordinator | Done | `ctx_7daf46d2ed3f`, `ctx_1b283cc65a4e` |
| 22:19 | Reviewed `codex` Round 1 diff (`msg_3c78063d8e86`); requested Round 2 refinements (`code/table + short text -> text` overlap floor, `int | None` narrowing, non-positional `_CITATION_METADATA_FIELDS` filter) | Coordinator | Done | `fix-followup-codex.md` sent to `ctx_7daf46d2ed3f` |
| 22:21 | Reviewed and accepted `opencode` Phase 1 fixes (`msg_24563cccfeee`, `ctx_1b283cc65a4e`): eval CLI/runner settings wiring, `EvalProvenance` fields, baseline parity tests, live test relaxation, Design §8.5 + SDD sync | Coordinator | Done | `186` eval tests, `ruff`, `lint-imports`, `check-agent-workflow` passed |
| 22:24 | Reviewed and accepted `codex` Round 2 refinements (`msg_8b18060f0cd8`, `ctx_54641532585f`) and ran full Phase 1 offline verification | Coordinator | Done | `ruff`, `lint-imports` (`7/7` across `183` files / `929` deps), Compose config, `check-agent-workflow`, `uv run pytest -m "not live"` (`2768 passed, 34 skipped, 49 deselected`) |
| 22:26 | Created clean Phase 1 Commit 1 (`95194c0`) and launched Phase 2 live re-validation & baseline refresh (`antigravity`, `ctx_5b5321939378`) | Coordinator | Done | `95194c0b34ed05c0caf812837d45e2e643348e94` |
| 22:36 | Reviewed and accepted `antigravity` Phase 2 live re-validation (`msg_873bed8a8af8`, `/tmp/fix-report-agy-live.md`); stopped Docker containers cleanly preserving `felops_teidata`, tightened `test_baseline.py` provenance assertions | Coordinator | Done | Baseline refreshed (`git_sha=95194c0`, `git_dirty=false`, `ctx=1`, `chunker_identity=heading-v1:size=1000:overlap=100:ctx=1`); live `F-1`/`F-2`/`F-3` proved fixed on Qdrant; `23/23` live pytests passed |
| 22:43 | Reviewed and accepted Phase 3 fresh-eyes review (`msg_e4de279f8915`, `ctx_882df94e32f9`, `/tmp/fresh-review-pr-169.md`); resolved the two status-line nits (`brief.md`, `plan.md`) and finalized SDD status for PR #169 merge | Coordinator | Done | `verdict: pass`, `0` blockers/majors/minors, `143/143` fuzz cases, `2768 passed`, ready for push, review & merge |

### Phase 2 Live Re-Validation Summary (`95194c0`)
- **Check A (Baseline Refresh):** `retrieval_heading_v1.json` refreshed cleanly (`git_sha=95194c0b34ed05c0caf812837d45e2e643348e94`, `git_dirty=false`, `include_heading_context=true`, `chunker_identity="heading-v1:size=1000:overlap=100:ctx=1"`), matching metrics (`overall` `docR@1=0.988`, `secR@1=0.887`, `secMRR=0.936`), zero leftover `felops_eval_*` collections.
- **Check B (`F-3` Live Env Proof):** `INGESTION__CHUNKING__CHUNK_SIZE=500`, `CHUNK_OVERLAP=50`, `INCLUDE_HEADING_CONTEXT=false` produced `30` EN / `27` AR chunks with `chunker_identity="heading-v1:size=500:overlap=50:ctx=0"`; `STRATEGY=fixed` produced `21` EN / `20` AR chunks with `chunker_identity="fixed-v0:size=500:overlap=50"` without `--chunker`.
- **Check C (`F-1` & `F-2` Fixed on Live Qdrant):** `code -> text` started cleanly at `After the code block...`; `table -> text` started cleanly at `After the pricing table...`; compound `code + short text -> text` started at `Short.`; oversized GFM table (`chunk_size=40`) emitted both row chunks prefixed with `|A|B|\n|---|---|` and zero orphan header-only chunks.
- **Check D (Live Chat + Live Suites):** EN & AR DeepSeek Flash chat succeeded with accurate citations, and `23/23` live pytest tests passed (`10` integration + `13` `test_litellm_live.py` in `40.82s`).

### Phase 3 Fresh-Eyes Review Summary (`34ada76`)
- **Independent Reviewer (`task_31f9bf927119` / `ctx_882df94e32f9`):** Returned `verdict: pass` across full PR `origin/dev..34ada76` (`0` blockers, `0` majors, `0` minors), confirming `F-1`–`F-9` and `AC-1`–`AC-7` resolved, `0`-byte diffs on protected files, `143/143` adversarial fuzz cases passed, and `2768 passed, 34 skipped, 49 deselected` offline tests + `ruff` + `lint-imports` (`7/7` across `183` files / `929` deps) + Compose config + `bin/check-agent-workflow.sh` green. Two status-line nits in `brief.md#L3` and `plan.md#L3` were finalized in Commit 3 right before pushing and merging.
