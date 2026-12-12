# Implementation plan: Pre-P3 hardening and SDD sync

- **Status:** In Progress
- **Created:** 2026-12-12 · **Task:** P0–P2 review follow-up (pre-P3) · **Issue:** None; PR pending

## 1. Goal & key decisions

Land one focused hardening PR before P3, modeled on PR #129: fix the P0–P2 routing, state, wiring, retrieval and test-hermeticity defects found in the full review, and bring the SDD docs back in line with `dev`.

- **Owning docs:** P0–P2 review report (external, 2026-12-12), [`project-context.md`](../../project-context.md), [ADR-0003](../../adr/ADR-0003-backend-executes-tool-calls.md), [ADR-0005](../../adr/ADR-0005-backend-catalog-and-effective-tools.md), [Execution Plan row 3.9](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md).
- **Code blueprints:** `orchestrator/nodes/router.py`, `domain/state.py` with `services/message_service.py` and `nodes/responder.py`, `app/container.py`, `services/ingestion/pipeline.py`, `adapters/vector/qdrant.py`, `adapters/embedding/tei.py`.
- **External assumptions:** The real Backend `GET /catalog` shape cannot be verified from this repo; H3 stays open with the Backend team.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| PR scope | Runtime and test fixes plus the SDD doc sync in one PR | Keeps the pre-P3 baseline reviewable, as PR #129 did after P0. |
| Durability and approval | Leave them to P3 (`3.1`, `3.2`, `3.4`, `3.5`, `3.6`) and P4 (`4.4`) | They need Postgres schema and shared-contract work that is already planned. |
| Docs record | One plan with delivered and deferred findings; no new ADR | The review changes no accepted decision, so an ADR would add noise. |

## 2. Contracts & pre-deploy prerequisites

### Dependencies & pre-deploy

- **New packages:** None.
- **Pre-deploy:** None. No contract, settings, Compose, Qdrant or Postgres change. H3 and M8 need Backend alignment before either contract is edited.

## 3. Technical design & invariants

- **Routing and state:** Boundary-aware Arabic/English intent matching replaces raw substring checks; `AgentState.locale` carries the request locale and breaks script-neutral ties in `responder`.
- **Tool loop:** A repeated succeeded call is answered from the prior result instead of surfacing `tool_denied`; RAG-only mode leaves `effective_tools` empty; `TextChunk.heading` is stored in the Qdrant payload and allowlisted for citations.
- **Retrieval and ingestion:** Qdrant payload indexes are ensured on pre-existing collections; TEI rejects non-finite embedding components.
- **Hygiene:** Catalog API tests ignore the developer `.env`, the dead `_resolve_connector` helper is removed, and the low-confidence fallback emits `handoff.requested`.
- **SDD docs:** `project-context`, the 2.10 work record, ADR-0003/0005 status notes, `tree.txt`, and Execution Plan row `3.9` match merged `dev` behavior.

## 4. Delivery roadmap

### Fixed in this PR

Statuses track the hardening workstream; this record ships with the PR, so the PR number is filled in when it opens.

| ID | Finding | Status |
| --- | --- | --- |
| H1 | Arabic/English substring router false positives | Done (pending PR) |
| H2 | `SubmitMessageCommand.locale` dropped before `AgentState` | Done (pending PR) |
| M1 | Catalog tests read the developer `.env` | Done (pending PR) |
| M2 | Duplicate succeeded tool call surfaces as `tool_denied` | Done (pending PR) |
| M3 | `tool.*` absent from `execution_trace` (documented; canonical `/trace` is 4.4) | Done (pending PR) |
| M4 | `effective_tools` populated when `tools_wired=False` | Done (pending PR) |
| M5 | `router.md` / `responder.md` inactive (documented until 4.7/4.1) | Done (pending PR) |
| M6 | `TextChunk.heading` missing from payload and citations | Done (pending PR) |
| L1 | Dead `_resolve_connector` helper | Done (pending PR) |
| L2 | `JobStatus.DONE` set before `message.final` is published | Done (pending PR) |
| L4 | Qdrant payload indexes skipped on pre-existing collections | Done (pending PR) |
| L5 | TEI accepts non-finite embedding components | Done (pending PR) |
| L6 | Low-confidence fallback omits `handoff.requested` | Done (pending PR) |

L3 is deferred to task 3.11 rather than delivered here.

### Deferred / not in this PR

| ID | Finding | Owner |
| --- | --- | --- |
| H3 | Backend `GET /catalog` contract alignment (7 fields vs 8, path mismatch) | Backend team |
| H4 | `3.1` / `3.5` / `3.6` durability and restart safety | P3 |
| H5 | `3.2` / `3.4` approval gate, decision and resume | P3 |
| M7 | Durable SSE replay (process-local, bounded 1000 events today) | 4.4 |
| M8 | Catalog persistence decision (in-memory today; contract §1 / design §4.3 say Postgres) | With 3.1; shared wording needs a Backend flag |
| M9 | Remaining contract endpoints (`/approvals`, `/jobs`, `/trace`, `/mode`, `/preview`, source retry/delete, webhook sender) | P3/P4 |
| L3 | Non-atomic `ImageStore` replacement on re-ingest failure | 3.11 |

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Router changes alter handoff behavior:** Covered by new boundary-matching and false-positive tests before the fix.
  - **Tool-loop change hides real authorization denials:** Only `duplicate_tool_call` is special-cased; `DENY` and `REQUIRE_APPROVAL` keep their paths.
  - **Docs claim more than the code does:** Deferred items stay explicit here and in `project-context` Known gaps.
- **Deploy order:** Standard deploy after the hardening PR merges, before P3 starts; no pre-deploy steps.
- **Rollback:** Clean `git revert`; no schema, Qdrant or persisted-data change.
