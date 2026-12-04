---
name: review-guide
description: "Use after implementing a feature or when given a branch, diff, or PR to produce a risk-ordered, human-friendly code review guide."
---

# Code Review Guide

Produce a concise, cognitive-load-aware review guide that helps a human reviewer build an accurate
mental model fast and spend their attention on the highest-risk logic rather than alphabetical diff
noise.

## 1. When to Activate & Required Inputs

Activate when asked for a review guide or walkthrough after implementing a feature/slice, or when
given a branch, commit range, working-tree diff, or PR.

Inspect primary sources directly before writing—never author a guide from memory:

1. **Diff & branch state:** `git status -sb`, `git log --oneline <base>..HEAD`, and
   `git diff --stat <base>..HEAD` (or `bash bin/diff.sh` when untracked files are present).
2. **Actual changed files:** Read the changed source files to verify exact line ranges, invariants,
   and failure paths.
3. **Intent & scope:** Read the linked spec, brief, plan (`docs/work/<slug>/`), or PR description if
   one exists.
4. **Verification evidence:** Read exact observed command/test output from the current run; never
   infer or reuse stale results.

## 2. Select Complexity Tier (Adaptive Sizing)

Classify the change before drafting so minor diffs stay short and risky changes get depth:

| Tier | Criteria | Guide Shape |
| --- | --- | --- |
| **Small** | ≤ ~100 LOC, single concern, low risk (bug fix, copy/config tweak, isolated helper) | 1-screen guide: **TL;DR** + **1–3 numbered stops** + **Verification**. Omit diagrams, skim tables, and long checklists. |
| **Standard** | ~100–400 LOC, multi-layer feature slice, no migrations or security boundary changes | **TL;DR** + optional compact flow diagram (if data crosses ≥ 3 layers) + **3–5 risk-ordered stops** + **Judgment Calls** + **Skim Table** + **Verification** + **3–5 item checklist**. |
| **High-Risk** | > ~400 LOC **or** touches auth/authz, tenancy, DB migrations/schema, state machines, concurrency/idempotency, external I/O/payments, or API contracts | Full **Standard** shape **plus** mandatory **Pre-Deploy / Operational Flags** box and mandatory **Mental Model Diagram** (`flowchart LR` or `sequenceDiagram`), with explicit failure-mode callouts. |

If a diff exceeds ~400 non-generated LOC without a clear split, note that upfront as a reviewability
risk.

## 3. Attention Budgeting & Reading Order

Default alphabetical `git diff` order causes positional fatigue—reviewers spend peak focus on early
boilerplate and skim critical bugs buried at the bottom. Always reorder into two buckets:

### Bucket A — Core Stops (80% of reviewer time)
Order stops **top-down by risk and mental-model dependency** (skip absent layers):
1. **Contracts & boundaries:** Public/internal routes, auth/authz middleware, input schemas, and
   external API/webhook contracts.
2. **Data, state & concurrency:** Migrations, schema/index changes, transactions, idempotency,
   locking, and state-transition guards.
3. **Core domain & failure paths:** Business rules, edge cases, external I/O timeouts/retries, and
   compensating cleanup/rollback logic.
4. **Integration, UI & bootstrap wiring:** App/server composition, background jobs, and cross-module
   glue.

### Bucket B — Low-Risk / Skim Table (20% of reviewer time)
Move mechanical, repetitive, or auto-generated diffs out of the main stops into a compact table:
- Thin pass-through controllers/routers, type re-exports, pure renames/formatting
- Auto-generated artifacts (`uv.lock` and other lockfiles)
- Unit/integration tests (summarize *what contracts they prove* and link the file)
- Documentation and work-tracking updates

## 4. Writing Rules

- **Intent over narration:** State the *behavioral delta* (before vs. after), *why* this design was
  chosen over rejected alternatives, and what is explicitly *out of scope*. Never narrate code
  line-by-line ("imports X, calls Y, returns Z").
- **Targeted "what to verify" prompts:** Every Core Stop must link exact file/line ranges and give
  1–2 sharp questions or invariants for the human to verify (e.g., *"Confirm the vector search filters by
  `workspace_id`"* or *"Verify a duplicate `Idempotency-Key` returns the same `job_id`"*).
- **Counter same-session confirmation bias:** When writing a guide for code authored in the same
  session, switch to an adversarial reviewer mindset. Actively identify 1–3 realistic assumptions,
  cross-service couplings, or edge cases that could fail in production and surface them under
  **Judgment Calls** rather than presenting the diff as flawless.
- **Honest verification:** Separate (a) **Observed automated checks** (exact commands + counts),
  (b) **Reproducible manual steps** (if UI, deploy, or live integration is involved), and
  (c) **Explicit coverage gaps** (what tests could *not* prove—e.g., live third-party behavior,
  populated-table migrations, multi-replica races).
- **Operational flags upfront:** Surface new env vars/secrets, DB migrations, external dashboard
  settings, breaking contract changes, and rollback caveats at the top—never bury them at the end.

## 5. Output Template

Adapt sections to the chosen tier (drop omitted sections cleanly rather than leaving empty stubs).
Keep Mermaid labels quoted when they contain special characters and avoid HTML tags.

````markdown
# Review Guide — <Feature / Slice Name> (`<branch>`)

> **TL;DR**
> - **Behavioral delta:** <1–2 sentences on what changes for users/callers and why>
> - **Branch & size:** `<branch>` (`<head-sha>`) on `<base>` · <N> commits · ~<N> core LOC (+<N> generated/tests) · **Tier:** Small | Standard | High-Risk
> - **Out of scope:** <Explicitly name deferred work so reviewers do not flag missing pieces>
> - **Verification snapshot:** <Exact passing checks, or what is pending>

> **Pre-Deploy & Operational Flags** *(High-Risk or whenever applicable)*
> - **Migrations:** <None, or exact migration file + apply order>
> - **Config / Secrets:** <New env vars or external service settings>
> - **Breaking changes & rollback:** <Backward compatibility + safe revert notes>

## Mental Model *(Standard if ≥ 3 layers; mandatory for High-Risk)*

```mermaid
flowchart LR
  Caller["Entry"] --> Guard["Auth / Validation"] --> Core["Core State / TX"] --> Result["Response"]
```

*(1-line note on the critical failure/rollback path if not shown in the diagram.)*

## Core Walkthrough (~<N> min)

### 1. <Highest-Risk Area — e.g., Auth & Request Boundary>
- [`module.py` (L10–L45)](file:///abs/path/to/module.py#L10-L45) — <Why this exists + key invariant>.
- **What to verify:** <Specific bug class, security boundary, or edge case to check>.
- **Trade-off / rejected alternative:** *(include only when non-obvious)* <Why X over Y>.

### 2. <Next Risk Area — e.g., State Transition & Persistence>
- [`adapter.py` (L15–L40)](file:///abs/path/to/adapter.py#L15-L40) — <Key invariant>.
- **What to verify:** <Specific concurrency, tenancy, or rollback check>.

## Judgment Calls for Reviewer *(omit only for trivial Small diffs)*

1. **<Decision or assumption>** ([`module.py` (L20–L30)](file:///abs/path/to/module.py#L20-L30)): <Concrete risk/trade-off and whether to keep as-is or tighten>.

## Low-Risk / Skim Files *(Standard & High-Risk)*

| Area | Files | Why low-risk / what it covers |
| --- | --- | --- |
| Generated | `uv.lock` | Regenerated by uv; only the intended packages change |
| Tests | `tests/unit/...` | Covers `<key scenarios>` |
| Docs | `plan.md`, design sections | Syncs documented state and contracts |

## Verification & Coverage Gaps

- **Observed automated checks:**
  - `<exact command>` — passed (`<exact count/output>`)
  - `<unrun or blocked command>` — **not run** (`<reason>`)
- **Manual verification (if applicable):** `<Reproducible steps or "None — fully covered by integration tests">`
- **Coverage gaps:** `<Honest list of what automated tests do not verify (e.g., live third-party API, multi-replica contention, populated-DB migration)>`

## Change-Specific Checklist

- [ ] <Concrete, falsifiable check tied directly to this diff's highest-risk invariant>
- [ ] <Concrete check on error handling, tenant scoping, or rollback path>
- [ ] <Concrete check on contract/spec/migration alignment>
````

## 6. Anti-Patterns (Never Do These)

- **Alphabetical file dumps:** Listing files in `git diff` order instead of risk-first reading order.
- **Line-by-line narration:** Translating syntax into English instead of explaining intent, invariants,
  and failure modes.
- **Generic checklists:** Writing *"Code is clean"*, *"Follows best practices"*, or *"Tests exist"*
  instead of checks that could actually fail on this specific diff.
- **Fabricated or implied verification:** Reporting checks as passing when they were not run on the
  current `HEAD`, or hiding skipped/blocked checks.
- **Advocacy / confirmation bias:** Treating your own code as already proven instead of highlighting
  assumptions, unexercised failure modes, and real judgment calls for the human reviewer.
- **Hotspot dilution:** Mixing generated specs, lockfiles, snapshots, or thin boilerplate into the
  Core Walkthrough stops.
