<!-- Strip all template comments when filling out a real brief. Omit sections that do not apply, except Open decisions (write "None" when settled). -->

# Feature brief: [Short name]

- **Status:** Draft | Planned | In Progress | Awaiting input | Done
- **Created:** YYYY-MM-DD · **Plan:** [optional link to plan.md] · **Issue:** [optional link]

<!-- Keep this brief plain-language and focused on what and why for human reviewers. Put technical design, contracts, and delivery slices in plan.md. -->

## Context & goal

<!-- 2–3 short sentences naming who benefits, the current problem, and what "done" unlocks. -->

[Problem statement and outcome.]

<!-- Optional: include only if non-negotiable product constraints apply (backward compatibility, role/permission expectations, UX/copy rules, rollout constraints). Omit if none. -->
- **Product constraints:** [Constraint, or omit this bullet]

## Non-goals

<!-- Owned here so plan.md does not repeat product scope exclusions. -->

- [Explicitly out-of-scope item]

## User flows

<!-- Short happy-path journeys showing who does what and the normal outcome. Keep detailed validation and failure rules in Acceptance criteria below. -->

1. **[Flow title]:** [Actor triggers action and sees expected outcome.]
2. **[Flow title]:** [Next core journey.]

## Acceptance criteria

<!-- Number each criterion (AC-1, AC-2, ...) as an observable pass/fail rule: actor/trigger + verifiable outcome. Cover happy paths, authorization/role boundaries, tenancy isolation, input bounds, and failure recovery. Omit generic repo process checks already required by AGENTS.md. -->

- [ ] **AC-1 ([Short label]):** [Actor + action + observable outcome, including authz/isolation boundary.]
- [ ] **AC-2 ([Short label]):** [Key validation, concurrency, or failure-recovery guarantee.]

## References

- [Owning feature / API / ADR doc]

## Open decisions

<!-- Write "None" once settled, or list only unresolved product/scope questions blocking sign-off. -->

None.
