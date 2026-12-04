from __future__ import annotations

from felops.ports.prompts import (
    PromptNotFound,
    PromptScope,
    PromptVersion,
)


class StubPromptStore:
    def __init__(self) -> None:
        self._items: dict[tuple[PromptScope, str | None, str], PromptVersion] = {}

    def add(
        self,
        scope: PromptScope,
        name: str,
        template: str,
        *,
        sub_agent_id: str | None = None,
        version: str = "1",
    ) -> None:
        key = (scope, sub_agent_id, name)
        self._items[key] = PromptVersion(name, version, template, scope)

    def resolve(self, name: str, sub_agent_id: str | None = None) -> PromptVersion:
        candidates: list[tuple[PromptScope, str | None]] = []
        if sub_agent_id is not None:
            candidates.append((PromptScope.SUB_AGENT, sub_agent_id))
        candidates.append((PromptScope.PLATFORM, None))
        for scope, sub in candidates:
            found = self._items.get((scope, sub, name))
            if found is not None:
                return found
        raise PromptNotFound(name)
