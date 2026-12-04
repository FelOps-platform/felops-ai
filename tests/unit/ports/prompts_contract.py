from __future__ import annotations

from dataclasses import dataclass

import pytest

from felops.ports.prompts import (
    PromptNotFound,
    PromptScope,
    PromptStore,
    PromptVersion,
)

S = PromptScope


@dataclass(frozen=True)
class PromptSeed:
    scope: PromptScope
    name: str
    template: str
    sub_agent_id: str | None = None


SEEDS = [
    PromptSeed(S.PLATFORM, "persona", "platform-default"),
    PromptSeed(S.SUB_AGENT, "persona", "platform-cs", sub_agent_id="customer_support"),
]


class PromptStoreContract:
    def make_store(self, seeds: list[PromptSeed]) -> PromptStore:  # override
        raise NotImplementedError

    @pytest.fixture
    def store(self) -> PromptStore:
        return self.make_store(SEEDS)

    def test_satisfies_protocol(self, store: PromptStore) -> None:
        assert isinstance(store, PromptStore)

    def test_returns_prompt_version(self, store: PromptStore) -> None:
        pv = store.resolve("persona", "customer_support")
        assert isinstance(pv, PromptVersion)
        assert pv.name == "persona" and pv.version and pv.template

    def test_sub_agent_beats_platform_default(self, store: PromptStore) -> None:
        pv = store.resolve("persona", "customer_support")
        assert (pv.template, pv.scope) == ("platform-cs", S.SUB_AGENT)

    def test_falls_back_to_platform_default(self, store: PromptStore) -> None:
        pv = store.resolve("persona", "billing")
        assert (pv.template, pv.scope) == ("platform-default", S.PLATFORM)

    def test_none_sub_agent_resolves_platform_default(self, store: PromptStore) -> None:
        pv = store.resolve("persona", None)
        assert (pv.template, pv.scope) == ("platform-default", S.PLATFORM)

    def test_unknown_name_raises(self, store: PromptStore) -> None:
        with pytest.raises(PromptNotFound):
            store.resolve("does_not_exist", "customer_support")

    def test_deterministic(self, store: PromptStore) -> None:
        assert store.resolve("persona", "customer_support") == store.resolve(
            "persona", "customer_support"
        )
