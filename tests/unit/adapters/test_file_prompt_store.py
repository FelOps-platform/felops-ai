from __future__ import annotations

import re
from pathlib import Path

import pytest
from tests.unit.ports.prompts_contract import PromptSeed, PromptStoreContract

from felops.adapters.prompts import FilePromptStore
from felops.ports.prompts import (
    PromptNotFound,
    PromptScope,
    PromptStore,
)

REPO_PROMPTS = Path(__file__).resolve().parents[3] / "prompts"


class TestFilePromptStoreContract(PromptStoreContract):
    @pytest.fixture
    def store(self, tmp_path: Path) -> PromptStore:
        return self._make_store(tmp_path, [
            PromptSeed(PromptScope.PLATFORM, "persona", "platform-default"),
            PromptSeed(
                PromptScope.SUB_AGENT,
                "persona",
                "platform-cs",
                sub_agent_id="customer_support",
            ),
        ])

    def make_store(self, seeds: list[PromptSeed]) -> PromptStore:
        raise NotImplementedError("Use pytest store fixture with tmp_path")

    @staticmethod
    def _make_store(root: Path, seeds: list[PromptSeed]) -> PromptStore:
        for seed in seeds:
            directory = (
                root / "platform"
                if seed.scope is PromptScope.PLATFORM
                else root / str(seed.sub_agent_id)
            )
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{seed.name}.md").write_text(seed.template, encoding="utf-8")
        return FilePromptStore(root)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "platform").mkdir()
    (tmp_path / "customer_support").mkdir()
    (tmp_path / "platform" / "responder.md").write_text("platform responder", encoding="utf-8")
    return tmp_path


def test_satisfies_port(root: Path) -> None:
    assert isinstance(FilePromptStore(root), PromptStore)


def test_platform_default_is_used_when_nothing_more_specific(root: Path) -> None:
    pv = FilePromptStore(root).resolve("responder", "customer_support")
    assert (pv.template, pv.scope) == ("platform responder", PromptScope.PLATFORM)


def test_sub_agent_default_beats_platform_default(root: Path) -> None:
    (root / "customer_support" / "responder.md").write_text("support responder", encoding="utf-8")
    pv = FilePromptStore(root).resolve("responder", "customer_support")
    assert (pv.template, pv.scope) == ("support responder", PromptScope.SUB_AGENT)
    # another sub-agent still gets the platform default
    assert FilePromptStore(root).resolve("responder", "billing").scope is PromptScope.PLATFORM


def test_none_sub_agent_resolves_platform_default(root: Path) -> None:
    (root / "customer_support" / "responder.md").write_text("support responder", encoding="utf-8")
    pv = FilePromptStore(root).resolve("responder")
    assert (pv.template, pv.scope) == ("platform responder", PromptScope.PLATFORM)


def test_empty_sub_agent_is_rejected(root: Path) -> None:
    with pytest.raises(PromptNotFound):
        FilePromptStore(root).resolve("responder", "")


def test_unknown_name_raises_prompt_not_found(root: Path) -> None:
    with pytest.raises(PromptNotFound):
        FilePromptStore(root).resolve("nope", "customer_support")


@pytest.mark.parametrize("bad", ["../secret", "a/b", "..", "", "/etc/passwd", "a\\b"])
def test_path_traversal_is_rejected(root: Path, bad: str) -> None:
    (root.parent / "secret.md").write_text("leak", encoding="utf-8")
    with pytest.raises(PromptNotFound):
        FilePromptStore(root).resolve(bad, "customer_support")
    # a hostile sub_agent_id must not escape the root either
    with pytest.raises(PromptNotFound):
        FilePromptStore(root).resolve("secret", "../" + root.name)
    # even when platform/secret.md exists, a hostile sub_agent_id is rejected
    (root / "platform" / "secret.md").write_text("platform secret", encoding="utf-8")
    with pytest.raises(PromptNotFound):
        FilePromptStore(root).resolve("secret", "../platform")


@pytest.mark.parametrize("sub_agent", ["platform", "Platform"])
def test_platform_sub_agent_id_resolves_platform_scope(root: Path, sub_agent: str) -> None:
    (root / "Platform").mkdir(exist_ok=True)
    (root / "Platform" / "responder.md").write_text("should not win", encoding="utf-8")
    pv = FilePromptStore(root).resolve("responder", sub_agent)
    assert (pv.template, pv.scope) == ("platform responder", PromptScope.PLATFORM)


def test_symlink_escape_outside_root_is_rejected(root: Path) -> None:
    outside = root.parent / "outside.md"
    outside.write_text("leak", encoding="utf-8")
    (root / "platform" / "escape.md").symlink_to(outside)
    with pytest.raises(PromptNotFound):
        FilePromptStore(root).resolve("escape", "customer_support")


def test_invalid_utf8_file_raises_prompt_not_found(root: Path) -> None:
    (root / "platform" / "bad_utf8.md").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(PromptNotFound):
        FilePromptStore(root).resolve("bad_utf8", "customer_support")


def test_version_is_stable_and_follows_content(root: Path) -> None:
    store = FilePromptStore(root)
    v1 = store.resolve("responder", "customer_support").version
    assert v1.startswith("sha256:")
    assert store.resolve("responder", "customer_support").version == v1
    (root / "platform" / "responder.md").write_text("edited", encoding="utf-8")
    assert store.resolve("responder", "customer_support").version != v1  # picked up with no restart


def test_arabic_text_roundtrips(root: Path) -> None:
    (root / "platform" / "greeting.md").write_text("مرحبا بك", encoding="utf-8")
    assert FilePromptStore(root).resolve("greeting", "customer_support").template == "مرحبا بك"


@pytest.mark.parametrize("name", ["default", "router", "responder", "wizard_block"])
def test_shipped_platform_templates_resolve(name: str) -> None:
    pv = FilePromptStore(REPO_PROMPTS).resolve(name, "customer_support")
    assert pv.scope is PromptScope.PLATFORM
    assert pv.template.strip()


def test_shipped_wizard_block_uses_exact_supported_slot_set() -> None:
    template = (REPO_PROMPTS / "platform" / "wizard_block.md").read_text(encoding="utf-8")
    assert set(re.findall(r"\[\[([^\]]+)\]\]", template)) == {
        "agent_name",
        "role",
        "language_constraints",
        "response_format",
    }


def test_shipped_customer_support_persona_resolves() -> None:
    pv = FilePromptStore(REPO_PROMPTS).resolve("persona", "customer_support")
    assert pv.scope is PromptScope.SUB_AGENT
    assert pv.template.strip()
    assert "customer support" in pv.template.lower()


def test_unshipped_sub_agent_persona_raises_prompt_not_found(root: Path) -> None:
    (root / "customer_support" / "persona.md").write_text("support persona", encoding="utf-8")
    with pytest.raises(PromptNotFound):
        FilePromptStore(root).resolve("persona", "billing")


def test_new_sub_agent_persona_file_resolves_independently(root: Path) -> None:
    (root / "customer_support" / "persona.md").write_text("support persona", encoding="utf-8")
    (root / "billing").mkdir()
    (root / "billing" / "persona.md").write_text("billing persona", encoding="utf-8")

    store = FilePromptStore(root)
    support_pv = store.resolve("persona", "customer_support")
    billing_pv = store.resolve("persona", "billing")

    assert (support_pv.template, support_pv.scope) == (
        "support persona",
        PromptScope.SUB_AGENT,
    )
    assert (billing_pv.template, billing_pv.scope) == (
        "billing persona",
        PromptScope.SUB_AGENT,
    )


@pytest.mark.parametrize("sub_agent", ["customer_support", "billing"])
def test_shipped_wizard_block_resolves_with_literal_slots(sub_agent: str) -> None:
    pv = FilePromptStore(REPO_PROMPTS).resolve("wizard_block", sub_agent)
    assert pv.scope is PromptScope.PLATFORM
    for marker in (
        "[[agent_name]]",
        "[[role]]",
        "[[language_constraints]]",
        "[[response_format]]",
    ):
        assert marker in pv.template
