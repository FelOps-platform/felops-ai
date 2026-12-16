"""Offline contract tests for KnowledgeSourceRepository implementations."""

from __future__ import annotations

from uuid import uuid4

import pytest

from felops.ports.knowledge_sources import KnowledgeSourceRepository
from felops.services.knowledge_sources import InMemoryKnowledgeSourceRepository
from tests.fakes.knowledge_source_contract import (
    assert_add_returns_existing_unchanged_without_overwriting,
    assert_begin_attempt_preserves_dedupe_fields_and_clears_status,
    assert_finish_attempt_is_job_id_fenced_and_validated,
    assert_get_and_delete_are_workspace_scoped,
    assert_list_for_agent_filters_workspace_and_agent_in_stable_order,
)


@pytest.fixture
def repo() -> KnowledgeSourceRepository:
    return InMemoryKnowledgeSourceRepository()


def _ws() -> str:
    return f"ws-{uuid4().hex[:12]}"


@pytest.mark.asyncio
async def test_add_returns_existing_unchanged_without_overwriting(
    repo: KnowledgeSourceRepository,
) -> None:
    await assert_add_returns_existing_unchanged_without_overwriting(repo, _ws)


@pytest.mark.asyncio
async def test_get_and_delete_are_workspace_scoped(repo: KnowledgeSourceRepository) -> None:
    await assert_get_and_delete_are_workspace_scoped(repo, _ws)


@pytest.mark.asyncio
async def test_begin_attempt_preserves_dedupe_fields_and_clears_status(
    repo: KnowledgeSourceRepository,
) -> None:
    await assert_begin_attempt_preserves_dedupe_fields_and_clears_status(repo, _ws)


@pytest.mark.asyncio
async def test_finish_attempt_is_job_id_fenced_and_validated(
    repo: KnowledgeSourceRepository,
) -> None:
    await assert_finish_attempt_is_job_id_fenced_and_validated(repo, _ws)


@pytest.mark.asyncio
async def test_list_for_agent_filters_workspace_and_agent_in_stable_order(
    repo: KnowledgeSourceRepository,
) -> None:
    await assert_list_for_agent_filters_workspace_and_agent_in_stable_order(repo, _ws)
