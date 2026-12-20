"""Unit tests for the conversation manager API dependency."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request

from felops.api.deps import get_conversation_manager

_MISSING = object()


def _request_with_container(container: object = _MISSING) -> Request:
    app = FastAPI()
    if container is not _MISSING:
        app.state.container = container
    return Request({"type": "http", "app": app})


def test_get_conversation_manager_returns_container_manager() -> None:
    manager = SimpleNamespace()
    request = _request_with_container(SimpleNamespace(conversation_manager=manager))

    assert get_conversation_manager(request) is manager


@pytest.mark.parametrize("container", [_MISSING, None], ids=["missing", "none"])
def test_get_conversation_manager_requires_container(container: object) -> None:
    request = _request_with_container(container)

    with pytest.raises(RuntimeError, match="Container has not been initialized"):
        get_conversation_manager(request)


@pytest.mark.parametrize(
    "manager",
    [_MISSING, None],
    ids=["missing", "none"],
)
def test_get_conversation_manager_requires_container_manager(manager: object) -> None:
    container = SimpleNamespace()
    if manager is not _MISSING:
        container.conversation_manager = manager
    request = _request_with_container(container)

    with pytest.raises(
        RuntimeError,
        match="ConversationManager has not been initialized in the container",
    ):
        get_conversation_manager(request)


def test_importing_api_deps_does_not_import_postgres_modules() -> None:
    code = """
import sys
import felops.api.deps

forbidden = ("psycopg", "psycopg_pool", "langgraph_checkpoint_postgres")
loaded = [name for name in sys.modules if name.split(".", 1)[0] in forbidden]
assert not loaded, f"unexpected Postgres imports: {loaded}"
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
