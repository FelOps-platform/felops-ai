"""Unit tests for the conversation manager API dependency."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request

from felops.api.deps import get_conversation_manager

_MISSING = object()


def _req(container: object = _MISSING) -> Request:
    app = FastAPI()
    if container is not _MISSING:
        app.state.container = container
    return Request({"type": "http", "app": app})


def test_get_conversation_manager_returns_instance() -> None:
    mgr = SimpleNamespace()
    assert get_conversation_manager(_req(SimpleNamespace(conversation_manager=mgr))) is mgr


@pytest.mark.parametrize("container", [_MISSING, None], ids=["missing", "none"])
def test_get_conversation_manager_requires_container(container: object) -> None:
    with pytest.raises(RuntimeError, match="Container has not been initialized"):
        get_conversation_manager(_req(container))


@pytest.mark.parametrize("manager", [_MISSING, None], ids=["missing", "none"])
def test_get_conversation_manager_requires_manager(manager: object) -> None:
    c = SimpleNamespace() if manager is _MISSING else SimpleNamespace(conversation_manager=manager)
    with pytest.raises(
        RuntimeError, match="ConversationManager has not been initialized in the container"
    ):
        get_conversation_manager(_req(c))


def test_importing_api_deps_skips_postgres_modules() -> None:
    code = (
        "import sys, felops.api.deps; "
        "bad = ('psycopg', 'psycopg_pool', 'langgraph_checkpoint_postgres'); "
        "assert not [m for m in sys.modules if m.split('.', 1)[0] in bad]"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
