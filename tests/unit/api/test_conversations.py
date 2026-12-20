"""HTTP API tests for POST /workspaces/{workspace_id}/conversations/{conversation_id}/mode."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from felops.api.main import app
from felops.domain.conversation import ConversationMode
from felops.domain.workspace import WorkspaceContext
from felops.services.conversation_manager import (
    ConversationManager,
    InMemoryConversationRepository,
)

_TOKEN = "test-backend-token"
_ISOLATED_ENV_PREFIXES = (
    "DATABASE__",
    "BACKEND__",
    "EMBEDDING__",
    "VECTOR__",
    "LLM__",
)


def _mode_url(workspace_id: str = "ws-a", conversation_id: str = "conv-1") -> str:
    return f"/workspaces/{workspace_id}/conversations/{conversation_id}/mode"


def _auth_headers(token: str = _TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _get_thread(
    manager: ConversationManager, workspace_id: str, conversation_id: str
):
    ctx = WorkspaceContext(workspace_id=workspace_id)
    return asyncio.run(manager.get_thread(ctx, conversation_id))


@pytest.fixture(autouse=True)
def _isolate_database_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith(_ISOLATED_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def manager(client: TestClient) -> Iterator[ConversationManager]:
    fresh = ConversationManager(InMemoryConversationRepository())
    container = app.state.container
    original = container.conversation_manager
    container.conversation_manager = fresh
    try:
        yield fresh
    finally:
        container.conversation_manager = original


def test_missing_and_wrong_bearer_token_return_401(client: TestClient) -> None:
    url = _mode_url()
    missing = client.post(url, json={"mode": "active"})
    wrong = client.post(url, headers=_auth_headers("wrong-token"), json={"mode": "active"})

    assert missing.status_code == 401
    assert wrong.status_code == 401


def test_unset_identity_token_returns_500(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTH__BACKEND_IDENTITY_TOKEN", raising=False)
    with TestClient(app) as c:
        resp = c.post(_mode_url(), headers=_auth_headers(), json={"mode": "active"})

    assert resp.status_code == 500
    assert resp.json()["detail"] == "AUTH__BACKEND_IDENTITY_TOKEN is not configured."


@pytest.mark.parametrize(
    ("url", "payload"),
    [
        (_mode_url(), {"mode": "unknown"}),
        (_mode_url("ws%3Abad"), {"mode": "unknown"}),
        (_mode_url("ws%3Abad"), {"mode": "active"}),
    ],
)
def test_missing_and_wrong_bearer_token_take_precedence_over_validation(
    client: TestClient, url: str, payload: dict
) -> None:
    missing = client.post(url, json=payload)
    wrong = client.post(url, headers=_auth_headers("wrong-token"), json=payload)

    assert missing.status_code == 401
    assert wrong.status_code == 401


@pytest.mark.parametrize(
    ("url", "payload"),
    [
        (_mode_url(), {"mode": "unknown"}),
        (_mode_url("ws%3Abad"), {"mode": "unknown"}),
        (_mode_url("ws%3Abad"), {"mode": "active"}),
    ],
)
def test_unset_identity_token_takes_precedence_over_validation(
    monkeypatch: pytest.MonkeyPatch, url: str, payload: dict
) -> None:
    monkeypatch.delenv("AUTH__BACKEND_IDENTITY_TOKEN", raising=False)
    with TestClient(app) as c:
        resp = c.post(url, headers=_auth_headers(), json=payload)

    assert resp.status_code == 500
    assert resp.json()["detail"] == "AUTH__BACKEND_IDENTITY_TOKEN is not configured."


@pytest.mark.parametrize(
    "url",
    [
        "/workspaces/%20/conversations/conv-1/mode",
        "/workspaces/%20%20%20/conversations/conv-1/mode",
        "/workspaces/ws%3Abad/conversations/conv-1/mode",
        "/workspaces/ws-a/conversations/%20/mode",
        "/workspaces/ws-a/conversations/%20%20%20/mode",
    ],
)
def test_invalid_workspace_or_conversation_path_returns_400(
    client: TestClient, url: str
) -> None:
    resp = client.post(url, headers=_auth_headers(), json={"mode": "active"})

    assert resp.status_code == 400


def test_trimmed_path_ids_are_normalized_and_persisted(
    client: TestClient, manager: ConversationManager
) -> None:
    resp = client.post(
        "/workspaces/%20ws-a%20/conversations/%20conv-1%20/mode",
        headers=_auth_headers(),
        json={"mode": "human_control"},
    )

    assert resp.status_code == 200
    assert resp.json()["conversation_id"] == "conv-1"
    thread = _get_thread(manager, "ws-a", "conv-1")
    assert thread is not None
    assert thread.mode == ConversationMode.HUMAN_CONTROL


def test_oversized_conversation_id_returns_422(client: TestClient) -> None:
    resp = client.post(
        _mode_url(conversation_id="c" * 256),
        headers=_auth_headers(),
        json={"mode": "active"},
    )

    assert resp.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"mode": "assistance_requested"},
        {"mode": "unknown"},
        {"mode": "active", "actor": ""},
        {"mode": "active", "actor": "   "},
        {"mode": "active", "actor": True},
        {"mode": "active", "actor": False},
        {"mode": "active", "actor": "a" * 256},
        {"mode": "human_control", "actor": "omar\u0000"},
        {"mode": "human_control", "actor_id": "omar"},
    ],
)
def test_invalid_payload_returns_422(client: TestClient, payload: dict) -> None:
    resp = client.post(_mode_url(), headers=_auth_headers(), json=payload)

    assert resp.status_code == 422


@pytest.mark.parametrize(
    ("payload", "expected_actor"),
    [
        ({"mode": "human_control"}, None),
        ({"mode": "human_control", "actor": "omar_farouk"}, "omar_farouk"),
        ({"mode": "closed", "actor": 42}, "42"),
        ({"mode": "human_control", "actor": "  omar  "}, "omar"),
    ],
)
def test_valid_mode_change_returns_200_and_actor_metadata(
    client: TestClient,
    manager: ConversationManager,
    payload: dict,
    expected_actor: str | None,
) -> None:
    conv = "conv-actor"
    resp = client.post(
        _mode_url(conversation_id=conv),
        headers=_auth_headers(),
        json=payload,
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["conversation_id"] == conv
    assert body["mode"] == payload["mode"]
    assert body["mode_updated_by"] == expected_actor
    assert body["mode_updated_at"] is not None


@pytest.mark.parametrize("requested_mode", ["human_control", "closed"])
def test_pre_emptive_missing_thread_takeover_creates_thread(
    client: TestClient, manager: ConversationManager, requested_mode: str
) -> None:
    conv = "conv-new"
    resp = client.post(
        _mode_url(conversation_id=conv),
        headers=_auth_headers(),
        json={"mode": requested_mode},
    )

    assert resp.status_code == 200
    assert resp.json()["mode"] == requested_mode
    thread = _get_thread(manager, "ws-a", conv)
    assert thread is not None
    assert thread.mode == ConversationMode(requested_mode)
    assert thread.active_sub_agent_id == "customer_support"
    assert thread.audience == "external"


def test_idempotent_self_transitions_return_200(
    client: TestClient, manager: ConversationManager
) -> None:
    for index, mode in enumerate(("active", "human_control", "closed")):
        conv = f"conv-self-{index}"
        first = client.post(
            _mode_url(conversation_id=conv),
            headers=_auth_headers(),
            json={"mode": mode},
        )
        second = client.post(
            _mode_url(conversation_id=conv),
            headers=_auth_headers(),
            json={"mode": mode},
        )

        assert first.status_code == 200
        assert second.status_code == 200
        assert second.json()["mode"] == mode


def test_pre_takeover_dismiss_from_assistance_requested_to_active(
    client: TestClient, manager: ConversationManager
) -> None:
    conv = "conv-dismiss"
    ctx = WorkspaceContext(workspace_id="ws-a")
    asyncio.run(manager.request_assistance(ctx, conv))
    seeded = _get_thread(manager, "ws-a", conv)
    assert seeded is not None
    assert seeded.mode == ConversationMode.ASSISTANCE_REQUESTED

    resp = client.post(
        _mode_url(conversation_id=conv),
        headers=_auth_headers(),
        json={"mode": "active"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "active"
    assert body["mode_updated_by"] is None


def test_forward_transition_human_control_to_closed(
    client: TestClient, manager: ConversationManager
) -> None:
    conv = "conv-forward"
    first = client.post(
        _mode_url(conversation_id=conv),
        headers=_auth_headers(),
        json={"mode": "human_control"},
    )
    second = client.post(
        _mode_url(conversation_id=conv),
        headers=_auth_headers(),
        json={"mode": "closed"},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["mode"] == "closed"


@pytest.mark.parametrize(
    ("initial_mode", "requested_mode"),
    [
        ("human_control", "active"),
        ("closed", "active"),
        ("closed", "human_control"),
    ],
)
def test_disallowed_transitions_return_409_and_leave_thread_unchanged(
    client: TestClient,
    manager: ConversationManager,
    initial_mode: str,
    requested_mode: str,
) -> None:
    conv = f"conv-{initial_mode}-{requested_mode}"
    initial = client.post(
        _mode_url(conversation_id=conv),
        headers=_auth_headers(),
        json={"mode": initial_mode, "actor": "omar_farouk"},
    )
    assert initial.status_code == 200
    before = _get_thread(manager, "ws-a", conv)
    assert before is not None
    assert before.mode_updated_by == "omar_farouk"
    assert before.mode_updated_at is not None

    resp = client.post(
        _mode_url(conversation_id=conv),
        headers=_auth_headers(),
        json={"mode": requested_mode, "actor": "should_not_persist"},
    )

    assert resp.status_code == 409
    assert resp.json() == {
        "detail": {
            "code": "invalid_mode_transition",
            "current_mode": initial_mode,
            "requested_mode": requested_mode,
        }
    }
    thread = _get_thread(manager, "ws-a", conv)
    assert thread is not None
    assert thread.mode == ConversationMode(initial_mode)
    assert thread.mode_updated_by == before.mode_updated_by
    assert thread.mode_updated_at == before.mode_updated_at


@pytest.mark.parametrize("terminal_mode", ["human_control", "closed"])
def test_workspace_isolation_same_conversation_id(
    client: TestClient, manager: ConversationManager, terminal_mode: str
) -> None:
    conv = "shared-conv"
    ws_a = client.post(
        _mode_url("ws-a", conv),
        headers=_auth_headers(),
        json={"mode": terminal_mode},
    )
    assert ws_a.status_code == 200

    ws_b_active = client.post(
        _mode_url("ws-b", conv),
        headers=_auth_headers(),
        json={"mode": "active"},
    )
    assert ws_b_active.status_code == 200
    assert ws_b_active.json()["mode"] == "active"

    ws_b_closed = client.post(
        _mode_url("ws-b", conv),
        headers=_auth_headers(),
        json={"mode": "closed"},
    )
    assert ws_b_closed.status_code == 200
    assert ws_b_closed.json()["mode"] == "closed"

    ws_a_blocked = client.post(
        _mode_url("ws-a", conv),
        headers=_auth_headers(),
        json={"mode": "active"},
    )
    assert ws_a_blocked.status_code == 409

    thread_a = _get_thread(manager, "ws-a", conv)
    thread_b = _get_thread(manager, "ws-b", conv)
    assert thread_a is not None
    assert thread_a.mode == ConversationMode(terminal_mode)
    assert thread_b is not None
    assert thread_b.mode == ConversationMode.CLOSED


def test_logging_sanitized_fields_on_success_and_conflict(
    client: TestClient, manager: ConversationManager, caplog: pytest.LogCaptureFixture
) -> None:
    conv = "conv-log"
    with caplog.at_level(logging.INFO):
        ok = client.post(
            _mode_url("ws-log", conv),
            headers=_auth_headers(),
            json={"mode": "human_control", "actor": "omar"},
        )

    assert ok.status_code == 200
    success_logs = [
        record.getMessage()
        for record in caplog.records
        if record.name == "felops.api.routes.conversations"
    ]
    assert any(
        "workspace_id=ws-log" in message
        and f"conversation_id={conv}" in message
        and "mode=human_control" in message
        and "has_actor=True" in message
        for message in success_logs
    )
    assert _TOKEN not in caplog.text
    assert "omar" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO):
        conflict = client.post(
            _mode_url("ws-log", conv),
            headers=_auth_headers(),
            json={"mode": "active"},
        )

    assert conflict.status_code == 409
    conflict_logs = [
        record.getMessage()
        for record in caplog.records
        if record.name == "felops.api.routes.conversations"
    ]
    assert any(
        "workspace_id=ws-log" in message
        and f"conversation_id={conv}" in message
        and "current_mode=human_control" in message
        and "requested_mode=active" in message
        for message in conflict_logs
    )
    assert _TOKEN not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO):
        no_actor = client.post(
            _mode_url("ws-log", "conv-no-actor"),
            headers=_auth_headers(),
            json={"mode": "active"},
        )

    assert no_actor.status_code == 200
    no_actor_logs = [
        record.getMessage()
        for record in caplog.records
        if record.name == "felops.api.routes.conversations"
    ]
    assert any("has_actor=False" in message for message in no_actor_logs)
    assert _TOKEN not in caplog.text


def test_crlf_in_path_ids_is_sanitized_in_success_and_conflict_logs(
    client: TestClient,
    manager: ConversationManager,
    caplog: pytest.LogCaptureFixture,
) -> None:
    url = "/workspaces/ws%0Afake/conversations/conv%0D%0Ainjected/mode"
    with caplog.at_level(logging.INFO):
        ok = client.post(
            url,
            headers=_auth_headers(),
            json={"mode": "human_control"},
        )

    assert ok.status_code == 200
    success_logs = [
        record.getMessage()
        for record in caplog.records
        if record.name == "felops.api.routes.conversations"
    ]
    assert success_logs
    assert any(
        "\\x0a" in message and "\\x0d" in message and "\r" not in message and "\n" not in message
        for message in success_logs
    )

    caplog.clear()
    with caplog.at_level(logging.INFO):
        conflict = client.post(
            url,
            headers=_auth_headers(),
            json={"mode": "active"},
        )

    assert conflict.status_code == 409
    conflict_logs = [
        record.getMessage()
        for record in caplog.records
        if record.name == "felops.api.routes.conversations"
    ]
    assert conflict_logs
    assert any(
        "\\x0a" in message and "\\x0d" in message and "\r" not in message and "\n" not in message
        for message in conflict_logs
    )


def test_importing_conversations_route_does_not_import_postgres_modules() -> None:
    code = """
import sys
import felops.api.routes.conversations

forbidden = ("psycopg", "psycopg_pool", "langgraph_checkpoint_postgres")
loaded = [name for name in sys.modules if name.split(".", 1)[0] in forbidden]
assert not loaded, f"unexpected Postgres imports: {loaded}"
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
