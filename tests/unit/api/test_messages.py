"""HTTP integration tests for POST /workspaces/{workspace_id}/conversations/{id}/messages."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from felops.api.main import app
from felops.services.message_service import MessageService


def _valid_payload(**overrides) -> dict:
    payload = {
        "agent_id": "agent-1",
        "channel": "widget",
        "sender": {"id": "cus_123", "name": "Sara Ali"},
        "content": "Where is my order?",
        "locale": "en",
        "agent_config": {
            "name": "Customer Experience",
            "instructions": {
                "role": "Help customers.",
                "language_constraints": "",
                "response_format": "",
            },
            "tools": [],
        },
    }
    payload.update(overrides)
    return payload


@pytest.fixture(autouse=True)
def _isolate_database_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith("DATABASE__"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "test-backend-token")
    with TestClient(app) as c:
        yield c


def _headers(idem_key: str = "key-1", token: str = "test-backend-token") -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Idempotency-Key": idem_key,
    }


def _post_blocked_requests(
    client: TestClient,
    url: str,
    idempotency_keys: tuple[str, str],
) -> tuple[object, object]:
    gate = threading.Event()
    container = app.state.container
    original_service = container.message_service
    container.message_service = MessageService(_BlockingGraph(gate))
    try:
        first = client.post(url, headers=_headers(idempotency_keys[0]), json=_valid_payload())
        second = client.post(url, headers=_headers(idempotency_keys[1]), json=_valid_payload())
        return first, second
    finally:
        gate.set()
        container.message_service = original_service


def test_submit_message_returns_202(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/conversations/conv-1/messages",
        headers=_headers("key-202"),
        json=_valid_payload(),
    )
    assert resp.status_code == 202
    assert "job_id" in resp.json()


def test_submit_message_requires_auth(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/conversations/conv-1/messages",
        headers={"Idempotency-Key": "key-no-auth"},
        json=_valid_payload(),
    )
    assert resp.status_code == 401

    resp_wrong = client.post(
        "/workspaces/ws-1/conversations/conv-1/messages",
        headers=_headers("key-bad-auth", token="wrong-token"),
        json=_valid_payload(),
    )
    assert resp_wrong.status_code == 401


def test_submit_message_requires_idempotency_key(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/conversations/conv-1/messages",
        headers={"Authorization": "Bearer test-backend-token"},
        json=_valid_payload(),
    )
    assert resp.status_code == 400


def test_submit_message_empty_content_returns_422(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/conversations/conv-1/messages",
        headers=_headers("key-empty-content"),
        json=_valid_payload(content=""),
    )
    assert resp.status_code == 422


def test_submit_message_empty_agent_id_returns_422(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/conversations/conv-1/messages",
        headers=_headers("key-empty-agent"),
        json=_valid_payload(agent_id=""),
    )
    assert resp.status_code == 422


def test_submit_message_empty_workspace_id_returns_400(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/%20%20%20/conversations/conv-1/messages",
        headers=_headers("key-empty-ws"),
        json=_valid_payload(),
    )
    assert resp.status_code == 400


def test_duplicate_idempotency_key_returns_same_job_id(client: TestClient) -> None:
    url = "/workspaces/ws-1/conversations/conv-dup/messages"
    r1 = client.post(url, headers=_headers("key-dup-1"), json=_valid_payload())
    r2 = client.post(
        url,
        headers=_headers("key-dup-1"),
        json=_valid_payload(content="Different content"),
    )
    assert r1.status_code == 202
    assert r2.status_code == 202
    assert r1.json()["job_id"] == r2.json()["job_id"]


class _BlockingGraph:
    """Thread-safe blocking graph stub for testing in-flight job concurrency."""

    def __init__(self, gate: threading.Event) -> None:
        self._gate = gate

    async def astream(self, *args, **kwargs):
        await asyncio.to_thread(self._gate.wait, 5.0)
        if False:
            yield {}


def test_submit_message_whitespace_idempotency_key_returns_400(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/conversations/conv-1/messages",
        headers=_headers("   "),
        json=_valid_payload(),
    )
    assert resp.status_code == 400


def test_conversation_busy_returns_409(client: TestClient) -> None:
    url = "/workspaces/ws-1/conversations/conv-busy/messages"
    r1, r2 = _post_blocked_requests(client, url, ("key-busy-1", "key-busy-2"))
    assert r1.status_code == 202
    assert r2.status_code == 409


def test_duplicate_idempotency_key_while_running_returns_202(client: TestClient) -> None:
    url = "/workspaces/ws-1/conversations/conv-dup-running/messages"
    r1, r2 = _post_blocked_requests(
        client,
        url,
        ("key-dup-running", "key-dup-running"),
    )
    assert r1.status_code == 202
    assert r2.status_code == 202
    assert r2.json()["job_id"] == r1.json()["job_id"]


def test_response_body_matches_schema(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/conversations/conv-schema/messages",
        headers=_headers("key-schema"),
        json=_valid_payload(),
    )
    assert resp.status_code == 202
    body = resp.json()
    assert set(body.keys()) == {"job_id"}
    assert isinstance(body["job_id"], str)
    assert len(body["job_id"]) > 0


def test_different_conversations_independent(client: TestClient) -> None:
    r1 = client.post(
        "/workspaces/ws-1/conversations/conv-a/messages",
        headers=_headers("key-a"),
        json=_valid_payload(),
    )
    r2 = client.post(
        "/workspaces/ws-1/conversations/conv-b/messages",
        headers=_headers("key-b"),
        json=_valid_payload(),
    )
    assert r1.status_code == 202
    assert r2.status_code == 202
    assert r1.json()["job_id"] != r2.json()["job_id"]


_URL = "/workspaces/ws-1/conversations/conv-validation/messages"


def test_integer_agent_id_is_accepted(client: TestClient) -> None:
    """Contract §3.1 example sends agent_id as an integer (12)."""
    resp = client.post(_URL, headers=_headers("key-int-agent"), json=_valid_payload(agent_id=12))
    assert resp.status_code == 202


@pytest.mark.parametrize(
    "overrides",
    [
        {"channel": "sms"},
        {"content": "   "},
        {"content": "x" * 32_001},
        {"locale": "  "},
        {"sender": {"id": "  ", "name": "x"}},
        {"agent_config": {}},
        {"agent_config": {"name": " ", "instructions": {}, "tools": []}},
        {
            "agent_config": {
                "name": "n",
                "instructions": {"role": "r", "language_constraints": "", "response_format": ""},
                "tools": [],
                "sub_agents": ["other_agent"],
            }
        },
    ],
)
def test_invalid_body_returns_422(client: TestClient, overrides: dict) -> None:
    resp = client.post(_URL, headers=_headers("key-invalid"), json=_valid_payload(**overrides))
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "url",
    [
        "/workspaces/a%3Ab/conversations/conv-1/messages",  # ':' would collide in thread_id
        "/workspaces/ws-1/conversations/%20%20/messages",  # blank conversation id
    ],
)
def test_invalid_path_ids_return_400(client: TestClient, url: str) -> None:
    resp = client.post(url, headers=_headers("key-bad-path"), json=_valid_payload())
    assert resp.status_code == 400


def test_input_length_bounds_return_422(client: TestClient) -> None:
    long_id = "c" * 256
    r_conv = client.post(
        f"/workspaces/ws-1/conversations/{long_id}/messages",
        headers=_headers("key-long-conv"),
        json=_valid_payload(),
    )
    assert r_conv.status_code == 422

    r_idem = client.post(
        _URL,
        headers=_headers("k" * 256),
        json=_valid_payload(),
    )
    assert r_idem.status_code == 422


def test_second_turn_keeps_checkpointed_history(client: TestClient) -> None:
    import time

    url = "/workspaces/ws-turns/conversations/conv-turns/messages"
    auth_headers = {"Authorization": "Bearer test-backend-token"}
    for key in ("turn-1", "turn-2"):
        job_id = client.post(url, headers=_headers(key), json=_valid_payload()).json()["job_id"]
        job_url = f"/workspaces/ws-turns/jobs/{job_id}"
        for _ in range(200):  # wait up to ~2s for the stub graph to finish
            if client.get(job_url, headers=auth_headers).json()["status"] == "done":
                break
            time.sleep(0.01)
        assert client.get(job_url, headers=auth_headers).json()["status"] == "done"
    config = {"configurable": {"thread_id": "ws-turns:conv-turns"}}
    messages = app.state.graph.get_state(config).values["messages"]
    assert len(messages) == 4  # human, ai, human, ai


def test_checkpoint_paused_conversation_busy_returns_409(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from felops.services.message_service import ConversationBusy

    async def _raise_paused(_command):
        raise ConversationBusy(conversation_id="conv-paused", approval_id="apr_restart_1")

    monkeypatch.setattr(app.state.container.message_service, "submit_message", _raise_paused)
    resp = client.post(
        "/workspaces/ws-1/conversations/conv-paused/messages",
        headers=_headers("key-paused-409"),
        json=_valid_payload(),
    )
    assert resp.status_code == 409
    assert "apr_restart_1" in resp.json()["detail"]
