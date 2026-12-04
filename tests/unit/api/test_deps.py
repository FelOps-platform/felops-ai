"""Unit tests for felops.api.deps get_workspace_context, verify_backend_identity."""

from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient

from felops.api.deps import (
    get_current_workspace_context,
    get_workspace_context,
    verify_backend_identity,
)
from felops.app.settings import Settings


@pytest.mark.asyncio
async def test_get_workspace_context_valid():
    ctx = await get_workspace_context(workspace_id="ws-123", _=None)
    assert ctx.workspace_id == "ws-123"
    assert get_current_workspace_context().workspace_id == "ws-123"


@pytest.mark.asyncio
async def test_get_workspace_context_empty_raises():
    with pytest.raises(HTTPException) as exc_info:
        await get_workspace_context(workspace_id="   ", _=None)
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_verify_backend_identity_when_unset_fails_closed(monkeypatch):
    monkeypatch.delenv("AUTH__BACKEND_IDENTITY_TOKEN", raising=False)
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="some-token")
    with pytest.raises(HTTPException) as exc_info:
        await verify_backend_identity(credentials=creds)
    assert exc_info.value.status_code == 500


@pytest.mark.parametrize("token", ["", "   ", "\t\n"])
@pytest.mark.asyncio
async def test_verify_backend_identity_when_empty_or_whitespace_fails_closed(monkeypatch, token):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", token)
    with pytest.raises(HTTPException) as exc_info:
        await verify_backend_identity(credentials=None)
    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_verify_backend_identity_valid(monkeypatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "secret-token")
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="secret-token")
    await verify_backend_identity(credentials=creds)


@pytest.mark.asyncio
async def test_verify_backend_identity_invalid_token_raises(monkeypatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "secret-token")
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="wrong-token")
    with pytest.raises(HTTPException) as exc_info:
        await verify_backend_identity(credentials=creds)
    assert exc_info.value.status_code == 401
    assert exc_info.value.headers == {"WWW-Authenticate": "Bearer"}


@pytest.mark.asyncio
async def test_verify_backend_identity_missing_creds_raises(monkeypatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "secret-token")
    with pytest.raises(HTTPException) as exc_info:
        await verify_backend_identity(credentials=None)
    assert exc_info.value.status_code == 401
    assert exc_info.value.headers == {"WWW-Authenticate": "Bearer"}


@pytest.mark.asyncio
async def test_verify_backend_identity_empty_bearer_creds_raises(monkeypatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "secret-token")
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="")
    with pytest.raises(HTTPException) as exc_info:
        await verify_backend_identity(credentials=creds)
    assert exc_info.value.status_code == 401
    assert exc_info.value.headers == {"WWW-Authenticate": "Bearer"}


def test_verify_backend_identity_empty_bearer_header_via_http(monkeypatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "secret-token")
    test_app = FastAPI()

    @test_app.get("/protected", dependencies=[Depends(verify_backend_identity)])
    async def protected():
        return {"ok": True}

    response = TestClient(test_app).get("/protected", headers={"Authorization": "Bearer "})
    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"


def test_verify_backend_identity_uses_container_settings_singleton(monkeypatch):
    monkeypatch.delenv("AUTH__BACKEND_IDENTITY_TOKEN", raising=False)
    test_app = FastAPI()
    test_app.state.container = SimpleNamespace(
        settings=Settings(_env_file=None, auth={"backend_identity_token": "container-token"})
    )

    @test_app.get("/protected", dependencies=[Depends(verify_backend_identity)])
    async def protected():
        return {"ok": True}

    client = TestClient(test_app)
    assert (
        client.get("/protected", headers={"Authorization": "Bearer container-token"}).status_code
        == 200
    )
    assert client.get("/protected", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_verify_backend_identity_container_none_fails_closed_even_when_env_set(
    monkeypatch,
):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "env-token")
    test_app = FastAPI()
    test_app.state.container = SimpleNamespace(
        settings=Settings(_env_file=None, auth={"backend_identity_token": None})
    )

    @test_app.get("/protected", dependencies=[Depends(verify_backend_identity)])
    async def protected():
        return {"ok": True}

    resp = TestClient(test_app).get(
        "/protected", headers={"Authorization": "Bearer env-token"}
    )
    assert resp.status_code == 500
    assert "AUTH__BACKEND_IDENTITY_TOKEN" in resp.json()["detail"]


def test_verify_backend_identity_falls_back_to_env_when_container_has_no_settings(
    monkeypatch,
):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "env-fallback-token")
    test_app = FastAPI()
    test_app.state.container = SimpleNamespace(settings=None)

    @test_app.get("/protected", dependencies=[Depends(verify_backend_identity)])
    async def protected():
        return {"ok": True}

    client = TestClient(test_app)
    assert (
        client.get(
            "/protected", headers={"Authorization": "Bearer env-fallback-token"}
        ).status_code
        == 200
    )
