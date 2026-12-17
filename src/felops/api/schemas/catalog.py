"""Request and response schemas for the system tool catalog endpoint (§4.3, §7)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class CatalogPushRequest(BaseModel):
    """Body of ``PUT /catalog`` pushed by the Backend."""

    model_config = ConfigDict(extra="ignore")

    tools: list[dict[str, Any]]


class CatalogPushResponse(BaseModel):
    """Confirmation returned after applying a catalog snapshot."""

    applied: Literal[True] = True
