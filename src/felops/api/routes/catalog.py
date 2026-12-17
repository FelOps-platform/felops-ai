"""System tool catalog sync route (§2, §4.3, §7 of contract)."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import ValidationError

from felops.api.deps import get_tool_registry, verify_backend_identity
from felops.api.schemas.catalog import CatalogPushRequest, CatalogPushResponse
from felops.ports.tools import ToolRegistryPort
from felops.services.catalog_sync import apply_catalog_update

logger = logging.getLogger(__name__)
router = APIRouter()


@router.put(
    "/catalog",
    status_code=status.HTTP_200_OK,
    response_model=CatalogPushResponse,
    summary="Replace the local tool catalog snapshot",
    description=(
        "Validates and atomically replaces the in-memory system tool catalog "
        "from a full Backend snapshot."
    ),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": CatalogPushRequest.model_json_schema(),
                }
            },
        }
    },
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "Invalid Backend identity token."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid catalog JSON, payload, or tool JSON Schema."
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Tool registry is not configured."},
    },
)
async def put_catalog(
    _: Annotated[None, Depends(verify_backend_identity)],
    tool_registry: Annotated[ToolRegistryPort, Depends(get_tool_registry)],
    request: Request,
) -> CatalogPushResponse:
    """Handle ``PUT /catalog`` pushes from the Backend."""
    try:
        raw = await request.json()
    except (ValueError, UnicodeDecodeError, RecursionError):
        logger.warning("catalog push rejected: reason=invalid_json")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=[{"loc": ["body"], "code": "invalid_json", "msg": "Invalid JSON body."}],
        ) from None

    try:
        parsed = CatalogPushRequest.model_validate(raw)
    except ValidationError as exc:
        logger.warning("catalog push rejected: reason=invalid_payload")
        detail = [
            {
                "loc": [part for part in err["loc"] if isinstance(part, (str, int))],
                "code": err.get("type", "validation_error"),
                "msg": "Invalid catalog payload.",
            }
            for err in exc.errors()
        ]
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=detail,
        ) from None

    try:
        apply_catalog_update(tool_registry, {"tools": parsed.tools})
    except ValidationError as exc:
        logger.warning(
            "catalog push rejected: reason=invalid_catalog_snapshot tool_count=%d",
            len(parsed.tools),
        )
        detail = [
            {
                "loc": [part for part in err["loc"] if isinstance(part, (str, int))],
                "code": err.get("type", "validation_error"),
                "msg": "Invalid catalog entry.",
            }
            for err in exc.errors()
        ]
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=detail,
        ) from None
    except (ValueError, RecursionError):
        logger.warning(
            "catalog push rejected: reason=invalid_catalog_schema tool_count=%d",
            len(parsed.tools),
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=[
                {
                    "loc": ["body", "tools"],
                    "code": "invalid_catalog_schema",
                    "msg": "Invalid JSON Schema in catalog entry.",
                }
            ],
        ) from None
    return CatalogPushResponse(applied=True)
