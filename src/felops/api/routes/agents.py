"""Agent configuration validation route (§7.1, §8 of contract).

Task 2.5 — minimal config:validate endpoint.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from felops.api.deps import (
    AgentIdPath,
    clean_path_id,
    get_tool_registry,
    get_workspace_context,
)
from felops.api.schemas.agents import ConfigValidateRequest, ConfigValidateResponse
from felops.domain.workspace import WorkspaceContext
from felops.ports.tools import ToolRegistryPort

router = APIRouter()


@router.post(
    "/workspaces/{workspace_id}/agents/{agent_id}/config:validate",
    status_code=status.HTTP_200_OK,
    response_model=ConfigValidateResponse,
    summary="Validate an agent_config draft",
    description=(
        "Validates agent_config structure and returns derived effective_tools "
        "per sub-agent without exposing predefined tool sets."
    ),
)
async def validate_agent_config(
    body: ConfigValidateRequest,
    workspace: Annotated[WorkspaceContext, Depends(get_workspace_context)],
    agent_id: AgentIdPath,
    tool_registry: Annotated[ToolRegistryPort, Depends(get_tool_registry)],
) -> ConfigValidateResponse:
    """Handle POST /workspaces/{workspace_id}/agents/{agent_id}/config:validate.

    Task 2.5 minimal behavior: validates schema structure and derives
    ``effective_tools``, returning ``valid=True`` with empty ``errors`` and
    ``warnings``. Unknown, deprecated, or unreachable tools are omitted from
    ``effective_tools`` without failing validation; full diagnostics
    (``unknown_tool``, ``tool_removed``, ``tool_unreachable``) are task 4.10.
    """
    cleaned_agent_id = clean_path_id(agent_id, "agent_id")
    del workspace  # Auth and workspace validation enforced by get_workspace_context.

    agent_config = body.agent_config.to_agent_config()
    recomputed = tool_registry.recompute(agent_config, agent_id=cleaned_agent_id)
    effective_tools = {
        sub_agent_id: sorted(tool_ids) for sub_agent_id, tool_ids in recomputed.items()
    }
    # Minimal 2.5 response: full diagnostics belong to task 4.10.
    return ConfigValidateResponse(
        valid=True,
        errors=[],
        warnings=[],
        effective_tools=effective_tools,
    )
